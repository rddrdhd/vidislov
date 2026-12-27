"""The Training tab: record a phrase, grade what the models heard, correct it and save it."""

import html
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import gradio as gr
import numpy as np

from vidislov_lab.adapter import read_recording, recording_problem, to_mono_float
from vidislov_lab.compare import (
    Candidate,
    Comparison,
    compare_words,
    complete_grades,
    to_candidates,
    words,
)
from vidislov_lab.models import ModelInfo, local_files
from vidislov_lab.storage import GRADES, Storage, Transcription
from vidislov_lab.texts import next_phrase, read_consent, read_phrases
from vidislov_lab.ui import QUICK, heard_text, status_line

NEW_SPEAKER = "new"  # in the list of speakers; real ids are random

log = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)  # Gradio hashes it, and arrays have no hash
class Draft:
    """A recording that is not saved yet. Remembers who and what it was recorded for."""

    path: Path  # the temporary file the browser plays
    speaker_id: str
    mode: str
    prompt: str | None
    audio: np.ndarray = field(repr=False)
    candidates: tuple[Candidate, ...] = ()  # empty until all models are done


def discard(draft: Draft | None) -> None:
    if draft is not None:
        draft.path.unlink(missing_ok=True)


def describe(candidates: Sequence[Candidate], grades: Sequence[str]) -> str:
    """Tell which model wrote which text, once grading is over."""
    parts = []
    for number, (candidate, grade) in enumerate(zip(candidates, grades, strict=True)):
        names = ", ".join(result.model.name for result in candidate.results)
        parts.append(f"{letter(number)} ({grade}): {names}")
    return "; ".join(parts)


def letter(number: int) -> str:
    return chr(ord("A") + number)


def copy_from(number: int):
    """Return the handler that takes one of the texts as the correct one."""

    def on_copy(current: Draft | None):
        if current is None or number >= len(current.candidates):
            return gr.skip()
        return current.candidates[number].output

    return on_copy


def build_training_tab(
    tab: gr.Tab, storage: Storage, comparison: Comparison, models: dict[str, ModelInfo]
) -> None:
    """Fill the tab. Call it inside `with tab`."""
    phrases = read_phrases()
    consent_version, consent_text = read_consent()

    def available_models() -> list[ModelInfo]:
        return [model for model in models.values() if local_files(model) is not None]

    def model_choices(available: list[ModelInfo]) -> list[tuple[str, str]]:
        return [(model.name, model.id) for model in available]

    def speaker_choices() -> list[tuple[str, str]]:
        use = {"train": "training", "test": "testing"}
        saved = [(f"{s.nickname} ({use[s.split]})", s.id) for s in storage.speakers()]
        return [*saved, ("New speaker", NEW_SPEAKER)]

    def counts_line() -> str:
        counts = [f"{html.escape(s.nickname)} <b>{s.clips}</b>" for s in storage.speakers()]
        return f'<div class="note">Saved phrases: {", ".join(counts) or "none yet"}</div>'

    # Each of these returns updates for some components, as {component: new value}.

    def heard(candidates: Sequence[Candidate], text: str) -> dict:
        return {
            outputs[number]: heard_text(letter(number), compare_words(candidate.output, text))
            for number, candidate in enumerate(candidates)
        }

    def without_results() -> dict:
        return {
            draft: None,
            status: status_line("stopped", "Press Record, speak, then press Stop."),
            results_box: gr.update(visible=False),
            correct: "",
            save: gr.update(interactive=False),
            **{row: gr.update(visible=False) for row in rows},
            **{grade: None for grade in grades},
        }

    def next_task(speaker_id: str, mode_value: str, last: str | None = None) -> dict:
        prompt = None
        if mode_value == "read":
            split = storage.speaker(speaker_id).split
            prompt = next_phrase(phrases[split], storage.read_prompts(speaker_id), last)
            task = prompt or "You have read all phrases. Choose Speak freely."
        else:
            task = "Say anything, up to 30 seconds. Nothing private about you or other people."
        can_record = mode_value == "free" or prompt is not None
        updates = without_results()
        if not can_record:
            updates[status] = ""
        return {
            **updates,
            phrase: prompt,
            task_text: f'<div class="phrase">{html.escape(task)}</div>',
            recorder: gr.update(value=None, visible=can_record),
            counts: counts_line(),
        }

    def on_open(chosen: list[str], known: list[str]) -> dict:
        """Models may have been downloaded, and speakers deleted, since the page was opened."""
        available = available_models()
        ids = [model.id for model in available]
        return {
            speaker: gr.update(choices=speaker_choices()),
            compared: gr.update(
                choices=model_choices(available),
                value=[id for id in ids if id in chosen or id not in known],
            ),
            known_models: ids,
            counts: counts_line(),
        }

    def on_speaker(speaker_id: str | None, mode_value: str, old: Draft | None) -> dict:
        discard(old)
        is_new = speaker_id == NEW_SPEAKER
        has_consent = (
            speaker_id is not None
            and not is_new
            and storage.speaker(speaker_id).consent_version == consent_version
        )
        return {
            consent_box: gr.update(visible=speaker_id is not None and not has_consent),
            new_speaker: gr.update(visible=is_new),
            agree: False,
            mode: gr.update(visible=has_consent),
            work: gr.update(visible=has_consent),
            **(next_task(speaker_id, mode_value) if has_consent else without_results()),
        }

    def on_begin(
        speaker_id: str, name: str, split_value: str | None, has_agreed: bool, mode_value: str
    ) -> dict:
        try:
            if not has_agreed:
                raise ValueError("Without consent nothing can be recorded.")
            if speaker_id == NEW_SPEAKER:
                speaker_id = storage.add_speaker(name, split_value, consent_version)
            else:
                storage.renew_consent(speaker_id, consent_version)
        except ValueError as problem:
            gr.Warning(html.escape(str(problem)))
            return {agree: gr.skip()}
        return {
            speaker: gr.update(choices=speaker_choices(), value=speaker_id),
            consent_box: gr.update(visible=False),
            nickname: "",
            split: None,
            agree: False,
            mode: gr.update(visible=True),
            work: gr.update(visible=True),
            **next_task(speaker_id, mode_value),
        }

    def on_recorded(
        path: str | None,
        speaker_id: str,
        mode_value: str,
        prompt: str | None,
        model_ids: list[str],
        old: Draft | None,
    ):
        discard(old)
        chosen = [models[id] for id in model_ids]
        audio, problem = None, None
        if path is None:
            problem = "No audio arrived. Record again."
        elif not chosen:
            problem = "Choose at least one model below, then record again."
        else:
            try:
                audio = read_recording(path)
                problem = recording_problem(audio)
            except Exception:
                log.exception("Reading a recording failed")
                problem = "The recording could not be read. Record again."
        if problem:
            if path is not None:
                Path(path).unlink(missing_ok=True)
            yield {
                **without_results(),
                recorder: None,
                status: status_line("problem", problem),
            }
            return

        new = Draft(Path(path), speaker_id, mode_value, prompt, audio)
        yield {
            **without_results(),
            draft: new,
            status: status_line("transcribing", f"Transcribing with {len(chosen)} model(s)"),
        }

        # Every model gets exactly the samples that will be saved.
        samples = to_mono_float(audio)
        comparison.keep_only(chosen)
        results, failed = [], []
        for number, model in enumerate(chosen, start=1):
            message = f"Transcribing, model {number} of {len(chosen)}"
            yield {status: status_line("transcribing", message)}
            try:
                results.append(comparison.transcribe(model, samples))
            except Exception:
                log.exception("Transcription with %s failed", model.id)
                failed.append(model.name)
        if not results:
            message = "No model could transcribe this. See the terminal for the reason."
            yield {status: status_line("problem", message)}
            return

        candidates = to_candidates(results)
        state, message = "ready", "Check the text, grade what the models heard, and save."
        if failed:
            state, message = "problem", f"Failed: {', '.join(failed)}. {message}"
        text = prompt or candidates[0].output
        updates = {
            draft: replace(new, candidates=tuple(candidates)),
            status: status_line(state, message),
            results_box: gr.update(visible=True),
            correct: text,
            save: gr.update(interactive=True),
            **heard(candidates, text),
        }
        for number, candidate in enumerate(candidates):
            is_correct = prompt is not None and words(candidate.output) == words(prompt)
            updates[rows[number]] = gr.update(visible=True)
            updates[grades[number]] = "correct" if is_correct else None
        yield updates

    def on_correct(current: Draft | None, text: str) -> dict:
        """Mark the differences again while the correct text is being edited."""
        if current is None or not current.candidates:
            return {outputs[0]: gr.skip()}
        return heard(current.candidates, text)

    def on_again(old: Draft | None) -> dict:
        discard(old)
        return {**without_results(), recorder: None}

    def on_next(speaker_id: str, mode_value: str, last: str | None, old: Draft | None) -> dict:
        discard(old)
        return next_task(speaker_id, mode_value, last)

    def on_save(
        current: Draft | None, mode_value: str, text: str, *grade_values: str | None
    ) -> dict:
        try:
            if current is None or not current.candidates:
                raise ValueError("There is nothing to save yet.")
            text = " ".join(text.split())
            if not words(text):
                raise ValueError("Write what was said.")
            candidates = current.candidates
            final = complete_grades(candidates, grade_values[: len(candidates)], text)
            storage.speaker(current.speaker_id)  # may have been deleted in the meantime
        except ValueError as problem:
            gr.Warning(html.escape(str(problem)))
            return {status: gr.skip()}
        storage.add_clip(
            current.speaker_id,
            current.mode,
            current.prompt,
            text,
            current.audio,
            [
                Transcription(result.model.id, result.output, result.processing_s, grade)
                for candidate, grade in zip(candidates, final, strict=True)
                for result in candidate.results
            ],
        )
        discard(current)
        return {
            **next_task(current.speaker_id, mode_value),
            status: status_line("ready", f"Saved. {describe(candidates, final)}"),
        }

    at_start = available_models()
    draft = gr.State(None, delete_callback=discard)
    phrase = gr.State(None)
    known_models = gr.State([model.id for model in at_start])

    with gr.Row(equal_height=True):
        speaker = gr.Dropdown(
            label="Who is speaking?",
            choices=speaker_choices(),
            value=None,
            filterable=False,
            min_width=220,
        )
        mode = gr.Radio(
            label="Mode",
            choices=[("Read a phrase", "read"), ("Speak freely", "free")],
            value="read",
            visible=False,
            min_width=280,
        )

    with gr.Row(visible=False) as consent_box:
        with gr.Column(scale=3, min_width=320):
            gr.Markdown(consent_text)
        with gr.Column(scale=2, min_width=280):
            with gr.Column(visible=False) as new_speaker:
                nickname = gr.Textbox(
                    label="Nickname", info="Do not use a full name.", max_length=30, max_lines=1
                )
                split = gr.Radio(
                    label="Use this voice for",
                    info="Cannot be changed later. Testing needs 2 or 3 different voices. "
                    "No model is ever trained on them.",
                    choices=[("Training", "train"), ("Testing", "test")],
                    value=None,
                )
            agree = gr.Checkbox(
                label="Souhlasím s uložením a použitím nahrávek, jak je popsáno v textu"
            )
            begin = gr.Button("Continue", variant="primary")

    with gr.Column(visible=False) as work:
        with gr.Row(elem_classes="stage"):
            with gr.Column(scale=3, min_width=300):
                task_text = gr.HTML()
            with gr.Column(scale=2, min_width=300):
                recorder = gr.Audio(
                    label="Recording",
                    sources=["microphone"],
                    type="filepath",
                    editable=False,
                    buttons=[],
                )
        with gr.Column(elem_classes="states"):
            status = gr.HTML()
        with gr.Column(visible=False) as results_box:
            correct = gr.Textbox(
                label="Correct text",
                info="Write exactly what was said: colloquial forms (dobrej, not dobrý), normal "
                "punctuation, numbers as words. Below, yellow words differ from this text and "
                "crossed-out words are missing.",
                lines=1,
                max_lines=4,
            )
            rows, outputs, grades = [], [], []
            with gr.Row(elem_classes="cards"):
                for number in range(len(models)):
                    with gr.Group(visible=False) as row:
                        output = gr.HTML(label=f"Text {letter(number)}")
                        grade = gr.Radio(
                            label=f"Grade for text {letter(number)}",
                            show_label=False,
                            container=False,
                            choices=[(name.capitalize(), name) for name in GRADES],
                            value=None,
                            elem_classes="grades",
                        )
                        copy = gr.Button("Use as correct text", size="sm")
                    copy.click(copy_from(number), draft, correct, **QUICK)
                    rows.append(row)
                    outputs.append(output)
                    grades.append(grade)
        with gr.Row(elem_classes="actions"):
            save = gr.Button("Save and next", variant="primary", interactive=False, scale=2)
            again = gr.Button("Record again", scale=1)
            skip = gr.Button("Skip", scale=1)
        with gr.Accordion("Models to compare", open=False):
            compared = gr.CheckboxGroup(
                label="Models",
                info="Every chosen model hears the same recording. Texts are in random order, and "
                "model names appear after saving, so they cannot influence the grade. Fewer "
                "models are faster. To add a model to this list, choose it once in the Live tab.",
                choices=model_choices(at_start),
                value=[model.id for model in at_start],
            )
    counts = gr.HTML(counts_line())

    results = [draft, status, results_box, correct, save, *rows, *grades]
    task = [*results, phrase, task_text, recorder, counts]

    recorded = recorder.stop_recording(
        on_recorded,
        [recorder, speaker, mode, phrase, compared, draft],
        [*results, *outputs, recorder],
        **QUICK,
    )
    correct.change(on_correct, [draft, correct], outputs, **QUICK)
    # Anything that leaves the current recording also stops the models still working on it.
    leave = {"cancels": [recorded], **QUICK}
    tab.select(
        on_open, [compared, known_models], [speaker, compared, known_models, counts], **QUICK
    )
    speaker.input(
        on_speaker,
        [speaker, mode, draft],
        [consent_box, new_speaker, agree, mode, work, *task],
        **leave,
    )
    begin.click(
        on_begin,
        [speaker, nickname, split, agree, mode],
        [speaker, consent_box, nickname, split, agree, mode, work, *task],
        **QUICK,
    )
    mode.input(on_next, [speaker, mode, phrase, draft], task, **leave)
    skip.click(on_next, [speaker, mode, phrase, draft], task, **leave)
    again.click(on_again, draft, [*results, recorder], **leave)
    recorder.clear(on_again, draft, [*results, recorder], **leave)
    save.click(on_save, [draft, mode, correct, *grades], task, **QUICK)
