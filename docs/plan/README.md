# Plan

One file per step, one Claude Code session per step. Start each session with:

> Read docs/plan/README.md and docs/plan/01-live-tab.md, then do that step.

| Step | Result | Status |
| --- | --- | --- |
| [00 Rename](00-rename.md) | Code uses the name `vidislov` | done |
| [01 Live tab](01-live-tab.md) | Web page with start/stop and live text | done |
| [02 Model selection](02-model-selection.md) | Choose a model in the UI | done |
| [03 Training tab](03-training-tab.md) | Record, grade and correct phrases; saved as data | done |
| [04 Sharing](04-sharing.md) | Friends can use it from their own devices | todo |
| [05 Analytics tab](05-analytics-tab.md) | Fair comparison of models and versions | todo |
| [06 Fine-tuning](06-fine-tuning.md) | First model trained on collected data | todo |

At the end of a step, update its status here and add anything the next steps need to know to
"Decisions".

## Decisions

**Two parts, one direction.** The core (`src/vidislov/`) stays minimal: audio in, text out. The UI,
data collection and evaluation live in `lab/`, a separate package with its own `pyproject.toml`.
`lab` imports the core; the core never imports `lab` or gains a dependency for it. This lets `lab/`
move to its own repository later.

```
src/vidislov/          core
lab/pyproject.toml     lab dependencies (Gradio etc.)
lab/src/vidislov_lab/  app, model list, storage, evaluation
lab/tests/
data/                  recordings and database; ignored by git
```

**Gradio for the UI.** It is Python only, has tabs and browser microphone streaming, and can make a
temporary public link for friends.

**SQLite for collected data**, with audio as WAV files beside it. It is in Python's standard library
and handles later corrections, deletions and analytics queries.

**Test data is never trained on.** See step 03 for how data is split. Without this rule, the
analytics numbers mean nothing.

**Lab internals (step 01).** Only `app.py`, `training_tab.py` and `ui.py` import Gradio. `live.py`
runs one worker thread for all live transcription. A lock shared with `compare.py` lets only one
model run at a time.
Sessions are keyed by Gradio's session hash. The browser sends each piece of audio as a temporary WAV
file, which `app.py` deletes as soon as it is read.

**Models (step 02).** `lab/models.toml` is the list; `models.py` reads it, downloads and loads. One
model is shared by all open pages. A separate thread loads a new model while the old one keeps
working, so both are in memory for a moment. `LiveService.model_state().in_use` is the model in use.
A switch can happen between two utterances, so anything that stores a live result must take the model
`id` together with the text, inside `LiveService._transcribe`. Step 03 does not use live results.

**FastConformer runs through onnx-asr** (MIT), which computes the input features. The model card does
not say which features it needs; NeMo's defaults (80 mel bands, 8x subsampling) work. In a first try by
the user it was the best of three models. That is an impression, not a measurement (step 05).

**Both Czech models are tied to Common Voice.** The fayx model names a model trained on Common Voice
11 as its origin. The FastConformer reports its results on Common Voice 21 and does not state its
training data. Do not compare models on Common Voice alone (step 05).

**Models are graded side by side (step 03).** Every recording goes to all chosen models, one after
another, as exactly the samples that are saved. The person sees the texts in random order without model
names. Texts with the same words (ignoring case and punctuation) share one grade. Every text needs a
grade before saving, because grading only the bad ones would distort the comparison. The default is all
downloaded models. If the choice changes between recordings, compare grades only on clips that all
compared models have. A model added later has no grades on old clips; step 05 runs it on their audio.

**Training clips are transcribed whole**, not split at pauses as in the Live tab, so live results can
be worse. Clips are 0.5 to 30 seconds long.

**The split is chosen when a speaker is added** and nothing can change it. Phrases are in
`lab/phrases/train.txt` and `test.txt`. Never move a phrase between them once anyone has recorded it.
They were written for this project instead of taken from Common Voice, which both Czech models are
tied to.

**Consent texts are numbered files** in `lab/consent/`. Never edit one that somebody has agreed to: add
the next number, and every speaker is asked again. Version 1 covers use on this computer only, so
sharing (step 04) needs version 2.

**Speakers are deleted with a script**, `scripts/speakers.ps1`, not in the web page, so that friends
cannot do it in step 04.

**Look of the page.** Theme and CSS are in `ui.py`. Gradio's own markup can change between versions, so
check the page by eye after an upgrade. Gradio's run history is off (`run_history=False`): it would
keep recordings and texts in the browser, where deleting a speaker cannot reach them.

## Can corrections improve the model?

Yes. Recordings paired with correct text are exactly what fine-tuning needs. What to expect:

- The first few hundred phrases are most valuable as a **test set** that shows which model is best.
- Improving a model for Czech speakers in general takes hours of varied speech, so step 06 combines
  our recordings with public Czech datasets.
- Data from a few friends mostly teaches the model those voices, microphones and topics.
- Phrases the model got right are useful too. Keep them all, not only the mistakes.
