"""Run several models on the same recording and prepare their texts for grading. No Gradio here."""

import random
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from vidislov_lab.live import Model, SpeechModel


def words(text: str) -> str:
    """Return the text without case, punctuation and extra spaces, to compare only the words."""
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def compare_words(output: str, correct: str) -> list[tuple[str, str]]:
    """Return the words of the output as "same" or "different", and those it lacks as "missing".

    Case and punctuation do not count, as in words().
    """
    heard, wanted = output.split(), correct.split()
    matcher = SequenceMatcher(None, [words(w) for w in heard], [words(w) for w in wanted], False)
    parts = []
    for change, start, end, wanted_start, wanted_end in matcher.get_opcodes():
        if change == "insert":
            missing = wanted[wanted_start:wanted_end]
            parts += [(word, "missing") for word in missing if words(word)]
        else:
            kind = "same" if change == "equal" else "different"
            parts += [(word, kind if words(word) else "same") for word in heard[start:end]]
    return parts


@dataclass(frozen=True)
class Result:
    model: Model
    output: str
    processing_s: float


@dataclass(frozen=True)
class Candidate:
    """One text to grade, and the models that produced it."""

    output: str
    results: tuple[Result, ...]


class Comparison:
    """Keeps the compared models in memory. They transcribe one at a time, not in parallel.

    `busy` is shared with LiveService, so that nothing else slows down a measured transcription.
    """

    def __init__(
        self,
        load_model: Callable[[Model, Callable[[str], None]], SpeechModel],
        busy: AbstractContextManager,
    ):
        self._load_model = load_model
        self._busy = busy
        self._lock = threading.Lock()
        self._loaded: dict[str, SpeechModel] = {}

    def keep_only(self, models: Sequence[Model]) -> None:
        """Release the models that are not in the list."""
        wanted = {model.id for model in models}
        with self._lock:
            self._loaded = {id: loaded for id, loaded in self._loaded.items() if id in wanted}

    def transcribe(self, model: Model, audio: np.ndarray) -> Result:
        """Transcribe mono float32 audio sampled at 16 kHz, loading the model if needed."""
        with self._lock:
            if model.id not in self._loaded:
                self._loaded[model.id] = self._load_model(model, lambda progress: None)
            speech_model = self._loaded[model.id]
        with self._busy:
            start = time.perf_counter()
            output = speech_model.transcribe(audio)
            return Result(model, output, time.perf_counter() - start)


def to_candidates(
    results: Sequence[Result], shuffle: Callable[[list], None] = random.shuffle
) -> list[Candidate]:
    """Join results with the same words, so they are graded once, and hide which model is which."""
    results = list(results)
    shuffle(results)
    groups: dict[str, list[Result]] = {}
    for result in results:
        groups.setdefault(words(result.output), []).append(result)
    return [Candidate(group[0].output, tuple(group)) for group in groups.values()]


def complete_grades(
    candidates: Sequence[Candidate], grades: Sequence[str | None], correct_text: str
) -> list[str]:
    """Grade texts with the right words as correct. Every other text needs a grade from a person."""
    complete = []
    for candidate, grade in zip(candidates, grades, strict=True):
        if grade is None and words(candidate.output) == words(correct_text):
            grade = "correct"
        if grade is None:
            raise ValueError("Grade every text first. Otherwise the models cannot be compared.")
        complete.append(grade)
    return complete
