import gc
import threading
from dataclasses import dataclass

import numpy as np
import pytest
from vidislov_lab.compare import (
    Comparison,
    Result,
    compare_words,
    complete_grades,
    to_candidates,
    words,
)
from vidislov_lab.models import SharedModels
from vidislov_lab.ui import heard_text

AUDIO = np.zeros(16_000, dtype=np.float32)


@dataclass(frozen=True)
class Info:
    id: str

    @property
    def name(self):
        return self.id.upper()


A, B, C = Info("a"), Info("b"), Info("c")


class Recorder:
    """A model that remembers what it heard."""

    def __init__(self, id):
        self.id = id
        self.heard = []

    def transcribe(self, audio):
        self.heard.append(audio)
        return self.id


def in_order(results):
    pass


def test_words_ignore_case_punctuation_and_unicode_form():
    assert words(" Dobrý  den, Řehoři! ") == words("dobry\u0301 den řehoři")
    assert words("dobrý") != words("dobry")


def test_differences_from_the_correct_text_are_found():
    assert compare_words("dobrý sen - všem", "Dobrý den, přeju všem.") == [
        ("dobrý", "same"),
        ("sen", "different"),
        ("-", "same"),
        ("všem", "same"),
    ]
    assert compare_words("dobrý všem", "Dobrý den všem!") == [
        ("dobrý", "same"),
        ("den", "missing"),
        ("všem", "same"),
    ]
    assert compare_words("ahoj ahoj", "Ahoj.") == [("ahoj", "same"), ("ahoj", "different")]
    assert compare_words("", "Ahoj.") == [("Ahoj.", "missing")]


def test_heard_text_marks_differences_and_escapes_html():
    shown = heard_text("A", [("<i>", "same"), ("sen", "different"), ("den", "missing")])
    assert "&lt;i&gt; <mark>sen</mark> <del>den</del>" in shown
    assert "heard nothing" in heard_text("A", [])


def test_every_model_hears_the_same_audio_and_is_loaded_once():
    loaded = []

    def load(model, on_progress):
        loaded.append(Recorder(model.id))
        return loaded[-1]

    comparison = Comparison(load, threading.Lock())
    for _ in range(2):
        results = [comparison.transcribe(model, AUDIO) for model in (A, B)]
    assert [result.output for result in results] == ["a", "b"]
    assert [model.id for model in loaded] == ["a", "b"]
    assert all(audio is AUDIO for model in loaded for audio in model.heard)

    comparison.keep_only([B])
    comparison.transcribe(B, AUDIO)
    comparison.transcribe(A, AUDIO)
    assert [model.id for model in loaded] == ["a", "b", "a"]


def test_nothing_runs_while_another_model_is_busy():
    busy = threading.Lock()
    comparison = Comparison(lambda model, on_progress: Recorder(model.id), busy)
    done = threading.Event()

    def run():
        comparison.transcribe(A, AUDIO)
        done.set()

    with busy:
        threading.Thread(target=run, daemon=True).start()
        assert not done.wait(0.1)
    assert done.wait(5)


def test_a_model_in_use_is_shared_and_then_released():
    load = SharedModels(lambda model, on_progress: Recorder(model.id))
    first = load(A, print)
    assert load(A, print) is first
    assert load(B, print) is not first
    first.heard.append("old")
    del first
    gc.collect()
    assert load(A, print).heard == []


def test_texts_with_the_same_words_are_graded_once():
    results = [Result(A, "Dobrý den.", 1), Result(B, "dobrý sen", 1), Result(C, "dobrý den", 1)]
    candidates = to_candidates(results, shuffle=in_order)
    assert [candidate.output for candidate in candidates] == ["Dobrý den.", "dobrý sen"]
    assert [r.model for r in candidates[0].results] == [A, C]
    assert candidates[0].results[1].output == "dobrý den"  # each original is kept

    reversed_order = to_candidates(results, shuffle=lambda items: items.reverse())
    assert [candidate.output for candidate in reversed_order] == ["dobrý den", "dobrý sen"]


def test_only_texts_with_the_right_words_are_graded_automatically():
    candidates = to_candidates([Result(A, "dobrý den", 1), Result(B, "dobrý sen", 1)], in_order)
    assert complete_grades(candidates, [None, "meaning lost"], "Dobrý den.") == [
        "correct",
        "meaning lost",
    ]
    with pytest.raises(ValueError, match="Grade every text"):
        complete_grades(candidates, [None, None], "Dobrý den.")
