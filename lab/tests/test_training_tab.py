"""Goes through the tab by calling its handlers directly, without a browser or a server."""

import threading
import wave

import gradio as gr
import numpy as np
import pytest
from vidislov_lab import models, training_tab
from vidislov_lab.app import build_page
from vidislov_lab.compare import Comparison
from vidislov_lab.live import LiveService
from vidislov_lab.models import read_models
from vidislov_lab.storage import Storage
from vidislov_lab.training_tab import NEW_SPEAKER, Draft


class Echo:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        return self.text


class Tab:
    """The handlers by name, and what the last one changed, by component label."""

    def __init__(self, page):
        self._handlers = {fn.name: fn.fn for fn in page.fns.values()}
        self.draft = None
        self.values = {}

    def call(self, name, *args):
        result = self._handlers[name](*args)
        for updates in [result] if isinstance(result, dict) else result:
            for component, value in updates.items():
                if isinstance(value, dict):
                    value = value.get("value")
                if isinstance(component, gr.State) and (value is None or isinstance(value, Draft)):
                    self.draft = value
                self.values[getattr(component, "label", None)] = value


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data")


@pytest.fixture
def tab(storage, monkeypatch, tmp_path):
    for module in (models, training_tab):
        monkeypatch.setattr(module, "local_files", lambda model: tmp_path)

    def load(model, on_progress):
        return Echo("úplně jiná slova" if model.id == "whisper-tiny" else "ahoj světe")

    page = build_page(LiveService(load), read_models(), storage, Comparison(load, threading.Lock()))
    return Tab(page)


@pytest.fixture
def recording(tmp_path):
    path = tmp_path / "recording.wav"
    noise = np.random.default_rng(0).integers(-9_000, 9_000, 44_100, dtype=np.int16)
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(44_100)
        file.writeframes(noise.tobytes())
    return path


def test_from_consent_to_a_saved_clip(tab, storage, recording):
    tab.call("on_begin", NEW_SPEAKER, "Eva", "train", False, "read")
    assert storage.speakers() == []

    tab.call("on_begin", NEW_SPEAKER, "Eva", "train", True, "read")
    (speaker,) = storage.speakers()
    chosen = ["whisper-tiny", "whisper-base", "whisper-small"]
    tab.call("on_recorded", str(recording), speaker.id, "read", "Ahoj, světe!", chosen, None)
    assert tab.values["Correct text"] == "Ahoj, světe!"
    assert len(tab.draft.candidates) == 2
    assert storage.speakers()[0].clips == 0

    draft = tab.draft
    spare = [None] * (len(read_models()) - 2)
    tab.call("on_save", draft, "read", "Ahoj, světe!", None, None, *spare)
    assert storage.speakers()[0].clips == 0  # one text differs and has no grade

    tab.call("on_save", draft, "read", "Ahoj, světe!", "meaning lost", "meaning lost", *spare)
    assert storage.speakers()[0].clips == 1
    assert storage.read_prompts(speaker.id) == {"Ahoj, světe!"}
    assert not recording.exists()
    assert tab.draft is None


def test_differences_follow_the_correct_text(tab, storage, recording):
    speaker_id = storage.add_speaker("Eva", "train", 1)
    tab.call("on_recorded", str(recording), speaker_id, "read", "Ahoj!", ["whisper-base"], None)
    assert tab.draft.candidates[0].output == "ahoj světe"
    assert "<mark>světe</mark>" in tab.values["Text A"]
    tab.call("on_correct", tab.draft, "Ahoj, světe!")
    assert "<mark>" not in tab.values["Text A"]


def test_a_silent_recording_is_refused_and_deleted(tab, storage, tmp_path):
    speaker_id = storage.add_speaker("Eva", "train", 1)
    path = tmp_path / "silent.wav"
    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(16_000)
        file.writeframes(bytes(2 * 16_000))
    tab.call("on_recorded", str(path), speaker_id, "free", None, ["whisper-tiny"], None)
    assert tab.draft is None
    assert not path.exists()
