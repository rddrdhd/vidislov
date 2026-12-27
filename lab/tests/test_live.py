import threading
import time
import weakref
from dataclasses import dataclass

import numpy as np
from vidislov_lab.live import LAG_S, SILENT_STREAM_S, LiveService, LiveSession

SPEECH = np.full(16_000, 0.1, dtype=np.float32)


@dataclass(frozen=True)
class Info:
    id: str

    @property
    def name(self):
        return self.id.upper()


A, B = Info("a"), Info("b")


class Echo:
    """A model that always says the same."""

    def __init__(self, text):
        self.text = text

    def transcribe(self, audio):
        return self.text


def running(load_model, first=A):
    live = LiveService(load_model)
    live.start()
    live.select(first)
    return live


def loaded(live):
    return not live.model_state().is_loading


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def speak(session):
    session.feed(16_000, SPEECH)
    session.flush()


def test_session_states():
    clock, jobs = Clock(), []
    session = LiveSession(lambda *job: jobs.append(job), clock)
    assert session.status()[0] == "stopped"
    session.start()
    assert session.status()[0] == "starting"
    session.feed(16_000, SPEECH)
    assert session.status()[0] == "listening"
    clock.now += SILENT_STREAM_S + 1
    assert session.status()[0] == "problem"
    session.stop()
    session.flush()
    assert len(jobs) == 1
    assert session.status()[0] == "transcribing"
    clock.now += LAG_S + 1
    assert session.status()[0] == "lagging"
    session.add_result("ahoj")
    assert session.status()[0] == "stopped"
    assert session.text == "ahoj"
    session.clear()
    assert session.text == ""


def test_speech_during_loading_is_kept_and_sessions_are_separate():
    may_load = threading.Event()
    results = iter(["první", "druhý"])

    class Model:
        def transcribe(self, audio):
            return next(results)

    def load(info, on_progress):
        may_load.wait(5)
        return Model()

    live = running(load)
    speak(live.session("a"))
    speak(live.session("b"))
    assert live.status("a")[0] == "loading"
    may_load.set()
    wait_until(lambda: live.session("b").text)
    assert live.session("a").text == "první"
    assert live.session("b").text == "druhý"
    assert live.status("a")[0] == "stopped"


def test_failed_transcription_is_shown_and_does_not_stop_the_worker():
    class Model:
        calls = 0

        def transcribe(self, audio):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("broken")
            return "dobrý den"

    live = running(lambda info, on_progress: Model())
    speak(live.session("a"))
    speak(live.session("a"))
    wait_until(lambda: "dobrý den" in live.session("a").text)
    assert live.session("a").text.startswith("[this part could not be transcribed]")


def test_first_model_that_cannot_load_is_reported_and_another_can_be_chosen():
    def load(info, on_progress):
        if info == A:
            raise OSError("no such model")
        return Echo("ahoj")

    live = running(load)
    speak(live.session("s"))
    wait_until(lambda: live.status("s")[0] == "problem")
    state = live.model_state()
    assert state.state == "problem"
    assert "no such model" in state.message
    assert state.selected is None

    live.select(B)
    wait_until(lambda: live.session("s").text == "ahoj")
    assert live.model_state().state == "ready"


def test_old_model_works_until_the_new_one_is_ready_and_is_then_released():
    may_load = threading.Event()
    references = {}

    def load(info, on_progress):
        if info == B:
            on_progress("Downloading")
            may_load.wait(5)
        model = Echo(info.id)
        references[info] = weakref.ref(model)
        return model

    live = running(load)
    wait_until(lambda: loaded(live))
    changes = live.model_state().changes

    live.select(B)
    wait_until(lambda: live.model_state().message == "B: Downloading")
    assert live.model_state().selected == B
    assert live.model_state().in_use == A
    assert live.model_state().changes == changes + 1
    speak(live.session("s"))
    wait_until(lambda: live.session("s").text == "a")

    live.select(A)  # ignored: B is still loading
    may_load.set()
    wait_until(lambda: loaded(live))
    assert live.model_state().in_use == B
    assert live.model_state().changes == changes + 2
    speak(live.session("s"))
    wait_until(lambda: live.session("s").text == "a\nb")
    wait_until(lambda: references[A]() is None)


def test_failed_switch_keeps_the_previous_model_and_can_be_retried():
    failures = iter([OSError("no connection")])

    def load(info, on_progress):
        if info == B and (error := next(failures, None)):
            raise error
        return Echo(info.id)

    live = running(load)
    wait_until(lambda: loaded(live))
    live.select(B)
    wait_until(lambda: loaded(live))
    state = live.model_state()
    assert state.state == "problem"
    assert state.message == "B could not be loaded: no connection. Still using A."
    assert state.selected == A
    speak(live.session("s"))
    wait_until(lambda: live.session("s").text == "a")

    live.select(B)
    wait_until(lambda: loaded(live))
    assert live.model_state().message == "Using B"
