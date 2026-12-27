import threading
import time

import numpy as np
from vidislov_lab.live import LAG_S, SILENT_STREAM_S, LiveService, LiveSession

SPEECH = np.full(16_000, 0.1, dtype=np.float32)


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
    loaded = threading.Event()
    results = iter(["první", "druhý"])

    class Model:
        def transcribe(self, audio):
            return next(results)

    def load():
        loaded.wait(5)
        return Model()

    live = LiveService(load)
    live.start()
    speak(live.session("a"))
    speak(live.session("b"))
    assert live.status("a")[0] == "loading"
    loaded.set()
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

    live = LiveService(Model)
    live.start()
    speak(live.session("a"))
    speak(live.session("a"))
    wait_until(lambda: "dobrý den" in live.session("a").text)
    assert live.session("a").text.startswith("[this part could not be transcribed]")


def test_model_that_cannot_load_is_reported():
    def load():
        raise OSError("no such model")

    live = LiveService(load)
    live.start()
    wait_until(lambda: live.status("a")[0] == "problem")
    assert "no such model" in live.status("a")[1]
