"""Live sessions and the single worker that transcribes for all of them. No Gradio here."""

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

import numpy as np

from vidislov_lab.adapter import StreamAdapter

LAG_S = 5.0  # an utterance waiting longer than this is reported as lag
SILENT_STREAM_S = 3.0  # the browser sends audio constantly, so a gap this long is a fault

log = logging.getLogger(__name__)


class SpeechModel(Protocol):
    def transcribe(self, audio: np.ndarray) -> str: ...


class LiveSession:
    """One browser page: its audio stream, its text and its state."""

    def __init__(self, submit: Callable, clock: Callable[[], float] = time.monotonic):
        self._submit = submit
        self._clock = clock
        self._lock = threading.Lock()
        self._adapter = StreamAdapter()
        self._lines: list[str] = []
        self._waiting: deque[float] = deque()  # when each unfinished utterance was submitted
        self._listening = False
        self._last_audio: float | None = None

    def start(self) -> None:
        with self._lock:
            self._listening = True
            self._last_audio = None

    def feed(self, sample_rate: int, samples: np.ndarray) -> None:
        with self._lock:
            self._last_audio = self._clock()
            self._send(self._adapter.feed(sample_rate, samples))

    def stop(self) -> None:
        """Show the session as stopped. Call flush() once the last audio has arrived."""
        with self._lock:
            self._listening = False

    def flush(self) -> None:
        with self._lock:
            self._send(self._adapter.flush())

    def clear(self) -> None:
        with self._lock:
            self._lines.clear()

    def add_result(self, text: str) -> None:
        """Called by the worker, once per submitted utterance and in the same order."""
        with self._lock:
            self._waiting.popleft()
            if text:
                self._lines.append(text)

    @property
    def text(self) -> str:
        with self._lock:
            return "\n".join(self._lines)

    def status(self) -> tuple[str, str]:
        """Return a short state name and the message to show."""
        with self._lock:
            now = self._clock()
            if self._listening and self._last_audio is None:
                return "starting", "Starting microphone. Wait before speaking."
            if self._listening and now - self._last_audio > SILENT_STREAM_S:
                return "problem", "No audio is arriving. Press stop, then record again."
            if self._waiting and now - self._waiting[0] > LAG_S:
                return "lagging", f"Running behind: {len(self._waiting)} part(s) waiting"
            if self._waiting:
                return "transcribing", "Transcribing"
            if self._listening:
                return "listening", "Listening"
            return "stopped", "Stopped"

    def _send(self, utterances: list[np.ndarray]) -> None:
        for utterance in utterances:
            self._waiting.append(self._clock())
            self._submit(self, utterance)


class LiveService:
    """Owns the model and the sessions. One thread does all model work, one job at a time."""

    def __init__(self, load_model: Callable[[], SpeechModel]):
        self._load_model = load_model
        self._jobs: queue.Queue[tuple[LiveSession, np.ndarray]] = queue.Queue()
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        self._loading = True
        self._error: str | None = None

    def start(self) -> None:
        threading.Thread(target=self._work, name="transcriber", daemon=True).start()

    def session(self, session_id: str) -> LiveSession:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = LiveSession(lambda *job: self._jobs.put(job))
            return self._sessions[session_id]

    def close(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def status(self, session_id: str) -> tuple[str, str]:
        if self._error:
            return "problem", f"The model could not be loaded: {self._error}"
        if self._loading:
            return "loading", "Loading model. The first start downloads it (about 480 MB)."
        return self.session(session_id).status()

    def _work(self) -> None:
        try:
            model = self._load_model()
        except Exception as error:
            log.exception("Loading the model failed")
            self._error = str(error) or type(error).__name__
            return
        self._loading = False
        while True:
            session, utterance = self._jobs.get()
            try:
                text = model.transcribe(utterance)
            except Exception:
                log.exception("Transcription failed")
                text = "[this part could not be transcribed]"
            session.add_result(text)
