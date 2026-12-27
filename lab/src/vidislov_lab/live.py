"""Live sessions, the shared model and the worker that transcribes for all. No Gradio here."""

import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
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


class Model(Protocol):
    """What the service needs to know about a model. See models.ModelInfo."""

    id: str
    name: str


@dataclass(frozen=True)
class ModelState:
    changes: int  # goes up when loading starts or ends, so a page knows when to redraw its list
    selected: Model | None  # the one being loaded, or else the one in use
    in_use: Model | None
    is_loading: bool
    state: str
    message: str


class LiveService:
    """Owns the model and the sessions. One thread transcribes everything, one job at a time.

    Another thread loads models, so the old model keeps working until the new one is ready.
    Whoever else transcribes must hold the same `busy` lock, so that only one model runs at a time.
    """

    def __init__(
        self,
        load_model: Callable[[Model, Callable[[str], None]], SpeechModel],
        busy: AbstractContextManager | None = None,
    ):
        self._load_model = load_model
        self._busy = busy or threading.Lock()
        self._jobs: queue.Queue[tuple[LiveSession, np.ndarray]] = queue.Queue()
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        self._current: tuple[Model, SpeechModel] | None = None
        self._has_model = threading.Event()
        self._loading: Model | None = None
        self._progress = ""
        self._error: str | None = None
        self._changes = 0

    def start(self) -> None:
        threading.Thread(target=self._work, name="transcriber", daemon=True).start()

    def select(self, model: Model) -> None:
        """Start loading a model for all sessions. Ignored while another one is loading."""
        with self._lock:
            if self._loading or (self._current and self._current[0] == model):
                return
            self._loading = model
            self._progress = "Loading"
            self._error = None
            self._changes += 1
        threading.Thread(target=self._load, args=(model,), name="loader", daemon=True).start()

    def session(self, session_id: str) -> LiveSession:
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = LiveSession(lambda *job: self._jobs.put(job))
            return self._sessions[session_id]

    def close(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def status(self, session_id: str) -> tuple[str, str]:
        with self._lock:
            has_model, is_loading = self._current is not None, self._loading is not None
        if has_model:
            return self.session(session_id).status()
        if is_loading:
            return "loading", "Waiting for the model. What you say now appears when it is ready."
        return "problem", "No model is loaded. Choose another one."

    def model_state(self) -> ModelState:
        with self._lock:
            in_use = self._current[0] if self._current else None
            if self._loading:
                state, message = "loading", f"{self._loading.name}: {self._progress}"
            elif self._error:
                state, message = "problem", self._error
                if in_use:
                    message += f" Still using {in_use.name}."
            else:
                state, message = "ready", f"Using {in_use.name}" if in_use else "No model"
            return ModelState(
                changes=self._changes,
                selected=self._loading or in_use,
                in_use=in_use,
                is_loading=self._loading is not None,
                state=state,
                message=message,
            )

    def _set_progress(self, text: str) -> None:
        with self._lock:
            self._progress = text

    def _load(self, model: Model) -> None:
        loaded, problem = None, None
        try:
            loaded = self._load_model(model, self._set_progress)
        except Exception as error:
            log.exception("Loading %s failed", model.id)
            reason = str(error) or type(error).__name__
            problem = f"{model.name} could not be loaded: {reason.rstrip('.')}."
        with self._lock:
            if loaded is not None:
                self._current = (model, loaded)  # releases the old model
            self._error = problem
            self._loading = None
            self._changes += 1
        if loaded is not None:
            self._has_model.set()

    def _work(self) -> None:
        self._has_model.wait()
        while True:
            session, utterance = self._jobs.get()
            session.add_result(self._transcribe(utterance))

    def _transcribe(self, utterance: np.ndarray) -> str:
        # Not kept in _work, where it would hold an old model in memory until the next utterance.
        with self._lock:
            _, model = self._current
        try:
            with self._busy:
                return model.transcribe(utterance)
        except Exception:
            log.exception("Transcription failed")
            return "[this part could not be transcribed]"
