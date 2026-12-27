"""The list of models in lab/models.toml, and how to download and load them. No Gradio here."""

import re
import threading
import tomllib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from weakref import WeakValueDictionary

from vidislov.transcriber import Transcriber
from vidislov_lab.live import SpeechModel
from vidislov_lab.nemo import NemoCtcTranscriber

MODELS_FILE = Path(__file__).parents[2] / "models.toml"


@dataclass(frozen=True)
class Backend:
    files: tuple[str, ...]  # what to download from a repository
    load: Callable[[Path], SpeechModel]


BACKENDS = {
    "whisper": Backend(
        ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"),
        lambda folder: Transcriber(str(folder)),
    ),
    "nemo-ctc": Backend(("*.int8.onnx", "*.vocab"), NemoCtcTranscriber),
}


@dataclass(frozen=True)
class ModelInfo:
    """One entry of models.toml, which explains the fields."""

    id: str
    name: str
    backend: str
    license: str
    repo: str | None = None
    revision: str | None = None
    download_mb: int | None = None
    folder: str | None = None
    notes: str = ""

    def __post_init__(self):
        if self.backend not in BACKENDS:
            raise ValueError(f"unknown backend '{self.backend}', use one of {list(BACKENDS)}")
        if (self.repo is None) == (self.folder is None):
            raise ValueError("needs either repo or folder")
        if self.repo is not None:
            # A branch name could start to mean other weights under the same id.
            if not re.fullmatch(r"[0-9a-f]{40}", self.revision or ""):
                raise ValueError("revision must be a full commit hash")
            if not self.download_mb:
                raise ValueError("needs download_mb")


def read_models(path: Path = MODELS_FILE) -> dict[str, ModelInfo]:
    """Return the models by id, in the order of the file."""
    models: dict[str, ModelInfo] = {}
    entries = tomllib.loads(path.read_text(encoding="utf-8")).get("models", [])
    for number, entry in enumerate(entries, start=1):
        label = f"{path.name}, model {number} ({entry.get('id', 'no id')})"
        try:
            model = ModelInfo(**entry)
        except (TypeError, ValueError) as error:  # TypeError: missing or misspelled field
            raise ValueError(f"{label}: {error}") from error
        if model.id in models:
            raise ValueError(f"{label}: this id is already used")
        models[model.id] = model
    return models


def find_model(models: dict[str, ModelInfo], model_id: str) -> ModelInfo:
    if model_id not in models:
        raise ValueError(f"Unknown model '{model_id}', use one of {list(models)}")
    return models[model_id]


def local_files(model: ModelInfo) -> Path | None:
    """Return the folder with the model if it is complete on this computer. Never downloads."""
    if model.folder is not None:
        folder = Path(model.folder)
        return folder if folder.is_dir() else None

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        folder = snapshot_download(
            model.repo,
            revision=model.revision,
            allow_patterns=list(BACKENDS[model.backend].files),
            local_files_only=True,
        )
    except LocalEntryNotFoundError:
        return None
    return Path(folder)


def label(model: ModelInfo) -> str:
    """Name, size and whether the model is here already, for the list in the UI."""
    is_here = local_files(model) is not None
    if model.folder is not None:
        return f"{model.name} (local folder{'' if is_here else ', missing'})"
    return f"{model.name} ({model.download_mb} MB, {'' if is_here else 'not '}downloaded)"


def load_model(model: ModelInfo, on_progress: Callable[[str], None]) -> SpeechModel:
    """Load a model, downloading it first if needed. Reports what it is doing to on_progress."""
    folder = local_files(model)
    if folder is None:
        if model.folder is not None:
            raise FileNotFoundError(f"There is no folder {Path(model.folder).resolve()}")
        folder = _download(model, on_progress)
    on_progress("Loading into memory")
    return BACKENDS[model.backend].load(folder)


class SharedModels:
    """Loads models like `load`, but a model that is still in use somewhere is not loaded again."""

    def __init__(self, load: Callable[[ModelInfo, Callable[[str], None]], SpeechModel]):
        self._load = load
        self._lock = threading.Lock()
        self._loading: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)
        # Forgets a model when nobody uses it, so its memory is released.
        self._loaded: WeakValueDictionary[str, SpeechModel] = WeakValueDictionary()

    def __call__(self, model: ModelInfo, on_progress: Callable[[str], None]) -> SpeechModel:
        with self._lock:
            loading = self._loading[model.id]
        with loading:  # one lock per model, so a long download does not block the others
            loaded = self._loaded.get(model.id)
            if loaded is None:
                loaded = self._load(model, on_progress)
                self._loaded[model.id] = loaded
            return loaded


def _download(model: ModelInfo, on_progress: Callable[[str], None]) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import tqdm

    most_mb = 0.0

    def on_bytes(count: float) -> None:
        nonlocal most_mb
        most_mb = min(max(most_mb, count / 1e6), model.download_mb)
        on_progress(f"Downloading, {most_mb:.0f} of {model.download_mb} MB")

    class ProgressBar(tqdm):
        """The normal bar in the terminal, which also reports to the page.

        huggingface_hub makes one bar for bytes received, one for bytes written and one for files.
        Depending on the kind of download only one of the byte bars may move, so on_bytes uses
        whichever is further.
        """

        def __init__(self, *args, **kwargs):
            self._counts_bytes = kwargs.get("unit") == "B"
            self._count = 0.0  # tqdm's own count stands still when the terminal bar is off
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if self._counts_bytes:
                self._count += n or 0
                on_bytes(self._count)
            return super().update(n)

    on_bytes(0)
    folder = snapshot_download(
        model.repo,
        revision=model.revision,
        allow_patterns=list(BACKENDS[model.backend].files),
        tqdm_class=ProgressBar,
    )
    return Path(folder)
