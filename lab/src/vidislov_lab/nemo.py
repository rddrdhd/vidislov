"""Backend for NeMo CTC models in ONNX format, such as FastConformer."""

import shutil
import tempfile
from pathlib import Path

import numpy as np

from vidislov.segmenter import SAMPLE_RATE


class NemoCtcTranscriber:
    """Runs a folder with one *.int8.onnx file and one *.vocab file (token and number per line).

    onnx-asr computes the input features. It assumes NeMo's usual 80 mel bands and 8x subsampling.
    """

    def __init__(self, folder: Path):
        # Imported here because it is slow, and tests do not need it.
        import onnx_asr

        # onnx-asr expects fixed file names. It reads the files completely, so copies can go again.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            shutil.copyfile(_only_file(folder, "*.int8.onnx"), Path(temp, "model.int8.onnx"))
            shutil.copyfile(_only_file(folder, "*.vocab"), Path(temp, "vocab.txt"))
            self._model = onnx_asr.load_model(
                "nemo-conformer-ctc",
                temp,
                quantization="int8",
                providers=["CPUExecutionProvider"],
            )
        # A model that needs other features fails here, while loading, and not during speech.
        self.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe mono float32 audio sampled at 16 kHz."""
        return self._model.recognize(audio, sample_rate=SAMPLE_RATE).strip()


def _only_file(folder: Path, pattern: str) -> Path:
    files = list(folder.glob(pattern))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {pattern} file in {folder}, found {len(files)}")
    return files[0]
