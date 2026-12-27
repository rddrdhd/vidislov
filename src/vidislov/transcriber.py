"""Speech recognition backend. Swap the model here without touching the rest of the app."""

import numpy as np


class Transcriber:
    def __init__(self, model: str = "small"):
        # Imported here because it is slow, and tests do not need it.
        from faster_whisper import WhisperModel

        self._model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe mono float32 audio sampled at 16 kHz."""
        segments, _ = self._model.transcribe(
            audio,
            language="cs",
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()
