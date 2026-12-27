"""Turn audio chunks from a browser into the blocks the core segmenter expects."""

import av
import numpy as np

from vidislov.segmenter import BLOCK_SIZE, SAMPLE_RATE, Segmenter

MIN_RECORDING_S = 0.5
MAX_RECORDING_S = 30  # Whisper is trained on pieces of at most 30 seconds
MIN_PEAK = 0.01  # of full scale; a muted microphone stays below this


def to_mono_float(samples: np.ndarray) -> np.ndarray:
    """Convert (n,) or (n, channels) samples, signed integer or float, to mono float32."""
    scale = 1.0
    if np.issubdtype(samples.dtype, np.signedinteger):
        scale = -float(np.iinfo(samples.dtype).min)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    return (samples / scale).astype(np.float32)


class StreamAdapter:
    """Holds the state of one audio stream. Not thread-safe."""

    def __init__(self, segmenter: Segmenter | None = None):
        self._segmenter = segmenter or Segmenter()
        self._rate = SAMPLE_RATE
        self._resampler: av.AudioResampler | None = None
        self._rest = np.empty(0, dtype=np.float32)

    def feed(self, sample_rate: int, samples: np.ndarray) -> list[np.ndarray]:
        """Take a chunk of any size and return the utterances that ended in it."""
        if len(samples) == 0:
            return []
        audio = to_mono_float(samples)
        if sample_rate != self._rate:  # another microphone
            audio_before = self._end_resampling()
            self._rate = sample_rate
        else:
            audio_before = np.empty(0, dtype=np.float32)
        return self._segment(np.concatenate([audio_before, self._resample(audio)]))

    def flush(self) -> list[np.ndarray]:
        """End the stream and return any speech that was still unfinished."""
        utterances = self._segment(self._end_resampling())
        if len(self._rest):
            padding = np.zeros(BLOCK_SIZE - len(self._rest), dtype=np.float32)
            utterances += self._segment(padding)
        last = self._segmenter.flush()
        return utterances if last is None else [*utterances, last]

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        if self._rate == SAMPLE_RATE:
            return audio
        if self._resampler is None:
            # Kept between chunks: resampling each chunk alone causes clicks at the edges.
            self._resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = self._rate
        return self._join(self._resampler.resample(frame))

    def _end_resampling(self) -> np.ndarray:
        """Return the samples the resampler still holds, and forget it."""
        if self._resampler is None:
            return np.empty(0, dtype=np.float32)
        tail = self._join(self._resampler.resample(None))
        self._resampler = None
        return tail

    @staticmethod
    def _join(frames: list[av.AudioFrame]) -> np.ndarray:
        parts = [frame.to_ndarray().reshape(-1) for frame in frames]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)

    def _segment(self, audio: np.ndarray) -> list[np.ndarray]:
        audio = np.concatenate([self._rest, audio])
        end = len(audio) - len(audio) % BLOCK_SIZE
        self._rest = audio[end:]
        blocks = (audio[i : i + BLOCK_SIZE] for i in range(0, end, BLOCK_SIZE))
        return [u for block in blocks if (u := self._segmenter.feed(block)) is not None]


def read_recording(path: str) -> np.ndarray:
    """Read a whole audio file as mono int16 at 16 kHz, the format in which clips are saved."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    frames: list[av.AudioFrame | None] = []
    with av.open(path) as file:
        for frame in file.decode(audio=0):
            frames += resampler.resample(frame)
    frames += resampler.resample(None)
    # The last call returns [None] if the file already had the right format.
    parts = [frame.to_ndarray().reshape(-1) for frame in frames if frame is not None]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int16)


def recording_problem(audio: np.ndarray) -> str | None:
    """Return why an int16 recording is not worth keeping, or None if it is fine."""
    duration = len(audio) / SAMPLE_RATE
    if duration < MIN_RECORDING_S:
        return "The recording is too short. Record again."
    if duration > MAX_RECORDING_S:
        return f"The recording is longer than {MAX_RECORDING_S} seconds. Record a shorter one."
    if np.abs(to_mono_float(audio)).max() < MIN_PEAK:
        return "The recording is silent. Check the microphone and record again."
    return None
