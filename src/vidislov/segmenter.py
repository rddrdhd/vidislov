"""Cut a continuous microphone stream into utterances at pauses."""

from collections import deque

import numpy as np

SAMPLE_RATE = 16_000
BLOCK_SIZE = 480  # 30 ms


def _blocks(seconds: float) -> int:
    return max(1, round(seconds * SAMPLE_RATE / BLOCK_SIZE))


class Segmenter:
    """Feed it blocks of BLOCK_SIZE samples; it returns an utterance when one ends."""

    def __init__(
        self,
        threshold: float = 0.01,
        pause_s: float = 0.6,
        min_speech_s: float = 0.25,
        max_s: float = 10.0,
        preroll_s: float = 0.3,
    ):
        self.threshold = threshold
        self._pause = _blocks(pause_s)
        self._min_speech = _blocks(min_speech_s)
        self._max = _blocks(max_s)
        # Audio kept from just before the first loud block, so soft word onsets survive.
        self._preroll: deque[np.ndarray] = deque(maxlen=_blocks(preroll_s))
        self._reset()

    def _reset(self) -> None:
        self._current: list[np.ndarray] = []
        self._loud = 0
        self._quiet_run = 0

    def feed(self, block: np.ndarray) -> np.ndarray | None:
        is_loud = float(np.sqrt(np.mean(np.square(block)))) >= self.threshold

        if not self._current:
            if not is_loud:
                self._preroll.append(block)
                return None
            self._current = list(self._preroll)
            self._preroll.clear()

        self._current.append(block)
        if is_loud:
            self._loud += 1
            self._quiet_run = 0
        else:
            self._quiet_run += 1

        if self._quiet_run < self._pause and len(self._current) < self._max:
            return None
        return self.flush()

    def flush(self) -> np.ndarray | None:
        """End the current utterance now and return it, or None if there was no speech."""
        # Very short sounds are clicks or knocks, not speech.
        utterance = np.concatenate(self._current) if self._loud >= self._min_speech else None
        self._reset()
        self._preroll.clear()
        return utterance
