import numpy as np

from vidislov.segmenter import BLOCK_SIZE, SAMPLE_RATE, Segmenter

LOUD = np.full(BLOCK_SIZE, 0.1, dtype=np.float32)
QUIET = np.zeros(BLOCK_SIZE, dtype=np.float32)


def feed_all(segmenter, blocks):
    return [u for b in blocks if (u := segmenter.feed(b)) is not None]


def test_silence_gives_nothing():
    assert feed_all(Segmenter(), [QUIET] * 200) == []


def test_speech_then_pause_gives_one_utterance():
    result = feed_all(Segmenter(), [QUIET] * 50 + [LOUD] * 40 + [QUIET] * 50)
    assert len(result) == 1
    assert np.count_nonzero(result[0]) == 40 * BLOCK_SIZE


def test_keeps_audio_from_just_before_speech():
    result = feed_all(Segmenter(preroll_s=0.3), [QUIET] * 50 + [LOUD] * 40 + [QUIET] * 50)
    first_loud_sample = np.flatnonzero(result[0])[0]
    assert first_loud_sample == 10 * BLOCK_SIZE


def test_short_click_is_ignored():
    assert feed_all(Segmenter(), [LOUD] * 2 + [QUIET] * 50) == []


def test_long_speech_is_split():
    result = feed_all(Segmenter(max_s=3.0), [LOUD] * 200)
    assert [len(u) for u in result] == [3 * SAMPLE_RATE] * 2


def test_flush_returns_unfinished_speech():
    segmenter = Segmenter()
    assert feed_all(segmenter, [LOUD] * 40) == []
    assert len(segmenter.flush()) == 40 * BLOCK_SIZE
    assert segmenter.flush() is None


def test_flush_ignores_silence_and_clicks():
    segmenter = Segmenter()
    feed_all(segmenter, [QUIET] * 50)
    assert segmenter.flush() is None
    feed_all(segmenter, [LOUD] * 2)
    assert segmenter.flush() is None


def test_flush_forgets_audio_from_before():
    segmenter = Segmenter()
    feed_all(segmenter, [QUIET] * 50)
    segmenter.flush()
    feed_all(segmenter, [LOUD] * 40)
    assert len(segmenter.flush()) == 40 * BLOCK_SIZE
