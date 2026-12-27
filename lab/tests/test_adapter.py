import numpy as np
import pytest
from vidislov_lab.adapter import StreamAdapter, to_mono_float

from vidislov.segmenter import SAMPLE_RATE


def tone(seconds, rate, hz=440):
    return 0.5 * np.sin(2 * np.pi * hz * np.arange(round(seconds * rate)) / rate)


def int16(audio):
    return (audio * 32767).astype(np.int16)


def run(rate, samples, chunk_sizes):
    """Feed samples in chunks, cycling through the sizes, and return all utterances."""
    adapter = StreamAdapter()
    utterances, start, i = [], 0, 0
    while start < len(samples):
        size = chunk_sizes[i % len(chunk_sizes)]
        utterances += adapter.feed(rate, samples[start : start + size])
        start, i = start + size, i + 1
    return utterances + adapter.flush()


def test_int16_stereo_becomes_mono_float():
    stereo = np.array([[16384, 0], [-32768, -32768]], dtype=np.int16)
    mono = to_mono_float(stereo)
    assert mono.dtype == np.float32
    np.testing.assert_allclose(mono, [0.25, -1.0])


@pytest.mark.parametrize("rate", [16_000, 44_100, 48_000])
def test_resampling_keeps_length_and_pitch(rate):
    [utterance] = run(rate, int16(tone(2, rate)), [rate // 4])
    assert utterance.dtype == np.float32
    assert len(utterance) == pytest.approx(2 * SAMPLE_RATE, abs=500)
    spectrum = np.abs(np.fft.rfft(utterance))
    peak = np.fft.rfftfreq(len(utterance), 1 / SAMPLE_RATE)[spectrum.argmax()]
    assert peak == pytest.approx(440, abs=2)


@pytest.mark.parametrize("rate", [16_000, 48_000])
def test_uneven_chunks_give_the_same_audio_as_one_chunk(rate):
    samples = int16(tone(1.5, rate))
    [whole] = run(rate, samples, [len(samples)])
    [pieces] = run(rate, samples, [1, 777, 12_345, 50])
    np.testing.assert_allclose(pieces, whole, atol=1e-4)


def test_stereo_stream():
    mono = int16(tone(1, 48_000))
    [utterance] = run(48_000, np.column_stack([mono, mono]), [12_000])
    [expected] = run(48_000, mono, [12_000])
    np.testing.assert_allclose(utterance, expected, atol=1e-4)


def test_pause_ends_an_utterance_without_flush():
    adapter = StreamAdapter()
    samples = int16(np.concatenate([tone(1, 48_000), np.zeros(48_000)]))
    assert len(adapter.feed(48_000, samples)) == 1
    assert adapter.flush() == []


def test_flush_returns_unfinished_speech_once():
    adapter = StreamAdapter()
    assert adapter.feed(48_000, int16(tone(1, 48_000))) == []
    assert len(adapter.flush()) == 1
    assert adapter.flush() == []


def test_can_be_used_again_after_flush_and_at_another_rate():
    adapter = StreamAdapter()
    adapter.feed(48_000, int16(tone(1, 48_000)))
    adapter.flush()
    adapter.feed(44_100, int16(tone(0.5, 44_100)))
    adapter.feed(48_000, int16(tone(0.5, 48_000)))
    [utterance] = adapter.flush()
    assert len(utterance) == pytest.approx(SAMPLE_RATE, abs=500)


def test_empty_chunk():
    assert StreamAdapter().feed(48_000, np.empty(0, dtype=np.int16)) == []
