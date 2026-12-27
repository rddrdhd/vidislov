import sqlite3
import wave
from contextlib import closing

import numpy as np
import pytest
from vidislov_lab import speakers
from vidislov_lab.storage import Storage, Transcription

SPEECH = np.arange(-8_000, 8_000, dtype=np.int16)  # one second
OUTPUTS = [
    Transcription("a", "dobrej den", 0.5, "correct"),
    Transcription("b", "dobrý sen", 0.1, "meaning lost"),
]


@pytest.fixture
def storage(tmp_path):
    return Storage(tmp_path / "data")


def add_clip(storage, speaker_id, prompt="Dobrý den.", transcriptions=OUTPUTS):
    return storage.add_clip(speaker_id, "read", prompt, "Dobrej den.", SPEECH, transcriptions)


def rows(storage, table):
    with closing(sqlite3.connect(storage._folder / "lab.sqlite")) as db:
        return db.execute(f"SELECT * FROM {table}").fetchall()


def audio_files(storage):
    return sorted(storage.audio_path("x").parent.iterdir())


def test_a_saved_clip_is_intact_after_a_restart(tmp_path):
    storage = Storage(tmp_path / "data")
    speaker_id = storage.add_speaker(" Jiří ", "test", consent_version=1)
    clip_id = add_clip(storage, speaker_id)

    again = Storage(tmp_path / "data")
    (speaker,) = again.speakers()
    assert (speaker.nickname, speaker.split, speaker.clips) == ("Jiří", "test", 1)
    ((id, owner, _, mode, prompt, correct, duration),) = rows(again, "clips")
    assert (id, owner, mode, prompt) == (clip_id, speaker_id, "read", "Dobrý den.")
    assert (correct, duration) == ("Dobrej den.", 1.0)
    assert sorted(rows(again, "transcriptions")) == [
        (clip_id, "a", "dobrej den", 0.5, "correct"),
        (clip_id, "b", "dobrý sen", 0.1, "meaning lost"),
    ]
    with wave.open(str(again.audio_path(clip_id)), "rb") as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, 2, 16_000)
        saved = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
    assert np.array_equal(saved, SPEECH)
    assert "Jiří" not in str(again.audio_path(clip_id))


def test_deleting_a_speaker_removes_their_rows_and_files_only(storage):
    leaving = storage.add_speaker("Eva", "train", 1)
    staying = storage.add_speaker("Petr", "train", 1)
    add_clip(storage, leaving)
    add_clip(storage, leaving)
    kept = add_clip(storage, staying)

    storage.delete_speaker(leaving)
    assert [speaker.nickname for speaker in storage.speakers()] == ["Petr"]
    assert [row[0] for row in rows(storage, "clips")] == [kept]
    assert {row[0] for row in rows(storage, "transcriptions")} == {kept}
    assert audio_files(storage) == [storage.audio_path(kept)]


def test_a_failed_save_leaves_nothing_behind(storage):
    speaker_id = storage.add_speaker("Eva", "train", 1)
    with pytest.raises(sqlite3.IntegrityError):
        add_clip(storage, "nobody")
    with pytest.raises(sqlite3.IntegrityError):
        add_clip(storage, speaker_id, transcriptions=[Transcription("a", "x", 0.1, "great")])
    assert rows(storage, "clips") == rows(storage, "transcriptions") == []
    assert audio_files(storage) == []


def test_speakers_need_a_split_and_a_free_nickname(storage):
    storage.add_speaker("Řehoř", "test", 1)
    with pytest.raises(ValueError, match="already used"):
        storage.add_speaker("řehoř", "train", 1)
    with pytest.raises(ValueError, match="nickname"):
        storage.add_speaker("  ", "train", 1)
    with pytest.raises(ValueError, match="used for"):
        storage.add_speaker("Eva", None, 1)
    assert len(storage.speakers()) == 1


def test_consent_can_be_renewed(storage):
    speaker_id = storage.add_speaker("Eva", "train", 1)
    storage.renew_consent(speaker_id, 2)
    assert storage.speaker(speaker_id).consent_version == 2


def test_read_prompts_belong_to_one_speaker(storage):
    eva, petr = storage.add_speaker("Eva", "train", 1), storage.add_speaker("Petr", "train", 1)
    add_clip(storage, eva, "Ahoj.")
    storage.add_clip(eva, "free", None, "Nazdar.", SPEECH, [])
    assert storage.read_prompts(eva) == {"Ahoj."}
    assert storage.read_prompts(petr) == set()


def test_delete_command_asks_first(storage, capsys):
    add_clip(storage, storage.add_speaker("Řehoř", "train", 1))
    assert speakers.main([], storage) == 0
    assert "Řehoř: 1 clips, train" in capsys.readouterr().out
    assert speakers.main(["--delete", "nobody"], storage) == 1
    assert speakers.main(["--delete", "řehoř"], storage, ask=lambda question: "no") == 1
    assert len(storage.speakers()) == 1
    assert speakers.main(["--delete", "řehoř"], storage, ask=lambda question: "Řehoř") == 0
    assert storage.speakers() == []
    assert audio_files(storage) == []
