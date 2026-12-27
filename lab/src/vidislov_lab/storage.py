"""Saved speakers, recordings and corrections: a SQLite database with WAV files beside it."""

import sqlite3
import uuid
import wave
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from vidislov.segmenter import SAMPLE_RATE

DATA_FOLDER = Path("data")  # in the project root, where the scripts start Python

SPLITS = ("train", "test")
GRADES = ("correct", "small mistakes", "meaning lost")

VERSION = 1
SCHEMA = """
BEGIN;
CREATE TABLE speakers (
    id TEXT PRIMARY KEY,
    nickname TEXT NOT NULL UNIQUE,
    consent_version INTEGER NOT NULL,
    consent_at TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'test'))
);
CREATE TABLE clips (
    id TEXT PRIMARY KEY,
    speaker_id TEXT NOT NULL REFERENCES speakers (id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('read', 'free')),
    prompt TEXT,
    correct_text TEXT NOT NULL,
    duration_s REAL NOT NULL
);
CREATE TABLE transcriptions (
    clip_id TEXT NOT NULL REFERENCES clips (id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    output TEXT NOT NULL,
    processing_s REAL NOT NULL,
    grade TEXT CHECK (grade IN ('correct', 'small mistakes', 'meaning lost')),
    PRIMARY KEY (clip_id, model_id)
);
PRAGMA user_version = 1;
COMMIT;
"""


@dataclass(frozen=True)
class Speaker:
    id: str
    nickname: str
    consent_version: int
    split: str
    clips: int


@dataclass(frozen=True)
class Transcription:
    model_id: str
    output: str  # exactly what the model returned
    processing_s: float
    grade: str | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Storage:
    """Opens the database for each operation, so any thread can use it."""

    def __init__(self, folder: Path = DATA_FOLDER):
        self._folder = folder
        (folder / "audio").mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                db.executescript(SCHEMA)
            elif version != VERSION:
                raise RuntimeError(f"{folder} has data version {version}, expected {VERSION}")

    def audio_path(self, clip_id: str) -> Path:
        return self._folder / "audio" / f"{clip_id}.wav"

    def speakers(self) -> list[Speaker]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT s.id, s.nickname, s.consent_version, s.split, COUNT(c.id) "
                "FROM speakers s LEFT JOIN clips c ON c.speaker_id = s.id "
                "GROUP BY s.id ORDER BY s.nickname"
            ).fetchall()
        return [Speaker(*row) for row in rows]

    def speaker(self, speaker_id: str) -> Speaker:
        for speaker in self.speakers():
            if speaker.id == speaker_id:
                return speaker
        raise ValueError("This speaker does not exist any more.")

    def find_speaker(self, nickname: str) -> Speaker | None:
        # SQLite ignores case only for ASCII letters, which is not enough for Czech.
        wanted = nickname.strip().casefold()
        return next((s for s in self.speakers() if s.nickname.casefold() == wanted), None)

    def add_speaker(self, nickname: str, split: str, consent_version: int) -> str:
        """Add someone who has agreed to the consent text. The split cannot be changed later."""
        nickname = " ".join(nickname.split())
        if not nickname:
            raise ValueError("Enter a nickname.")
        if split not in SPLITS:
            raise ValueError("Choose what the voice is used for.")
        if self.find_speaker(nickname):
            raise ValueError(f"The nickname {nickname} is already used.")
        speaker_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO speakers (id, nickname, consent_version, consent_at, split) "
                "VALUES (?, ?, ?, ?, ?)",
                (speaker_id, nickname, consent_version, _now(), split),
            )
        return speaker_id

    def renew_consent(self, speaker_id: str, consent_version: int) -> None:
        with self._connect() as db:
            db.execute(
                "UPDATE speakers SET consent_version = ?, consent_at = ? WHERE id = ?",
                (consent_version, _now(), speaker_id),
            )

    def delete_speaker(self, speaker_id: str) -> None:
        """Delete a speaker with all their clips, texts and audio files."""
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")  # no clip can be added in the meantime
            clips = db.execute("SELECT id FROM clips WHERE speaker_id = ?", (speaker_id,))
            # Files first: if one cannot be deleted, the rows stay and this can be repeated.
            for (clip_id,) in clips.fetchall():
                self.audio_path(clip_id).unlink(missing_ok=True)
            db.execute("DELETE FROM speakers WHERE id = ?", (speaker_id,))

    def add_clip(
        self,
        speaker_id: str,
        mode: str,
        prompt: str | None,
        correct_text: str,
        audio: np.ndarray,
        transcriptions: Sequence[Transcription],
    ) -> str:
        """Save a recording (mono, 16 kHz, int16) with its texts. Saves everything or nothing."""
        if audio.dtype != np.int16 or audio.ndim != 1:
            raise ValueError("audio must be mono int16")
        clip_id = uuid.uuid4().hex
        path = self.audio_path(clip_id)
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO clips "
                    "(id, speaker_id, created_at, mode, prompt, correct_text, duration_s) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        clip_id,
                        speaker_id,
                        _now(),
                        mode,
                        prompt,
                        correct_text,
                        len(audio) / SAMPLE_RATE,
                    ),
                )
                db.executemany(
                    "INSERT INTO transcriptions (clip_id, model_id, output, processing_s, grade) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        (clip_id, t.model_id, t.output, t.processing_s, t.grade)
                        for t in transcriptions
                    ],
                )
                with wave.open(str(path), "wb") as file:
                    file.setnchannels(1)
                    file.setsampwidth(2)
                    file.setframerate(SAMPLE_RATE)
                    file.writeframes(audio.astype("<i2").tobytes())
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return clip_id

    def read_prompts(self, speaker_id: str) -> set[str]:
        """Return the phrases this speaker has already read."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT prompt FROM clips WHERE speaker_id = ? AND mode = 'read'", (speaker_id,)
            ).fetchall()
        return {prompt for (prompt,) in rows}

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._folder / "lab.sqlite")
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("PRAGMA secure_delete = ON")  # overwrite deleted texts in the file
            with db:  # commit, or roll back after an error
                yield db
        finally:
            db.close()
