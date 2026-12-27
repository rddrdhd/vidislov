"""The phrases to read (lab/phrases) and the consent text (lab/consent). No Gradio here."""

import random
from collections.abc import Callable, Collection, Sequence
from pathlib import Path

from vidislov_lab.compare import words
from vidislov_lab.storage import SPLITS

LAB_FOLDER = Path(__file__).parents[2]


def read_phrases(folder: Path = LAB_FOLDER / "phrases") -> dict[str, list[str]]:
    """Return the phrases for each split. No phrase may be there twice, even in the other split."""
    phrases: dict[str, list[str]] = {}
    seen: set[str] = set()
    for split in SPLITS:
        lines = (folder / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        phrases[split] = [line.strip() for line in lines if line.strip() and line[0] != "#"]
        for phrase in phrases[split]:
            if words(phrase) in seen:
                raise ValueError(f"{split}.txt: this phrase is already used: {phrase}")
            seen.add(words(phrase))
    return phrases


def next_phrase(
    phrases: Sequence[str],
    done: Collection[str],
    last: str | None = None,
    choose: Callable[[Sequence[str]], str] = random.choice,
) -> str | None:
    """Return a phrase not read yet, or None. `last` was skipped, so it comes only if alone."""
    left = [phrase for phrase in phrases if phrase not in done]
    others = [phrase for phrase in left if phrase != last]
    return choose(others or left) if left else None


def read_consent(folder: Path = LAB_FOLDER / "consent") -> tuple[int, str]:
    """Return the newest version of the consent text and its number, which is the file name."""
    path = max(folder.glob("*.md"), key=lambda path: int(path.stem))
    return int(path.stem), path.read_text(encoding="utf-8")
