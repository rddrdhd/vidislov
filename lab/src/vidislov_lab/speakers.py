"""List or delete saved speakers. Start it with scripts/speakers.ps1."""

import argparse
from collections.abc import Callable, Sequence

from vidislov_lab.storage import Storage


def main(
    argv: Sequence[str] | None = None,
    storage: Storage | None = None,
    ask: Callable[[str], str] = input,
) -> int:
    parser = argparse.ArgumentParser(prog="speakers.ps1", description=__doc__.splitlines()[0])
    parser.add_argument("--delete", metavar="NICKNAME", help="delete a speaker and all their clips")
    args = parser.parse_args(argv)
    storage = storage or Storage()

    if args.delete is None:
        for speaker in storage.speakers():
            print(f"{speaker.nickname}: {speaker.clips} clips, {speaker.split}")
        return 0

    speaker = storage.find_speaker(args.delete)
    if speaker is None:
        print(f"There is no speaker {args.delete}.")
        return 1
    print(f"This deletes {speaker.nickname} and {speaker.clips} clips for good.")
    if ask("Type the nickname again to confirm: ").strip() != speaker.nickname:
        print("Nothing was deleted.")
        return 1
    storage.delete_speaker(speaker.id)
    print("Deleted. Delete them from your backups too.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
