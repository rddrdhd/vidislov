# vidislov

Live Czech speech-to-text. Long-term goal: a model small enough for wearable hardware such as
glasses, giving deaf people live captions. Model size and latency matter as much as accuracy.

## Working agreement

- **The user runs the commands.** Do not run the app, tests, linter, installs, downloads, training
  or any git command that changes state. Give the exact command and wait for the output.
- Reading and searching files, and read-only git (`status`, `diff`, `log`), are fine.
- Put any repeated or multi-step command in a script in `scripts/` and document it in README.md.
- Never claim something works unless the user has run it and shared the result.
- When a change is ready, suggest the git commands and a commit message.

## Public repository

- Everything committed is public. Secrets go in `.env`; add each new variable to `.env.example`
  with no value. Do not read or print `.env`.
- Never commit models, datasets or voice recordings (`models/` and `data/` are ignored).
- Check and record the license of every model or dataset before using it.

## Commands (PowerShell, from the project root)

- `.\scripts\setup.ps1`: create `.venv`, install everything
- `.\scripts\run.ps1`: start the app; arguments are passed on
- `.\scripts\test.ps1`: pytest; arguments are passed on
- `.\scripts\lint.ps1`: ruff; `-Fix` applies fixes
- `.\scripts\setup-lab.ps1`: install the lab into the same `.venv`
- `.\scripts\lab.ps1`: start the lab web page
- `.\scripts\speakers.ps1`: list saved speakers; `--delete NICKNAME` removes one with all clips

Scripts must work in Windows PowerShell 5.1: ASCII only, no `&&`, check `$LASTEXITCODE`.

## Code

`src/vidislov/`: `cli.py` (microphone loop) -> `segmenter.py` (split at pauses) ->
`transcriber.py` (the only file that knows about the speech model).

Tests must not need a microphone, a model download or the network.

## Plan

Work is split into steps in `docs/plan/`, one session per step. Read `docs/plan/README.md` first: it
has the order, status and decisions. Stay within the current step, and update its status when the
user confirms it is done.
