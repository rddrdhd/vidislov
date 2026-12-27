# Plan

One file per step, one Claude Code session per step. Start each session with:

> Read docs/plan/README.md and docs/plan/01-live-tab.md, then do that step.

| Step | Result | Status |
| --- | --- | --- |
| [00 Rename](00-rename.md) | Code uses the name `vidislov` | code done, not confirmed |
| [01 Live tab](01-live-tab.md) | Web page with start/stop and live text | code written, not confirmed |
| [02 Model selection](02-model-selection.md) | Choose a model in the UI | todo |
| [03 Training tab](03-training-tab.md) | Record, grade and correct phrases; saved as data | todo |
| [04 Sharing](04-sharing.md) | Friends can use it from their own devices | todo |
| [05 Analytics tab](05-analytics-tab.md) | Fair comparison of models and versions | todo |
| [06 Fine-tuning](06-fine-tuning.md) | First model trained on collected data | todo |

At the end of a step, update its status here and add anything the next steps need to know to
"Decisions".

## Decisions

**Two parts, one direction.** The core (`src/vidislov/`) stays minimal: audio in, text out. The UI,
data collection and evaluation live in `lab/`, a separate package with its own `pyproject.toml`.
`lab` imports the core; the core never imports `lab` or gains a dependency for it. This lets `lab/`
move to its own repository later.

```
src/vidislov/          core
lab/pyproject.toml     lab dependencies (Gradio etc.)
lab/src/vidislov_lab/  app, model list, storage, evaluation
lab/tests/
data/                  recordings and database; ignored by git
```

**Gradio for the UI.** It is Python only, has tabs and browser microphone streaming, and can make a
temporary public link for friends.

**SQLite for collected data**, with audio as WAV files beside it. It is in Python's standard library
and handles later corrections, deletions and analytics queries.

**Test data is never trained on.** See step 03 for how data is split. Without this rule, the
analytics numbers mean nothing.

**Lab internals (step 01).** `adapter.py` and `live.py` do not import Gradio; only `app.py` does.
`live.py` runs one worker thread that loads the model and does every transcription, one at a time.
Sessions are keyed by Gradio's session hash. The browser sends each piece of audio as a temporary WAV
file, which `app.py` deletes as soon as it is read.

## Can corrections improve the model?

Yes. Recordings paired with correct text are exactly what fine-tuning needs. What to expect:

- The first few hundred phrases are most valuable as a **test set** that shows which model is best.
- Improving a model for Czech speakers in general takes hours of varied speech, so step 06 combines
  our recordings with public Czech datasets.
- Data from a few friends mostly teaches the model those voices, microphones and topics.
- Phrases the model got right are useful too. Keep them all, not only the mistakes.
