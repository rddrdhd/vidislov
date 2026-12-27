# vidislov: live Czech speech-to-text

Speak Czech into a microphone and read it as text. Everything runs locally: after the model is
downloaded, no audio leaves your computer.

The long-term goal is a model small enough for wearable hardware, such as glasses that show live
captions to deaf and hard-of-hearing people.

**Status:** early prototype. Text appears after each pause in speech, not word by word.
Do not rely on it where a mistake could cause harm.

## Requirements

- Python 3.11 or newer
- A microphone
- About 1 GB of free disk space (no graphics card needed)

## How to run (Windows)

In PowerShell, from the project folder:

```powershell
.\scripts\setup.ps1   # once: creates .venv and installs everything
.\scripts\test.ps1    # optional: check that it works
.\scripts\run.ps1     # start; Ctrl+C stops
```

The first run downloads the model (about 480 MB).

If PowerShell says that running scripts is disabled, allow local scripts for your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## How to run (Linux, macOS)

Not tested yet. On Linux, install PortAudio first (`sudo apt install libportaudio2`).

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
.venv/bin/vidislov
```

## Options

```powershell
.\scripts\run.ps1 --model base       # smaller and faster, less accurate
.\scripts\run.ps1 --list-devices     # show microphones
.\scripts\run.ps1 --device 1         # use microphone number 1
.\scripts\run.ps1 --threshold 0.02   # raise in a noisy room, lower if speech is missed
```

## Lab (web page)

The lab is a separate package with a web page for trying models. It opens only on your own
computer. Run `setup.ps1` first, then:

```powershell
.\scripts\setup-lab.ps1   # once, and after updates: installs the lab into the same .venv
.\scripts\lab.ps1         # start and open the page; Ctrl+C stops
```

Press the record button on the **Live** tab, allow the microphone, and speak. Text appears after each
pause. The line above the text shows what is happening, including when transcription falls behind.
The Live tab does not keep audio: the browser's short pieces are deleted as soon as they are read.
The **Analytics** tab is not built yet.

### Models

Choose the model at the top of the **Live** tab. The list shows each model's download size and
whether it is already on your computer. A model is downloaded the first time you choose it. The
previous model keeps working until the new one is ready, and stays in use if the new one fails to
load.

| Model | Download | License |
| --- | --- | --- |
| [Whisper tiny](https://huggingface.co/Systran/faster-whisper-tiny) | 78 MB | MIT |
| [Whisper base](https://huggingface.co/Systran/faster-whisper-base) | 148 MB | MIT |
| [Whisper small](https://huggingface.co/Systran/faster-whisper-small) (default) | 486 MB | MIT |
| [Whisper small, Czech](https://huggingface.co/fayx/faster-whisper-small-cs) by fayx | 485 MB | Apache 2.0 |
| [FastConformer small, Czech](https://huggingface.co/comodoro/stt_cs_fastconformer_ctc_small) by Vojtěch Drábek | 21 MB | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

To add a Whisper-type model in CTranslate2 format, add an entry to
[lab/models.toml](lab/models.toml), which explains the fields, and restart the lab. Check the
model's license first.

### Training data

The **Training** tab collects recordings for testing and training models. It does not train anything.

1. Choose who is speaking. A new speaker enters a nickname, agrees to the
   [consent text](lab/consent/1.md) (in Czech), and is used either for training or for testing. This
   cannot be changed later. For testing, pick 2 or 3 different voices.
2. Read the phrase shown, or choose **Speak freely**. Press stop when done.
3. If something else was said, correct the text. Words that a model got wrong are marked.
4. Grade each text and save.

All chosen models transcribe the same recording, one after another. Their texts are shown in random
order without model names, so that every model is graded fairly; the names appear after saving. Texts
with the same words are graded together. Fewer models are faster: change them under
**Models to compare**.

The phrases are in [lab/phrases/](lab/phrases/), written for this project.

Everything is saved in `data/`, which git ignores:

- `data/lab.sqlite`: speakers, texts and grades
- `data/audio/`: recordings as WAV files with random names

**Back it up.** `data/` is the only copy. Stop the lab, then copy the whole folder to a disk that
only you can read, for example:

```powershell
Copy-Item data "E:\vidislov-backup-$(Get-Date -Format yyyy-MM-dd)" -Recurse
```

To restore it, stop the lab and copy the folder back as `data`.

**Delete a speaker** with all their recordings and texts. Delete them from your backups too, by
replacing old backups with a new one.

```powershell
.\scripts\speakers.ps1                     # list speakers
.\scripts\speakers.ps1 --delete NICKNAME   # asks before deleting
```

### Tests

`test.ps1` includes the lab's tests if the lab is installed.

## Secrets

No secrets are needed for the default model. If you need a Hugging Face token, put it in `.env`,
which setup creates from [.env.example](.env.example) and git ignores. Never commit a real token.
If you ever do, revoke it straight away: deleting it in a later commit does not remove it from
the history.

## Development

```powershell
.\scripts\lint.ps1        # check style
.\scripts\lint.ps1 -Fix   # fix style
```

| Path | Purpose |
| --- | --- |
| `src/vidislov/cli.py` | Command line and microphone loop |
| `src/vidislov/segmenter.py` | Splits audio into utterances at pauses |
| `src/vidislov/transcriber.py` | Speech model |
| `tests/` | Tests; they need no microphone or model |
| `lab/src/vidislov_lab/adapter.py` | Converts browser audio for the segmenter |
| `lab/models.toml` | List of models |
| `lab/src/vidislov_lab/models.py` | Reads the list, downloads and loads models |
| `lab/src/vidislov_lab/nemo.py` | Backend for FastConformer models |
| `lab/src/vidislov_lab/live.py` | Live sessions, model switching and the transcription worker |
| `lab/src/vidislov_lab/app.py` | Web page (Gradio) with the Live tab |
| `lab/src/vidislov_lab/training_tab.py` | Training tab |
| `lab/src/vidislov_lab/ui.py` | Theme, CSS and small parts shared by the tabs |
| `lab/src/vidislov_lab/compare.py` | Runs several models on one recording, prepares grading |
| `lab/src/vidislov_lab/storage.py` | Database and audio files in `data/` |
| `lab/src/vidislov_lab/speakers.py` | Command to list and delete speakers |
| `lab/src/vidislov_lab/texts.py` | Reads the phrases and the consent text |
| `lab/phrases/`, `lab/consent/` | Phrases to read, consent text by version |
| `lab/tests/` | Lab tests |
| `CLAUDE.md`, `.claude/` | Instructions and permissions for Claude Code |

## Roadmap

The current steps are described in [docs/plan/](docs/plan/README.md). In the longer run:

1. Working baseline with Whisper `small`
2. Measure word error rate, speed and memory on a fixed Czech test set
3. Compare with much smaller models, starting with
   [stt_cs_fastconformer_ctc_small](https://huggingface.co/comodoro/stt_cs_fastconformer_ctc_small)
   (21 MB quantized, CC BY 4.0; its author reports 15.5% word error rate on Common Voice Czech 21)
4. Fine-tune the best candidate
5. Word-by-word captions, then small hardware

## License

Code: [MIT](LICENSE). Models are downloaded separately under their own licenses; the default,
[faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small), is MIT.
