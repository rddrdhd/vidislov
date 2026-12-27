# Step 01: Live tab

**Goal:** a local web page where you start and stop listening and see the recognized text.

**Needs:** step 00.

## Build

- The `lab/` package as laid out in [README.md](README.md), with Gradio as its dependency.
- A page with three tabs: **Live**, **Training**, **Analytics**. The last two only say "coming soon".
- Live tab: start/stop, a text window that grows with each utterance, a clear button, and a visible
  state (loading model, listening, transcribing, stopped).
- Large, high-contrast text: the final users read this instead of hearing.
- `scripts/setup-lab.ps1` (installs `lab` into the same `.venv`) and `scripts/lab.ps1` (starts it).
  Make `test.ps1` and `lint.ps1` cover `lab/` without breaking for people who did not install it.
- README section on running the lab.

## Design

Reuse the core `Segmenter` and `Transcriber`; do not copy their logic. Between browser and core,
`lab` needs an adapter, written as a plain class that can be tested without Gradio:

1. Gradio delivers `(sample_rate, samples)` chunks, usually int16 at 44.1 or 48 kHz, maybe stereo.
2. Convert to mono float32 at 16 kHz. Resample with state kept between chunks; resampling each chunk
   alone causes clicks at the edges. PyAV's `AudioResampler` does this and is already installed
   through faster-whisper.
3. Cut into `BLOCK_SIZE` blocks, carrying the remainder over to the next chunk.
4. Feed the `Segmenter`.

The core needs one small addition: a public `Segmenter.flush()` that returns unfinished speech, so
pressing stop does not lose the last sentence. Use it in the command-line app on Ctrl+C as well.

## Watch out

- Check the current Gradio docs for `Audio.stream`; do not write its API from memory.
- Streaming has a `time_limit`, documented as 30 seconds by default. Live mode must run longer.
- Each browser session needs its own adapter and segmenter. Share one loaded model between sessions
  and let only one transcription run at a time.
- Transcription can be slower than speech. Nothing may be dropped silently; show when it lags.
- Bind to localhost only. Sharing is step 04.
- Turn off Gradio's usage analytics, and do not leave recordings in its temporary folder.

## Not in this step

Model selection, saving audio, sharing, word-by-word text.

## Done when

- Adapter tests cover resampling, stereo, uneven chunk sizes and flush
- The user has spoken for over 2 minutes without the stream ending, and stopping mid-sentence still
  shows that sentence
- The core has no new dependency
