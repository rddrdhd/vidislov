# Step 02: Model selection

**Goal:** choose which model the lab uses, and make adding a model easy.

**Needs:** step 01.

## Build

- `lab/models.toml`, the list of models. Each entry has a stable `id`, display name, backend, source
  (Hugging Face repo or local folder), pinned revision, license and optional notes. Example `id`s:
  `whisper-small`, `whisper-base`.
- A dropdown in the Live tab, showing download size and whether the model is already downloaded.
- Loading on selection with visible progress. Keep one model in memory and release the old one.
- If loading fails, show why and keep the previous model working.

## Models, in this order

1. Whisper `tiny`, `base` and `small` from Systran. They work with the current `Transcriber`.
2. A Czech fine-tuned Whisper in CTranslate2 format. Candidate:
   [fayx/faster-whisper-small-cs](https://huggingface.co/fayx/faster-whisper-small-cs) (Apache 2.0,
   but its model card is empty, so its origin is unverified).
3. [comodoro/stt_cs_fastconformer_ctc_small](https://huggingface.co/comodoro/stt_cs_fastconformer_ctc_small):
   ONNX, 21 MB quantized, CC BY 4.0 (credit required). The most interesting one for small hardware.

Number 3 is not Whisper and needs its own backend. The model card has no usage instructions, so first
find out what input features and vocabulary it expects, and whether an existing library such as
sherpa-onnx or onnx-asr can run it. Report back before writing feature extraction by hand. If it
turns into a big job, finish this step without it and add a separate step file.

## Design

- Every backend offers the same thing: `transcribe(audio) -> str`.
- Changing the model behind an `id` (new weights or revision) requires a new `id`. Steps 03 and 05
  store results by `id` and rely on this.
- Our own fine-tuned models will be local folders in `models/`, for example `vidislov-small-v1`.

## Not in this step

Comparing models. That is step 05.

## Done when

- The user has switched between at least two models and transcribed with both
- Adding a Whisper-type model takes only a new entry in `models.toml`
- Tests cover the model list, including unknown ids and duplicate ids
