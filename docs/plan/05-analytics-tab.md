# Step 05: Analytics tab

**Goal:** numbers that show which model to choose, compared fairly.

**Needs:** step 03 and some test clips. About 100 from 2 or more speakers is a reasonable start.

## Main idea

Run **every model on the same test clips** and compare those results. In step 03, all models chosen at
the time already transcribed the same recording, but the choice can change and models are added later.
Fill in what is missing. Compare the grades people gave only on clips graded for all compared models.

## Build

**Evaluation**, run with `.\scripts\evaluate.ps1`, not from the UI, because it can take long. It runs
the chosen models on a test set, saves results to the database and skips what is already done.

**Test sets**, always reported separately:
- our `test` speakers
- a public Czech set. Candidate: the Czech part of
  [FLEURS](https://huggingface.co/datasets/google/fleurs); confirm its license. Beware of Common
  Voice: many Czech models were trained on it, which can make their results look too good.

**Tab contents**
- A table with one row per model, and the best value in each column marked
- Word error rate against model size. The best models for glasses are small *and* accurate.
- Breakdown by speaker, to see whether a model fails for some voices
- The worst mistakes: correct text beside the output, with playback
- Data overview: number of clips and minutes per speaker and split, and the grades people gave

## Numbers

| Number | Meaning |
| --- | --- |
| Word error rate (WER) | Share of words wrong, missing or added. Main number; lower is better. |
| Character error rate (CER) | Same for letters. Useful in Czech, where a wrong ending costs a whole word. |
| Speed | Processing time divided by audio length. Must be well below 1 for live use. |
| Delay | Time from the end of an utterance to its text: middle and slowest 5% |
| Peak memory | Decides which hardware can run it |
| Size on disk | Same |

- Use an established library such as `jiwer` for WER and CER.
- Compute WER over all words together, not as an average of per-clip values.
- Normalize both texts the same way first: lowercase, no punctuation, consistent numbers. Keep
  diacritics, because they change meaning. Version these rules, since changing them changes scores.
- Show the number of clips and an uncertainty range (bootstrap). With 100 clips, a difference of one
  or two points may be chance.
- Speed depends on the computer: save its name with the results, and compare speed only between runs
  on the same one.
- Measure memory in a separate process per model.

Read the `dataviz` skill, if available, before making charts.

## Not in this step

Automatically choosing a winner. Show the numbers; the user decides.

## Done when

- At least 3 models are compared on the same clips
- Running the evaluation again repeats no work
- Tests check normalization and WER against examples worked out by hand
