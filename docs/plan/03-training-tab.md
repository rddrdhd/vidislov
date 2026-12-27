# Step 03: Training tab (data collection)

**Goal:** record a phrase, see what the model heard, grade and correct it, and save it for testing
and training. This tab collects data; the training itself is step 06.

**Needs:** step 02.

## Flow

1. Choose or enter a nickname, and agree to the consent text the first time.
2. Choose a mode:
   - **Read a phrase:** the app shows a Czech sentence. It is the correct text, so mistakes can be
     found automatically.
   - **Speak freely:** say anything. The model's output is the starting point for the correction.
3. Record, play back, re-record if needed.
4. See the model's output. Grade it: *correct*, *small mistakes*, *meaning lost*.
5. Fix the text if needed. In reading mode, fix it if you said something other than the phrase.
6. Save and go to the next one, or skip.

Aim for under 20 seconds per phrase, or friends will stop doing it. Show how many each person has done.

Tell people to write exactly what was said, including colloquial forms (*dobrej*, not *dobrý*), with
normal punctuation and numbers written as words.

## Storage

`data/lab.sqlite` plus `data/audio/<clip id>.wav` (mono, 16 kHz, 16-bit). Use random ids; no names in
file names.

- `speakers`: id, nickname, consent version and time, split
- `clips`: id, speaker, time, mode, prompt, correct text, duration
- `transcriptions`: clip, model id, output, processing time, grade (empty if made by step 05)

Keep the model's original output unchanged; the correction goes in `clips`.

## Test and training split

Each speaker is `train` or `test`, never both, so tests measure voices the model has not heard. The
user picks the test speakers, ideally 2 or 3 different voices, and the choice stays fixed.

Phrases overlap too: divide the phrase list into a test part and a training part, and show each
speaker only their part.

## Phrases

A few hundred natural sentences in a text file in `lab/`, varied in length, with numbers, names,
questions, everyday conversation and rarer sounds such as *ř*. Common Voice sentences are a possible
source; confirm their license first and record it.

## Privacy

Voice recordings are personal data, and some speakers may be in the EU.

- The consent text says in plain Czech what is stored, where, why, who can access it, that a model
  trained on it may be published, and how to have it deleted. The user approves the wording.
- Nothing is saved before consent.
- Provide a way to delete a speaker with all their clips.
- Tell people not to say private things in free mode.
- Recordings stay in `data/`, outside git. Publishing them would need separate consent.

## Not in this step

Access for friends (04), statistics (05).

## Done when

- The user has recorded, corrected and saved about 10 phrases, and found them intact after a restart
- Deleting a speaker removes their rows and files, covered by a test
- Tests cover storage and the split, using a temporary folder
- README explains how to back up `data/`, the only copy of the recordings
