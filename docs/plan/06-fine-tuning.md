# Step 06: Fine-tuning

**Goal:** the first model trained on our data, with an honest answer to whether it is better.

**Needs:** step 05. Without a trusted baseline, an improvement cannot be shown.

This step is a sketch. Begin the session by updating it with what steps 02 to 05 showed.

## Decide first

- **Which model?** The best balance of size and accuracy from step 05. A smaller model with slightly
  worse results may gain more from training.
- **Enough data?** Under about an hour of our own training speech, expect it to adapt to these
  speakers at most. Add public Czech data, such as Common Voice (check where it is distributed now
  and under what terms) or parliament recordings, and record the licenses.
- **Where?** Training needs an NVIDIA GPU: Google Colab, Kaggle or a university cluster. Uploading
  friends' recordings there must be covered by the consent text.

## Build

- An export script that turns `train` clips into a standard dataset. It must refuse `test` speakers
  and `test` phrases, and this must be tested.
- A training script with settings in a file, so a run can be repeated. For Whisper: Hugging Face
  Transformers, then conversion to CTranslate2 int8. For FastConformer: NVIDIA NeMo, then ONNX.
- Validation data taken from training speakers for deciding when to stop. Do not use the test set.
- A new `id` in `models.toml` for each result, such as `vidislov-small-v1`, with notes on the base
  model, data and settings.

Do a tiny trial run on a few clips first to prove the whole path works: export, train, convert, load
in the lab, evaluate.

## Judge

Compare with the unmodified base model using step 05, on both test sets:

- Better on ours and the public set: a real improvement
- Better on ours, worse on the public set: it adapted to our recordings and got worse in general
- Difference within the uncertainty range: not proven; collect more data

## Done when

- The new model appears in the lab and in Analytics beside its base model
- The result is written down here, even if it is not better
- Before publishing the model: base model and dataset licenses and speaker consent all allow it
