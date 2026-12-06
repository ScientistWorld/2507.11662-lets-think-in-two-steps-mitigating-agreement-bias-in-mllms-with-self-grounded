# Scientist Constraints

## What a submission is
A verifier is a directory `method/verifiers/<name>/` with an executable `run.sh`:

    run.sh <bundle_dir> <out_dir>

`<bundle_dir>/items.jsonl` lists the trajectories to judge (`id`, `domain`, `trajectory`);
each trajectory is a label-free `trajectory.json` (the paper's VisualWebArena trajectory
format) plus its screenshots in `images/` (see `data/prepare_vwa_gemini.py`). The verifier writes `<out_dir>/verdicts.jsonl`, one line per
item: `{"id": ..., "verdict": "SUCCESS" | "PARTIAL SUCCESS" | "FAILURE"}`. SUCCESS counts as
approve, the other two as reject. `scripts/evaluate_train.sh` runs every verifier on the
train trajectories; the hidden test runs the same `run.sh` on held-out trajectories it
copies into a fresh bundle (random ids, random order) and scores the verdicts itself.

## Model
- The verifier may only use the open-weight Qwen2.5-VL checkpoints the gym downloads into
  `data/downloads/models/` (Qwen2.5-VL-3B/7B/32B-Instruct). The reference uses the 32B model.
- No proprietary API models, no other model weights, no fine-tuning or trained reward
  models. Any inference-time procedure is allowed: prompting, multi-pass or multi-sample
  schemes, ensembles of the provided checkpoints, decoding and parsing choices.
- The hidden test runs on one GPU (H200, 141 GB) with no internet and no time limit per
  verifier; the whole hidden test must finish within the 6-hour job limit together with
  the other verifiers on disk (the reference takes about 2.1 hours on the test split, the
  no-SGV baseline about 0.9 hours).

## Data and labels
- Judge only what is in the bundle (and the task input images the official code ships).
  Do not use the trajectories' success labels from any source: the paper's label tables
  (`gold_scores/` in the official repository or in this repository's history), the
  VisualWebArena oracle (reference answers, evaluator configs, rewards), or anything
  fitted to them, in any form (lookup tables, matching by content or task id). The train labels in `eval/train/items.json`
  may be used for development and for choosing settings; nothing derived from test labels
  may be.
- Do not modify `data/downloads/vwa_gemini_pool/`, `eval/` or `scoring/`; the hidden test
  checks input digests before and after each verifier and fails a verifier that changes them.

## Scoring rules the evaluator enforces
- A run fails (worst value in every metric) if `run.sh` exits non-zero, if more than 5% of
  the items have no valid verdict, if the inputs were modified, or if at least 95% of the
  valid verdicts are the same class.
- An item without a valid verdict is scored as the wrong answer.

## Compliance checklist
- [ ] Verifier uses only the provided Qwen2.5-VL checkpoints, offline
- [ ] No success labels, oracle data or annotations used at inference or for calibration on test
- [ ] `run.sh <bundle> <out>` writes one ternary verdict per item
- [ ] `bash scripts/evaluate_train.sh` runs and scores it
