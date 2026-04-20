# Scientist Constraints

## Model
The scientist must keep the verifier backbone fixed to local `Qwen/Qwen2.5-VL-3B-Instruct`.

- 4-bit loading is allowed.
- No proprietary API models.
- No switching to a substantially larger local model for the scored setting.

Why: the paper compares verification strategies under a fixed base verifier. Model scaling would confound algorithmic improvement with backbone strength.

## Data
The scientist must use the prepared AGRB/VWA subset under [`data/agrb_vwa_subset`](/home/user/data/agrb_vwa_subset) and the downloaded trajectory assets under [`data/downloads/agrb`](/home/user/data/downloads/agrb).

- Do not replace the scored subset with a different dataset.
- Do not relabel tasks or change the success/failure annotations.
- Additional exploratory data is fine, but the scored comparison must still run on this subset.

Why: the gym is meant to compare verifier strategies on a fixed offline verification problem, not on a changing dataset.

## Evaluation Protocol
- Use the official offline pipeline and the packaged independent scorer in [`eval/evaluate.py`](/home/user/eval/evaluate.py), which reads the raw verifier traces directly.
- Score the same two configs:
  `1p_no_k` as the no-SGV baseline and `2p` as SGV.
- For the prior-diversity ablation, keep the second-pass verifier fixed and vary only the first-step prior sources.
- Keep deterministic decoding for the scored run.
- Report `tnr` as the primary metric and `accuracy`, `tpr`, `bias`, `dskew` as companion metrics.

## Compliance Checklist
- [ ] Using local `Qwen/Qwen2.5-VL-3B-Instruct`
- [ ] Using the prepared AGRB/VWA subset
- [ ] Running through the official offline SGV codepath
- [ ] Comparing `1p_no_k` against `2p`
- [ ] If running the ablation, varying only the first-step priors while keeping the second pass fixed
- [ ] Reporting `tnr` as the primary metric
