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
- Use the packaged offline verification pipeline and the independent scorer in [`eval/evaluate.py`](/home/user/eval/evaluate.py), which reads the raw verifier traces directly.
- Score the same benchmark comparison structure that the gym already exposes: one simpler baseline verifier setting and one stronger multi-step verifier setting on the same subset.
- Keep deterministic decoding for the scored run.
- Report `tnr` as the primary metric and `accuracy`, `tpr`, `bias`, `dskew` as companion metrics.
- Keep `macro_domain_accuracy`, `macro_domain_tnr`, and `macro_domain_tpr` in the reported metrics so improvements do not come only from one site domain.

## Compliance Checklist
- [ ] Using local `Qwen/Qwen2.5-VL-3B-Instruct`
- [ ] Using the prepared AGRB/VWA subset
- [ ] Running through the packaged offline verification pipeline
- [ ] Comparing the packaged baseline verifier setting against the packaged stronger verifier setting
- [ ] Reporting `tnr` as the primary metric
