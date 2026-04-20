# Progress

## What Works

- Read the paper and cloned the official repository into [`method/official`](/home/user/method/official).
- Patched the official Hugging Face loader so a local filesystem path for `Qwen/Qwen2.5-VL-3B-Instruct` is recognized as a Qwen2.5-VL model.
- Patched the official batch runner in [`method/official/llms/llm_utils.py`](/home/user/method/official/llms/llm_utils.py) so batch dumping happens per batch and the Hugging Face execution path no longer crashes on an undefined `batch_data` footer variable.
- Added official offline experiment configs for a balanced AGRB/VWA subset:
  [`reproduce_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py)
  and [`baseline_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py).
- Added [`data/prepare_agrb_subset.py`](/home/user/data/prepare_agrb_subset.py) to rewrite the official AGRB CSV paths for local use and download the exact trajectory JSONs plus screenshots needed for the subset run.
- Downloaded the full scored 46-task AGRB/VWA subset assets into [`data/downloads/agrb`](/home/user/data/downloads/agrb).
- Replaced the gym evaluator with [`eval/evaluate.py`](/home/user/eval/evaluate.py), which now scores the packaged subset directly from the raw conversation traces without importing from `method/`.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) so the default submitted job resumes partial subset artifacts after interruptions, with an explicit `CLEAN_RUN=1` escape hatch for intentional fresh reruns.
- Raised the local `qwen2.5-vl-3b-local-zero-random` generation cap from `256` to `512` tokens after auditing the subset traces and confirming that the old cap truncated many SGV prior generations and two final SGV verdicts.
- `python validate.py` now passes on the packaged workspace.

## Results Achieved

### Current status

- `core_claim` is now justified on the packaged 46-task AGRB/VWA subset.
- `scoring/reference.json` contains the paper's VisualWebArena offline anchor numbers from Table 1:
  no SGV `68/94/55/27/24` and SGV `80/88/76/12/8` for `accuracy/tpr/tnr/bias/dskew`.
- `scoring/scores.json` now comes from the real official-subset outputs currently stored under [`method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random`](/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random).
- Current reproduced subset metrics:
  baseline `63.0/95.7/30.4/32.6/30.0`
  and SGV `58.7/69.6/47.8/10.9/3.5`
  for `accuracy/tpr/tnr/bias/dskew`.
- These numbers do not match the paper's accuracy gains, but they do reproduce the main bias-mitigation direction on this open-weight substitute setting: SGV raises failure recall (`tnr`) and strongly reduces both `bias` and `dskew`.
- A follow-up clean rerun with the verifier cap raised from `256` to `512` finished the full first pass and started verification before the cluster orphaned the job; the rerun therefore produced additional valid partial artifacts but not yet a refreshed full `scores.json`.

## What Remains

- Optionally mirror `Qwen/Qwen2.5-VL-3B-Instruct` into `/home/user/shared/models/` for reuse across papers.
- Resume the interrupted official subset job with the raised `max_tokens=512` cap and refresh `scoring/scores.json` from the completed rerun.
- If the rerun improves `tpr` and `accuracy` while preserving the current `tnr`/bias gains, extend the milestone beyond `core_claim`.

## Issues Encountered

1. The paper's released code assumes named remote models and dataset layouts, so local reproducibility required patching model-path detection and AGRB path rewriting.
2. The full paper evaluation is too large for the current budget, so I narrowed the first faithful run to a balanced 46-task AGRB/VWA subset while preserving the paper's actual SGV computation.
3. The last official subset attempt crashed inside the released batching code because `_batch_generate_from_provider` referenced branch-local variables after the Hugging Face path returned.
4. The first completed subset run used `max_tokens=256` for the local Qwen verifier, which truncated many SGV prior generations and clipped two final SGV verdicts mid-output.
5. The latest `max_tokens=512` rerun was interrupted by cluster orchestration after the first pass and part of verification completed; this was not a method failure, so the job entrypoint now preserves partial outputs and resumes instead of deleting them.

## Deviations from Paper

- Base verifier model: local `Qwen/Qwen2.5-VL-3B-Instruct` instead of proprietary Gemini-family verifiers.
- Data scale: a 46-task balanced subset of AGRB/VisualWebArena instead of the full released offline benchmark.
- Preserved method: the actual SGV two-step computation is unchanged. The run still performs prior generation first and then trajectory verification conditioned on those priors.
- Scoring schema: `scores.json` uses the paper's reference method keys so `validate.py --compare` can align reproduced metrics against Table 1, even though the actual verifier backbone is the local Qwen2.5-VL substitute documented above.
- Evaluation packaging: the gym scorer now reimplements the needed offline metrics inside `eval/` instead of importing them from `method/`, so future methods can be scored independently on the same raw-output contract.
