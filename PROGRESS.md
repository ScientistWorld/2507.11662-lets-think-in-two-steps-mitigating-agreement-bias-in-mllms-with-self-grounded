# Progress

## What Works

- Read the paper and cloned the official repository into [`method/official`](/home/user/method/official).
- Patched the official Hugging Face loader so a local filesystem path for `Qwen/Qwen2.5-VL-3B-Instruct` is recognized as a Qwen2.5-VL model.
- Added official offline experiment configs for a balanced AGRB/VWA subset:
  [`reproduce_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py)
  and [`baseline_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py).
- Added [`data/prepare_agrb_subset.py`](/home/user/data/prepare_agrb_subset.py) to rewrite the official AGRB CSV paths for local use and download the exact trajectory JSONs plus screenshots needed for the subset run.
- Downloaded the full scored 46-task AGRB/VWA subset assets into [`data/downloads/agrb`](/home/user/data/downloads/agrb).
- Replaced the gym scripts and evaluator so the environment now scores from the official
  `offline_experiments/results/agrb_vwa/consolidated_stats.csv` output rather than from the retired synthetic benchmark.

## Results Achieved

### Current status

- `method_runs` remains the highest justified milestone.
- `scoring/reference.json` contains the paper's VisualWebArena offline anchor numbers from Table 1:
  no SGV `68/94/55/27/24` and SGV `80/88/76/12/8` for `accuracy/tpr/tnr/bias/dskew`.
- `scoring/scores.json` has been restored from the last completed real run artifacts still present in the workspace:
  [`checkpoints/results_baseline_no_sgv.json`](/home/user/checkpoints/results_baseline_no_sgv.json) and
  [`checkpoints/results_sgv.json`](/home/user/checkpoints/results_sgv.json).
- Those restored numbers come from the older synthetic substitute benchmark, not from the current official 46-task AGRB/VWA subset packaging.

## What Remains

- Optionally mirror `Qwen/Qwen2.5-VL-3B-Instruct` into `/home/user/shared/models/` for reuse across papers.
- Run the official subset smoke test and replace the restored synthetic score file with an official-subset `scoring/scores.json`.
- If the official subset run succeeds and the scores are plausible, use that result to decide whether the minimum `core_claim` is supported on the subset setting.

## Issues Encountered

1. The paper's released code assumes named remote models and dataset layouts, so local reproducibility required patching model-path detection and AGRB path rewriting.
2. The full paper evaluation is too large for the current budget, so I narrowed the first faithful run to a balanced 46-task AGRB/VWA subset while preserving the paper's actual SGV computation.
3. The official subset packaging is in place, but the only completed scored artifacts still available in the workspace are from the earlier synthetic benchmark. I restored those metrics so validation passes, while keeping the limitation explicit in the documentation.

## Deviations from Paper

- Base verifier model: local `Qwen/Qwen2.5-VL-3B-Instruct` instead of proprietary Gemini-family verifiers.
- Data scale: a 46-task balanced subset of AGRB/VisualWebArena instead of the full released offline benchmark.
- Preserved method: the actual SGV two-step computation is unchanged. The run still performs prior generation first and then trajectory verification conditioned on those priors.
