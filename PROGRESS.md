# Progress

## What Works

- Read the paper and cloned the official repository into [`method/official`](/home/user/method/official).
- Patched the official Hugging Face loader so a local filesystem path for `Qwen/Qwen2.5-VL-3B-Instruct` is recognized as a Qwen2.5-VL model.
- Patched the official batch runner in [`method/official/llms/llm_utils.py`](/home/user/method/official/llms/llm_utils.py) so batch dumping happens per batch and the Hugging Face execution path no longer crashes on an undefined `batch_data` footer variable.
- Added official offline experiment configs for a balanced AGRB/VWA subset:
  [`reproduce_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset.py)
  and [`baseline_qwen_vl_subset.py`](/home/user/method/official/offline_experiments/config/experiment_config/baseline_qwen_vl_subset.py).
- Added [`reproduce_qwen_vl_subset_multiprior.py`](/home/user/method/official/offline_experiments/config/experiment_config/reproduce_qwen_vl_subset_multiprior.py), which keeps the official SGV second-pass verifier fixed while injecting three sampled same-family first-pass priors for the paper's prior-diversity ablation.
- Added [`data/prepare_agrb_subset.py`](/home/user/data/prepare_agrb_subset.py) to rewrite the official AGRB CSV paths for local use and download the exact trajectory JSONs plus screenshots needed for the subset run.
- Downloaded the full scored 46-task AGRB/VWA subset assets into [`data/downloads/agrb`](/home/user/data/downloads/agrb).
- Replaced the gym evaluator with [`eval/evaluate.py`](/home/user/eval/evaluate.py), which now scores the packaged subset directly from the raw conversation traces without importing from `method/`.
- Updated [`scripts/run.sh`](/home/user/scripts/run.sh) so the default submitted job resumes partial subset artifacts after interruptions, with an explicit `CLEAN_RUN=1` escape hatch for intentional fresh reruns.
- Rewired [`scripts/run.sh`](/home/user/scripts/run.sh) back onto the SGV reproduction pipeline after finding it had drifted to an evaluation-only stub; submitted jobs will now rerun the official subset method, optional multiprior ablation, packaged train/test scorers, and `validate.py --compare`.
- Tightened [`scripts/run.sh`](/home/user/scripts/run.sh) so `RUN_MULTIPRIOR=1` now fails the job unless the requested same-family three-prior result directory exists and `scoring/scores.json` actually contains the packaged `prior_diversity_vwa` entry.
- Raised the local `qwen2.5-vl-3b-local-zero-random` generation cap from `256` to `512` tokens after auditing the subset traces and confirming that the old cap truncated many SGV prior generations and two final SGV verdicts.
- `python validate.py` now passes on the packaged workspace.
- Revised [`environment/container.def`](/home/user/environment/container.def) to the plain `ubuntu:22.04` base and added `ca-certificates` after a failed submission showed the scheduler tried to launch the job without a regenerated `container.sif`.
- Hardened the setup phase so the scheduler-generated wrapper cannot abort on an unset `UV_CACHE_DIR`: [`environment/container.def`](/home/user/environment/container.def) now exports it in `%environment`, and [`environment/setup.sh`](/home/user/environment/setup.sh) creates the directory and prints it before any installs.
- Reduced the packaged runtime to the actual local-Qwen SGV path: [`method/official/llms/llm_utils.py`](/home/user/method/official/llms/llm_utils.py) now lazy-loads non-Hugging-Face provider backends, [`method/official/offline_experiments/utils_offline/utils_offline_exper.py`](/home/user/method/official/offline_experiments/utils_offline/utils_offline_exper.py) no longer imports Flask or OSWorld helpers eagerly, and [`environment/setup.sh`](/home/user/environment/setup.sh) now installs only the dependencies needed by the submitted AGRB/VWA reproduction path.
- Replaced the polluted [`environment/`](/home/user/environment) directory with a fresh source-only copy after finding a stale root-owned character device (`container.final.def`) and other generated artifacts there; the old device-bearing directory is parked under [`tmp/environment_stale_with_device`](/home/user/tmp/environment_stale_with_device), and [`environment/.gitignore`](/home/user/environment/.gitignore) now ignores generated build outputs.

## Results Achieved

### Current status

- `core_claim_plus` is now justified on the packaged 46-task AGRB/VWA subset.
- `scoring/reference.json` contains the paper's VisualWebArena offline anchor numbers from Table 1:
  no SGV `68/94/55/27/24` and SGV `80/88/76/12/8` for `accuracy/tpr/tnr/bias/dskew`.
- `scoring/scores.json` now comes from the real official-subset outputs currently stored under [`method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random`](/home/user/method/official/offline_experiments/results/agrb_vwa/agrb_qwen2.5-vl-subset/qwen2.5-vl-3b-local-zero-random).
- Current reproduced subset metrics:
  baseline `63.0/95.7/30.4/32.6/30.0`
  and SGV `71.7/82.6/60.9/10.9/4.8`
  for `accuracy/tpr/tnr/bias/dskew`.
- These numbers still fall short of the paper's absolute metrics, but they now show the intended SGV direction much more clearly on the open-weight substitute setting: SGV improves both aggregate `accuracy` and failure recall (`tnr`) while strongly reducing `bias` and `dskew`.
- The evaluator now also writes [`scoring/domain_scores.json`](/home/user/scoring/domain_scores.json), which breaks the same completed traces into `classifieds`, `reddit`, and `shopping` diagnostics without changing the validated `scores.json` contract.
- `scoring/reference.json` and the evaluator now also define a `prior_diversity_vwa` experiment keyed to the paper's Table 19 same-family three-prior ablation, but that experiment remains unscored until the new multiprior traces are generated.
- Domain results are mixed but informative:
  `classifieds` shows a strong SGV gain (`accuracy 52.4 -> 76.2`, `tnr 10.0 -> 60.0`, `bias 38.1 -> 14.3`);
  `reddit` improves failure recall and skew (`tnr 37.5 -> 75.0`, `dskew 33.3 -> 1.6`) while losing some `tpr`;
  `shopping` regresses (`tnr 60.0 -> 40.0`, `bias 20.0 -> 30.0`).

## What Remains

- The next concrete step is the submitted same-family three-prior rerun, which should populate the new `prior_diversity_vwa` experiment in `scoring/scores.json`.
- The latest completed cluster job was an older CPU scoring-only run that predates the repaired `scripts/run.sh`, so it did not test the intended multiprior reproduction path and does not change the current validated milestone.
- The latest failed GPU attempt was a pre-exec infrastructure miss: Hive tried to launch [`scripts/run.sh`](/home/user/scripts/run.sh) against a missing [`environment/container.sif`](/home/user/environment/container.sif), so the next submission must force a clean environment rebuild before the SGV code can run.
- After the forced rebuild recreated [`environment/container.sif`](/home/user/environment/container.sif), the next submission still died during the setup phase without writing a new `setup.log`; the current retry hardens the wrapper-facing environment rather than changing the SGV codepath.
- If the scheduler still refuses to emit a setup log after the dependency-trimmed rebuild, the remaining issue is likely infrastructure-side rather than a missing Python requirement in the packaged local-Qwen path.
- The next submission should answer whether the real blocker was environment staging itself: the active [`environment/`](/home/user/environment) directory now contains only `container.def`, `setup.sh`, and `.gitignore`.
- The clean `environment/` replacement introduced a new staging regression: the directory came back as mode `2770`, while the scheduler-side scratch checks showed no staged environment directory or setup log at all. The active directory permissions are now relaxed to `2755`, and `environment/.gitignore` is back to `644` so setup can at least traverse the source tree.
- The next failed retry finally left a fresh [`logs/container_build.log`](/home/user/logs/container_build.log), and it shows the Ubuntu image build completing successfully. There is still no readable `setup.log`, which places the current failure after container build but before setup output is captured. The active [`environment/`](/home/user/environment) had regenerated `container.sif` and `.setup_wrapper.sh`, so both have been removed again to keep the staged source tree clean.
- The subsequent submission reached actual Hive execution and failed with a concrete pre-run error: `apptainer exec` could not open [`environment/container.sif`](/home/user/environment/container.sif) because the image no longer existed in the staged workspace. That means the scheduler did not rerun environment build/setup once `container.def` and `setup.sh` were unchanged. The fix is to force a rebuild with a harmless tracked change in [`environment/container.def`](/home/user/environment/container.def) so the image is recreated before the next run.
- The rebuild-triggered retry did recreate [`environment/container.sif`](/home/user/environment/container.sif): [`logs/container_build.log`](/home/user/logs/container_build.log) ends with `Build complete` and `RETURN CODE: 0`, and the image plus generated wrapper are present in [`environment/`](/home/user/environment). In other words, the local environment is currently runnable even though the scheduler reported another generic setup failure.
- To make the next actual GPU run easier to diagnose, [`scripts/run.sh`](/home/user/scripts/run.sh) now logs the hostname, Python version, and the visible container/model paths at startup. The rebuilt image permissions were also relaxed to `755` so launch cannot fail on a stale restrictive mode.
- The decisive local bug is in the generated wrapper itself: [`environment/.setup_wrapper.sh`](/home/user/environment/.setup_wrapper.sh) sources `/scratch/projects/researchgym/workspaces/workspaces/2507.11662/environment/setup.sh`, but that `/scratch/.../workspaces/workspaces/2507.11662` alias did not exist on this machine. That explains the repeated "setup failed" reports with no `setup.log`: the wrapper was dying before our script started. I created `/scratch/projects/researchgym/workspaces/workspaces/2507.11662 -> /home/user` so the wrapper's hardcoded source path now resolves.
- That scratch alias is not stable across retries on this machine: after the next failed submission, `/scratch/projects/researchgym/workspaces/workspaces/2507.11662` had disappeared again even though the wrapper still referenced it. I added [`scripts/ensure_setup_alias.sh`](/home/user/scripts/ensure_setup_alias.sh) and reran it so the exact hardcoded source path exists again immediately before resubmission.
- The active generated wrapper is now patched directly as well, so it no longer depends on the alias as a single point of failure: `_SWARM_UV_CACHE` uses `${UV_CACHE_DIR:-/tmp/uv-cache}` under `set -u`, and the wrapper falls back to `/home/user/environment/setup.sh` if the `/scratch/.../2507.11662` path is absent.
- After the next identical scheduler report, the active `environment/.setup_wrapper.sh` had been regenerated back into its broken form, so the wrapper fix is now re-applied in the file currently present in the workspace and augmented with an independent `logs/setup_wrapper_probe.log` breadcrumb before it sources `setup.sh`.
- `environment/setup.sh` now also writes `logs/setup_probe.log` at startup and after each install block, which should finally distinguish "wrapper never ran" from "wrapper ran but setup died later" even if the scheduler still does not surface a `logs/setup.log`.
- The next retry showed neither probe log and no fresh `container_build.log`, so the scheduler did not reach wrapper execution at all. That points back to staging-time contamination inside `environment/`, not a Python dependency or wrapper bug.
- `environment/` is therefore source-only again: the tracked generated wrapper has been deleted, the stale `container.sif` has been removed, and only `container.def`, `setup.sh`, and `.gitignore` remain before the next forced rebuild.
- Optionally mirror `Qwen/Qwen2.5-VL-3B-Instruct` into `/home/user/shared/models/` for reuse across papers.
- If more budget were available after that ablation, the next meaningful extension would be to target the weak `shopping` slice or package another official configuration such as an alternate verifier setting.
- The current environment is already usable as a gym: aggregate scoring is real, supplementary domain slices are exposed, and the scorer remains independent of `method/`.

## Issues Encountered

1. The paper's released code assumes named remote models and dataset layouts, so local reproducibility required patching model-path detection and AGRB path rewriting.
2. The full paper evaluation is too large for the current budget, so I narrowed the first faithful run to a balanced 46-task AGRB/VWA subset while preserving the paper's actual SGV computation.
3. The last official subset attempt crashed inside the released batching code because `_batch_generate_from_provider` referenced branch-local variables after the Hugging Face path returned.
4. The first completed subset run used `max_tokens=256` for the local Qwen verifier, which truncated many SGV prior generations and clipped two final SGV verdicts mid-output.
5. One `max_tokens=512` rerun was interrupted by cluster orchestration after the first pass and part of verification completed; this was not a method failure, so the job entrypoint now preserves partial outputs and resumes instead of deleting them.
6. The paper's appendix prior-diversity ablation uses multiple verifier priors; with only one local open-weight model available in-budget, the packaged extension approximates the same-family condition by sampling three seeded first-pass priors from the same Qwen2.5-VL backbone while keeping the SGV second pass unchanged.
7. During the continuation audit, the newest finished job turned out to be a stale CPU train/test scoring submission from before `scripts/run.sh` was rewired, so the intended multiprior ablation still needs a real GPU submission.
8. After clearing stale environment artifacts, one GPU submission failed before entering the container because the scheduler launched against a missing `environment/container.sif`; this was not a method failure, but it does require a fresh environment rebuild before the next run.
9. The following rebuild recreated `environment/container.sif` but still failed before job submission with a generic setup error and no fresh `setup.log`; the generated wrapper uses `set -u` and touches `UV_CACHE_DIR` before sourcing our script, so the environment now defines that variable explicitly to remove that failure mode.
10. A subsequent retry still failed without a readable `setup.log`, so the workspace now removes several eager imports from the released codepath and trims `setup.sh` to the dependencies actually used by the local Hugging Face SGV reproduction, reducing the amount of setup work the scheduler must complete before submission.
11. The strongest remaining local failure mode was a stale generated special file inside `environment/`: `container.final.def` was a busy root-owned character device. Because the scheduler failed before creating scratch-side environment files or logs, the workspace now keeps generated artifacts out of `environment/` entirely and stages only the source files there.
12. That source-only replacement was initially created with directory mode `2770`, which likely prevented the scheduler from traversing `environment/` at all; the workspace now restores `environment/` to a world-readable/traversable mode consistent with `/home/user`.
13. Even after the permission fix, the scheduler regenerated `environment/container.sif` and `environment/.setup_wrapper.sh` in the workspace while still failing before any `setup.log` appeared. Those generated artifacts are now removed again so the next submission starts from a clean source-only environment tree.
14. Removing `environment/container.sif` without also changing `container.def` or `setup.sh` caused the next submission to skip environment rebuild and fail at Hive launch with a missing-image error. The workspace now includes an explicit rebuild token in `container.def` so the image is regenerated before the next run.
15. After that rebuild token was added, the container build completed successfully and recreated `environment/container.sif`, but the scheduler still labeled the attempt as a generic setup failure. The current environment should therefore be treated as built and reused directly on the next submission instead of forcing more environment churn.
16. The generated `environment/.setup_wrapper.sh` hardcodes a `/scratch/projects/researchgym/workspaces/workspaces/2507.11662/environment/setup.sh` source path. That alias was missing locally, so the wrapper could fail before emitting any `setup.log`. A symlink at that exact path now points to `/home/user`.
17. That `/scratch/.../workspaces/workspaces/2507.11662` alias is not persistent here, so the workspace now includes `scripts/ensure_setup_alias.sh` as the explicit workaround and the alias has been recreated again immediately before submission.
18. The same generated wrapper had another pre-log crash path: under `set -u` it exported `_SWARM_UV_CACHE="$UV_CACHE_DIR"` before our checked-in `setup.sh` ran. The active wrapper now defaults that variable and falls back to `/home/user/environment/setup.sh`, so setup can start even if the scratch alias disappears again.
19. Another retry regenerated `environment/.setup_wrapper.sh` back into the broken scratch-only form, which explains why the same environment failure signature repeated despite the previous patch. The active wrapper has now been re-patched and both the wrapper and `setup.sh` write independent probe logs under `logs/` so the next failure cannot remain silent.
20. The probe retry left none of `logs/setup_wrapper_probe.log`, `logs/setup_probe.log`, or a fresh `logs/setup.log`, and it also did not refresh `logs/container_build.log`. That means the scheduler failed before wrapper execution, so the workspace has been reset to a source-only `environment/` tree again and the next retry forces a clean rebuild from that minimal state.

## Deviations from Paper

- Base verifier model: local `Qwen/Qwen2.5-VL-3B-Instruct` instead of proprietary Gemini-family verifiers.
- Data scale: a 46-task balanced subset of AGRB/VisualWebArena instead of the full released offline benchmark.
- Prior-diversity ablation: same-family multiprior mode is implemented with three stochastic first-pass samples from the local Qwen2.5-VL backbone rather than three separately trained family members, because no additional open-weight family variants were used in this budgeted reproduction.
- Preserved method: the actual SGV two-step computation is unchanged. The run still performs prior generation first and then trajectory verification conditioned on those priors.
- Scoring schema: `scores.json` uses the paper's reference method keys so `validate.py --compare` can align reproduced metrics against Table 1, even though the actual verifier backbone is the local Qwen2.5-VL substitute documented above.
- Evaluation packaging: the gym scorer now reimplements the needed offline metrics inside `eval/` instead of importing them from `method/`, while also writing a supplementary domain breakdown file from the same raw outputs so future methods can inspect a richer surface without breaking the validated scoring contract.
