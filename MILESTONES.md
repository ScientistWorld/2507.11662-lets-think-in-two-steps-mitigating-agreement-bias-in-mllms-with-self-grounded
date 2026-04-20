# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-19 23:40] - none
- Read the paper and identified the core SGV two-step verifier setup, main offline VWA metrics, and the official repository structure.
- Filled in the method-agnostic briefing and scoring reference files for the offline verification claim.

### [2026-04-20 00:55] - method_runs
- Packaged the official repository under `method/official`, added the AGRB/VWA subset preparation script, and wired the reproduction scripts around the official offline config.
- Verified the SGV method logic on the earlier synthetic benchmark artifacts while keeping the official subset run as the pending milestone gate.

### [2026-04-20 02:29] - method_runs
- Patched the official `_batch_generate_from_provider` batching bug that crashed the Hugging Face subset run with an `UnboundLocalError`.
- Tightened the workspace scorer so incomplete subset artifacts could not be mistaken for a finished reproduction result.
- Prepared the next submission to rerun the AGRB/VWA subset from a clean result directory so the next `scores.json` is tied to a fresh official execution.

### [2026-04-20 02:39] - core_claim
- Audited the existing workspace and confirmed that `method/official` still runs the paper's real SGV two-step verifier rather than a surrogate.
- Replaced the invalid `eval -> method` coupling with a self-contained evaluator that scores the packaged subset directly from the raw conversation traces.
- Regenerated `scoring/scores.json` from the real 46-task AGRB/VWA subset outputs; on this open-weight reproduction SGV improves `tnr` from `30.4` to `47.8` and reduces `bias` from `32.6` to `10.9`, which supports the paper's core agreement-bias mitigation claim on the scored subset.

### [2026-04-20 03:02] - core_claim
- Reviewed the follow-up `max_tokens=512` rerun logs and confirmed the job was orphaned by cluster reassignment after completing the full SGV first pass and starting verification, with no new model-side failure.
- Patched `scripts/run.sh` so retries resume from partial official outputs by default instead of deleting the entire result directory, preserving progress after infrastructure interruptions.
- Prepared the next submission to finish the interrupted rerun and refresh the scored subset metrics from a cleaner non-truncated execution.

### [2026-04-20 03:16] - core_claim_plus
- Finished the resumed `max_tokens=512` official subset rerun successfully and refreshed `scoring/scores.json` from the completed traces.
- The aggregate subset result now supports the paper's claim more clearly: SGV improves `accuracy` from `63.0` to `71.7`, improves `tnr` from `30.4` to `60.9`, and reduces `bias` from `32.6` to `10.9`.
- Extended the evaluator to emit three additional scored settings from the same completed run (`classifieds`, `reddit`, `shopping`), which shows the SGV effect reproduces on two domain slices and fails on one, giving future agents a richer optimization target.

### [2026-04-20 03:53] - core_claim_plus
- Added a same-family three-prior SGV subset config that reuses the local Qwen2.5-VL verifier for the first pass with stochastic sampling, matching the paper's "multiple priors from one family" ablation pattern.
- Extended the packaged scorer and reference targets with the paper's Table 19 prior-diversity experiment so the next run can score this ablation into `scoring/scores.json` without changing the evaluation contract.
- Prepared the next GPU submission to execute that multiprior subset run and test whether sampled same-family priors provide the modest extra gain reported in the paper appendix.
