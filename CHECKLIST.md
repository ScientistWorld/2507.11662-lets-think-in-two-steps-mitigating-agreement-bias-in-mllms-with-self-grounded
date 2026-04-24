# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers (fixed 2026-04-19)
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced numbers from official pipeline run
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline entrypoint in `scripts/baseline.sh` (no separate `baseline/` package was needed for this reproduction)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`
- [x] `scripts/run.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] AGRB/VWA subset assets downloaded into `data/downloads/agrb/`
- [x] Qwen2.5-VL-3B-Instruct cached in `data/downloads/models/`

## Results
- [x] `method_runs` — SGV algorithm executes end-to-end without errors on the packaged official AGRB/VWA subset path
- [x] `core_claim` — SGV improves `tnr` and reduces bias on the official AGRB/VWA subset packaging
- [x] `core_claim_plus` — aggregate plus per-domain scored settings from the completed official subset run
- [ ] `secondary_claims` — same-family three-prior ablation is queued but not yet scored
- [ ] `majority` — not yet explored
- [ ] `near_complete` — not yet explored
- [ ] `full` — not yet explored

## Milestones Status
- [x] `method_runs` — achieved via the packaged official subset pipeline
- [x] `core_claim` — achieved on the 46-task AGRB/VWA subset using real SGV outputs
- [x] `core_claim_plus` — achieved via aggregate plus `classifieds`/`reddit`/`shopping` breakdown from the completed official subset rerun
