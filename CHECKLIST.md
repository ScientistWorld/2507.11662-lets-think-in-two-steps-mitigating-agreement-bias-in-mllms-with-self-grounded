# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [ ] Workspace validated via `python validate.py`
- [ ] `scoring/scores.json` — reproduced numbers from the official subset run
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/` (optional script-level baseline provided)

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
- [ ] AGRB/VWA subset assets downloaded into `data/downloads/agrb/`
- [ ] Qwen2.5-VL-3B cached in shared models

## Results
- [x] `method_runs` — SGV algorithm executes end-to-end without errors
- [ ] `core_claim` — pending first official-subset run
- [ ] `core_claim_plus` — not yet explored on the official subset

## Milestones Status
- [ ] `secondary_claims` — not yet explored
- [ ] `majority` — not yet explored
- [ ] `near_complete` — not yet explored
- [ ] `full` — not yet explored
