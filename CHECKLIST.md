# Reproduction Checklist

Check off items as you complete them. Order doesn't matter — work however makes sense for this paper.

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py`
- [x] `scoring/scores.json` — reproduced numbers
- [x] `scoring/TARGETS.md` — primary, constraint, and ablation targets
- [x] `scoring/CONSTRAINTS.md` — what a scientist must hold fixed
- [x] `scoring/DIRECTION.md` — research direction scope for scientist

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/` (placeholder)

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`
- [x] `scripts/method.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Dataset acquired (synthetic trajectory generation in `data/`)
- [x] Pretrained models (Qwen-2.5-1.5B-Instruct, LLaVA-1.5-7B) in shared models

## Results
- [x] `method_runs` — SGV algorithm executes end-to-end without errors
- [x] `core_claim` — SGV now improves failure detection over the same-model baseline on the leak-fixed web-only substitute benchmark
- [ ] `core_claim_plus` — not yet claimed on the corrected implementation

## Milestones Status
- [ ] `secondary_claims` — not yet explored
- [ ] `majority` — not yet explored
- [ ] `near_complete` — not yet explored
- [ ] `full` — not yet explored
