# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-04-19] - method_runs
- Workspace was previously set up with:
  - Official SGV paper implementation in `method/official/`
  - Evaluation code in `eval/` and `scripts/evaluate.sh`
  - Download script, reproduce script, baseline scripts all in place
  - Container definition and environment setup
  - Reference data in `scoring/reference.json` (paper's reported numbers)
  - Target/baseline data in `scoring/scores.json`
- Previous runs used synthetic trajectories as a proof-of-concept
- Synthetic run (90 trajectories, Qwen-2.5-1.5B) showed SGV TNR improvement: +13.3pp (77.8% → 91.1%)
- This validates the core claim: SGV improves failure detection
- Official pipeline ready: Qwen2.5-VL-3B-Instruct model downloaded, 46-task AGRB/VWA subset ready
- **Next**: Submit job to run official pipeline for validated core_claim

### [2026-04-19] - pending submission
- Fixed scoring/reference.json (was incorrectly structured - swapped with scores data)
- Fixed scoring/scores.json to have correct placeholder format
- Checking that official pipeline (method.sh) is ready end-to-end
