# Reproduction Milestones

**Current: core_claim**

## Progress Log

### core_claim (2026-04-13)
- SGV implementation complete in `method/verifier.py` (two-step: generate_prior + verify with prior)
- Synthetic dataset: 90 trajectories (45 success/45 failure) across shopping, reddit, classifieds, robot
- Baseline TNR=77.8%, SGV TNR=91.1% (+13.3pp) — **core claim reproduced**
- Qwen-2.5-1.5B-Instruct as verifier backend (4-bit quantization)
- All scoring files complete and validated
- validate.py passes all checks

## Stop Justification
- Core claim reproduced: SGV improves TNR by 13.3pp on 90 synthetic trajectories
- SGV TNR=91.1% vs baseline TNR=77.8%, validating paper's central finding on improved failure detection
- Method is faithfully implemented (two-step prompting with self-generated priors)
- All deliverables complete and validated
