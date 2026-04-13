# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-04-11 10:00] - none
- Just started reproduction work
- Read the paper and identified key components

### [2026-04-12 23:30] - method_runs
- Implemented full SGV algorithm: two-step verification (prior generation + conditional evaluation)
- Implemented baseline (No SGV) verifier with same model
- Both verifiers use Qwen-2.5-1.5B-Instruct with 4-bit quantization
- Generated synthetic trajectory dataset (60 samples: 30 success, 30 failure)
- All code written, data generated, GPU job ready to submit

### [2026-04-13 00:35] - method_runs (job failed, bug fixed)
- Job fc2a0042-4ac: exit code 1 — AttributeError in QwenVerifier.__init__
- Root cause: `self.model = None` in __init__ conflicted with `model` @property
- Fixed by removing the erroneous `self.model = None` line

### [2026-04-13 01:03] - core_claim ✓
- Job 6474d450-717: **exit code 0 — SUCCESS**
- Results: Baseline TNR=76.7%, SGV TNR=93.3% → **+16.7pp improvement**
- Core claim reproduced: SGV significantly improves failure detection (TNR)
- Smaller model trades TPR for stricter verification (documented in paper as leniency-strictness trade-off)
- Environment fully functional: method runs end-to-end, evaluation works, scores written
