# Reproduction Milestones

**Current: method_runs**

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
- Fixed container.def (removed problematic rm /tmp/* /var/tmp/* that caused permission errors during build)

### [2026-04-13] - method_runs (resubmitting)
- Build logs confirmed RC=0 both times — scheduler false-positive on fakeroot INFO messages
- Fixed setup.sh: added `exec 2>&1` to redirect INFO lines from STDERR to STDOUT
- Resubmitting GPU job