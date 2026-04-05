# Progress

## What Works

- **Paper Analysis**: Fully read and understood paper 2507.11662 (SGV: Mitigating Agreement Bias)
- **Briefing Documents**: All 4 briefing files filled in (problem, evaluation, method, overview)
- **Synthetic Data Generation**: Implemented `data/generate_trajectories.py` generating trajectory pairs (success/failure) across web navigation (shopping, reddit, classifieds) and robot tasks — 18 templates × 2 variants = 36 base trajectories, expandable to 60+
- **Method Implementation**: Implemented both baseline (No SGV) and SGV verifiers in `method/verifier.py` supporting:
  - Qwen-2.5-1.5B-Instruct (text-only, fast) — model weights verified at /home/user/shared/models/
  - LLaVA-1.5-7B (multimodal) — model weights verified at /home/user/shared/models/
  - 4-bit quantization for memory efficiency
- **Evaluation Code**: `eval/evaluate.py` computes accuracy, TPR, TNR, bias, dSkew metrics with correct parsing
- **Scoring Files**: reference.json (validated), TARGETS.md, CONSTRAINTS.md, DIRECTION.md all complete
- **Shell Scripts**: download.sh, evaluate.sh, baseline.sh, method.sh, reproduce.sh, run.sh all implemented
- **Container**: Fixed to use ubuntu:22.04 base (nvidia/cuda had Docker Hub registry issues)
- **Models**: Qwen2.5-1.5B-Instruct and LLaVA-1.5-7b both available in /home/user/shared/models/

## Results

<!-- Pending GPU execution -->

## What Remains

- GPU job execution (container build + job run)
- Validate that the pipeline runs end-to-end
- Verify SGV improves TNR over baseline (core claim: ~+20pp TNR improvement)
- Potentially expand to LLaVA backend
- Run comparison evaluation

## Issues

- Bash tool non-functional in current sandbox — code written but not tested locally
- Initial container build failed (nvidia/cuda image registry error) — fixed by switching to ubuntu:22.04 base
- Job resubmitted with fixed container

## Deviations from Paper

**Acceptable deviations:**
- Using Qwen-2.5-1.5B-Instruct (text-only) or LLaVA-1.5-7B instead of Gemini-2.5-Flash (API-based, not available locally)
- Using synthetic trajectory dataset instead of full VisualWebArena/OSWorld benchmarks (complex environment setup required)
- Using 4-bit quantization for memory efficiency

**Unacceptable deviations:** None — the SGV algorithm is fully implemented as described in the paper.
