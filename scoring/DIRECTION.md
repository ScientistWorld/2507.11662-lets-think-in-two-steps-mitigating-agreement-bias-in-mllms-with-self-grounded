# Research Direction

## Research Problem
This paper studies agreement bias in MLLM verifiers for agent trajectories. The research question is whether inference-time verification structure can improve failure detection without simply changing the verifier backbone or the task distribution.

## Allowed Direction
The scientist should work on **inference-time verifier improvements** under the same offline trajectory-judging setup, model, and subset. The target is higher failure recall with lower approval skew.

## Approach Scope
The scientist may:
- Modify prompting, decomposition, or calibration strategies used at inference time
- Change prompt templates, decision structure, or evidence-checking procedures
- Experiment with different ways to structure reasoning over the task and trajectory
- Try alternative output parsing strategies
- Explore lightweight multi-pass or ensemble prompting schemes that still use the same verifier model and the same offline task files
- Explore first-step prior aggregation strategies, including same-model multi-prior variants, as long as the second-pass verifier and scored subset stay fixed

The scientist may NOT:
- Replace prompting-based verification with a trained reward model or another learned verifier
- Use proprietary API models as the scored verifier
- Change the subset labels, the task files, or the core SGV problem definition

## Out of Bounds
- Training a neural reward model instead of using inference-time verification
- Using oracle labels during prompting or calibration
- Fine-tuning the verifier model for the scored setting
- Replacing the subset benchmark with another task collection purely to get easier numbers

The scientist must demonstrate improvement on `tnr` while respecting the constraint metrics on the same model and subset.
