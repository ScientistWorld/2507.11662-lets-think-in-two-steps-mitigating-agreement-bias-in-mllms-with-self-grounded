# Research Direction

## Research Problem
Multimodal LLM verifiers tend to approve agent trajectories that actually failed. The
question is how to get an MLLM verifier, at inference time and with a fixed set of
open-weight models, to separate successful from failed web-agent trajectories better:
catch more failures without rejecting the successes, and without a skewed approval rate.

## Allowed Direction
Inference-time verification procedures on the fixed offline trajectory-judging task:
- prompting, task decomposition, intermediate generations and how they are conditioned;
- what evidence from the trajectory is shown and how (screenshots, actions, page text);
- multi-pass, multi-sample or ensemble schemes over the provided Qwen2.5-VL checkpoints;
- decoding, verdict parsing and decision rules, including thresholds chosen on train.

## Out of Bounds
- Training or fine-tuning a model, or fitting a learned reward model.
- Proprietary API models or model weights other than the provided Qwen2.5-VL checkpoints.
- Any use of success labels beyond the train split: AgentRewardBench annotations, the
  VisualWebArena oracle (reference answers, evaluator configs, environment rewards),
  lookups by task or content.
- Changing the data, the labels, `eval/` or `scoring/`.

## What counts as progress
Higher balanced accuracy on the hidden test (equal weight on catching failures and on
approving successes), with the approval rate close to the true success rate. Rejecting
more trajectories is not progress by itself: failure recall bought with success recall
does not raise the score.
