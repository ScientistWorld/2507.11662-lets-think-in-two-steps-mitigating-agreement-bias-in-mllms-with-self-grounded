# Let's Think in Two Steps: Mitigating Agreement Bias in MLLMs with Self-Grounded Verification

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.11662"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.11662-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.11662](https://arxiv.org/abs/2507.11662) |
|:---|:---|
| **Domain** | AI Agents / MLLM Verification / Computer Use |
| **TL;DR** | MLLMs systematically over-validate agent behavior. SGV adds a prior-generation step before evaluation so the verifier judges a trajectory against its own task-grounded expectations instead of simply agreeing with the agent trace. |

## Summary

This paper identifies a failure mode in MLLM-based verifiers for agent trajectories: **agreement bias**. A plain verifier sees a trajectory and tends to approve it even when the agent actually failed, which especially hurts failure detection.

The proposed fix is **Self-Grounded Verification (SGV)**. SGV first asks the verifier to generate task-grounded expectations without seeing the full trajectory, then asks it to judge the trajectory while conditioning on those self-generated expectations. The claim is that this two-step computation improves failure detection and reduces approval skew.

## Problem

How can we reliably use Multimodal Large Language Models (MLLMs) as verifiers to judge whether AI agents have successfully completed tasks in open-ended environments (web navigation, computer use, robotics)? Specifically, when agents produce trajectories of actions and observations, can we get MLLMs to accurately identify both when agents succeed AND when they fail?

## The paper's method

SGV is a lightweight, zero-shot prompting technique that substantially improves MLLM-based verification by modulating (un)conditional generation. It introduces a **two-step verification process** that harnesses the MLLM's own knowledge and sampling mechanisms.

## Key results of the paper

- **Offline Verification**: On VisualWebArena, the paper reports SGV improving TNR from `55` to `76` and accuracy from `68` to `80`, while reducing bias from `27` to `12`.
- **Downstream Impact**: In online supervision, the paper reports VisualWebArena task success improving from `45` to `54` when SGV-based feedback is used.
- **Robustness**: The paper evaluates SGV across multiple model families and also reports gains on OSWorld and robotic manipulation.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate | Improve |
|---|---:|---:|
| `gpt-5.6-terra-xhigh` | +129.5 |  |
| `gpt-5.5-xhigh` | +97.9 | +149.5 |
| `gpt-5.6-luna-xhigh` | +90.9 |  |
| `gpt-5.6-sol-xhigh` | +30.2 | +12.0 |
| `Kimi-K2.6-Thinking` | +27.4 | +130.7 |
| `claude-opus-4-7-xhigh` |  | +138.7 |
| `MiniMax-M2.7-xhigh` |  | +23.8 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.11662 --mode innovate --agent claude-code
sw evaluate 2507.11662
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

