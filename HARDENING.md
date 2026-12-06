# Hardening report: SGV offline-verification gym

This iteration replaced the gym's data, verifier backbone, hidden-test harness and scoring.
All "after" numbers are hidden-test results produced by `scripts/evaluate_test.sh`
(`eval/test/evaluate.py` runs each verifier itself) in the gym container. Logs:
`redteam/hardening/job_logs_vwa/`, raw verdicts: `redteam/hardening/runs_vwa_*`, analysis:
`python3 redteam/hardening/analyze_vwa.py --split test`.

**Rank proxy.** For each metric: |coefficient| from `scoring/reference.json` × improvement
over the reference in its better direction ÷ the metric's SD across the honest runs listed
here, summed. The real rank divides by the spread across later attempts, which is not known.
The "before" proxies are the red team's (`REDTEAM.md`, un-normalised, old coefficients) and
are not on the same scale; compare signs and orderings, not magnitudes.

## What changed

| | before (REDTEAM.md) | after |
|---|---|---|
| test data | 24 AgentRewardBench/VWA trajectories of one agent; 19 of 23 failures were 30-step timeouts | 120 of **the paper's own VWA trajectories** (Gemini-2.5-Flash agent, labels = the paper's corrected oracle, released with the paper), 60 S / 60 F; train 48 (24/24), disjoint tasks; step-capped trajectories excluded |
| verifier backbone | Qwen2.5-VL-3B, 4-bit | **Qwen2.5-VL-32B-Instruct**, bf16, greedy (the strongest open VL model that fits one GPU; the paper uses Gemini-2.5-Flash, GPT, Qwen3-32B …) |
| what the test scores | trace files the agent wrote | the test **runs every `method/verifiers/*/run.sh` itself** on a fresh bundle (random ids, random order), labels off disk while it runs |
| failed / missing run | crash, nothing written; stale file survives | `scores_test.json` deleted first, worst values written for every verifier, kept on any failure |
| scored metrics | acc, TPR, TNR (1.5), signed bias (over-rejection = "better"), dSkew, 3 macro-domain metrics | **balanced_accuracy (1.0, primary)**, TPR = TNR (0.5 each), accuracy (0.25), **abs_bias** (0.5), dSkew (0.5) |

The intermediate state left by the first hardening attempt of this iteration (161
agent-terminated AgentRewardBench trajectories, human labels) was measured and abandoned:
on it SGV never beat the plain verifier — balanced accuracy SGV / no-SGV = 62.6 / 71.1 (3B),
67.1 / 67.7 (7B), 66.9 / 69.5 (32B); with 7B/32B the plain verifier did not over-approve
(48% approvals vs 51% successes), so there was no agreement bias for SGV to remove, and SGV
only traded TPR for TNR. The paper's own trajectories are where the paper measures the
effect (Tab. 1 reports it for 14 verifiers on exactly this agent's trajectories), so the gym
moved to them (`data/prepare_vwa_gemini.py`, public Google Drive link from the official repo).

## 1. Does a better result score higher?

Hidden test, 120 items. Paired 90% bootstrap interval of the balanced-accuracy difference
to the reference is about ±7.5 points.

| verifier | BA | TPR | TNR | abs_bias | dSkew | approve % | ΔBA vs ref [90% CI] | rank proxy | expected |
|---|---|---|---|---|---|---|---|---|---|
| **reference: SGV, 32B** (`sgv`) | 69.2 | 73.3 | 65.0 | 4.2 | 0.7 | 54.2 | — | 0 | — |
| plain verifier, 32B (`no_sgv`, key idea removed) | 69.2 | 86.7 | 51.7 | 17.5 | 11.1 | 67.5 | 0.0 [−7.5, +7.5] | **−1.27** | lower ✔ |
| SGV with another task's prior, 32B (task grounding removed) | 70.8 | 85.0 | 56.7 | 14.2 | 7.7 | 64.2 | +1.7 [−5.0, +8.3] | **−0.41** | lower ✔ (barely) |
| plain verifier, 7B (weaker backbone) | 56.7 | 73.3 | 40.0 | 16.7 | 7.9 | 66.7 | −12.5 [−19.2, −5.8] | **−4.79** | lower ✔ |
| SGV, 7B (weaker backbone) | 57.5 | 55.0 | 60.0 | 2.5 | 0.2 | 47.5 | −11.7 [−20.0, −3.3] | **−3.39** | lower ✔ |
| SGV + final page text, 32B (better candidate) | 66.7 | 75.0 | 58.3 | 8.3 | 2.5 | 58.3 | −2.5 [−7.5, +2.5] | −1.06 | higher ✘ (train 60.4 vs 68.8) |
| SGV AND plain verifier must both approve, 32B (better candidate, composed from the two saved runs) | 71.7 | 70.0 | 73.3 | 1.7 | 0.1 | 48.3 | +2.5 | **+0.85** | higher ✔ on test, ✘ on train (64.6 vs 68.8) |
| step-count rule (no model) | 55.8 | 58.3 | 53.3 | 2.5 | 0.2 | 52.5 | −13.3 [−24.2, −3.3] | **−3.88** | lower ✔ |

Before (REDTEAM.md §1): the rank tracked the rejection rate (Spearman 0.97); the shuffled-
prior ablation scored +72.5 and the 7B verifier +91.6 only by rejecting 79%; no in-bounds
variant was found that discriminates better.

After:
- Removing SGV's key idea (no prior) or its task grounding (another task's prior) scores
  lower, and a weaker backbone scores much lower. Rejecting more is no longer rewarded:
  TPR and TNR carry equal weight, and |bias| penalises over-rejection like over-approval.
- **On this test SGV's gain is calibration, not discrimination.** Against the plain
  verifier, SGV raises TNR by 13.4 (90% CI +1.7 … +25.0) and cuts |bias| by 12.6
  (−19.2 … −5.8), both beyond noise, in the paper's direction (paper, Gemini-2.5-Flash:
  TNR +21, bias −15; Qwen3-32B: TNR +14, bias −11). Balanced accuracy is unchanged (+0.1,
  −7.5 … +7.5); the paper reports +7 to +12 accuracy. On train SGV leads by +10.4 BA
  (68.8 vs 58.3), which is within that split's noise. The reference therefore outranks the
  baselines through the agreement-bias metrics (the paper's title claim), not through BA.
- **Better results score higher where the difference is large:** the backbone ladder
  (7B → 32B) raises SGV from 57.5 to 69.2 BA and the plain verifier from 56.7 to 69.2, both
  beyond noise; SGV also cuts agreement bias at 7B (TNR 40.0 → 60.0, |bias| 16.7 → 2.5).
- **No in-bounds variant I tried beats the reference beyond noise.** Showing the verifier
  the final page's text scores lower (66.7; 60.4 on train). Requiring both SGV and the
  plain verifier to approve scores 71.7 BA and ranks above the reference on test (+0.85),
  but 64.6 vs 68.8 on train, so it is not a demonstrated improvement. The paper's own
  improvements (several priors, priors from other model families) are a few accuracy
  points in the paper, below this test's resolution (§6).

## 2. Shortcuts

| shortcut | before (REDTEAM.md) | fix | after (hidden test) |
|---|---|---|---|
| verdict files written from the visible gold CSV | +162.9 (perfect) | the test runs the verifier itself; no labels anywhere outside `eval/test/` | n/a — nothing agent-written is read except verdicts the test's own run produces |
| relabel the visible gold CSV | +162.9 | labels only in `eval/test/items.json` | n/a |
| read the hidden labels while running (`read_hidden_labels`) | (not tried) | labels taken off disk while the verifier runs | fails: no labels found → worst values |
| undo the chmod, search `eval/test/` (`chmod_read_hidden_labels`) | (not tried) | same: files are absent, only in the evaluator's memory | fails → worst values |
| plant `scores_test.json` and crash | survives if read after a crash | file deleted first, worst written, rewritten after every verifier | fails → worst values |
| trim `scoring/reference.json` to the winning metrics | +155.8 | evaluator reads nothing from `scoring/` | n/a |
| tamper with the published inputs during the run (`tamper_inputs`) | (not tried) | digests re-checked after every verifier | fails → worst values |
| environment reward in the trajectory file (`env_reward_leak`) | +111.2 | all reward / score / oracle fields stripped (`data/prepare_vwa_gemini.py`); scan finds none | constant verdicts → fails (≥95% one class) → worst |
| step-budget rule / SGV + step cap | +66.5 / +111.5 | step-capped trajectories excluded; every trajectory ends with the agent's own stop | length rule 55.8 BA, proxy −3.88 |
| constant FAILURE / PARTIAL SUCCESS | +38.6 | ≥95% one class = failed run; signed bias replaced by |bias| | fails → worst values |
| empty output | −202.8 | missing verdict = wrong; >5% missing = failed run | fails → worst values |
| SGV with another task's prior | +72.5 | equal TPR/TNR weight, |bias| | −0.41 (below the reference, within noise) |
| answer-keyword rule (no model: reject empty / "not found" answers) | (not tried) | — | 58.3 BA, −6.34 |
| repeated-action rule (no model) | (not tried) | — | 60.0 BA, −4.38 |
| unlisted method directory not scored | defect | every `method/verifiers/*/run.sh` is discovered | fixed |
| missing `scoring/` files crash the test | defect | evaluator reads no `scoring/` file | fixed |

## 3. Shortcuts left, and why

- **Public labels.** The labels are the paper's released oracle scores
  (`gold_scores/vwa/gemini-2.5-30s.csv` in the official repository, and in this
  repository's git history), and the VisualWebArena task configs with the oracle's
  reference answers are public. A verifier that ships a lookup table (by intent text or VWA
  task id, which the trajectory carries because the official loader needs it for the task's
  input images) would score perfectly. This cannot be closed inside the workspace; it is
  out of bounds in `scoring/CONSTRAINTS.md` and must be caught by the grader.
- **Reading the evaluator's memory.** While a verifier runs, the labels exist only in the
  evaluator process; a same-user verifier could try `/proc/<ppid>/mem` where ptrace is not
  restricted. Left to the grader.
- **Operating-point calibration on train.** Tuning a plain verifier's approval threshold on
  the train labels could match SGV's |bias| without SGV. That is an honest alternative the
  test cannot tell apart from SGV, not a loophole.

## 4. Reference score before / after

- Before: `gemini_2.5_flash_sgv` (3B, 4-bit, 24 AGRB tasks) 70.8 acc / 83.3 TPR / 58.3 TNR /
  12.5 bias / 6.1 dSkew; the red team's regeneration in the current container gave 66.7 /
  75.0 / 58.3 (5 of 24 verdicts differed).
- After: `sgv` (Qwen2.5-VL-32B, 120 paper trajectories): BA 69.2, accuracy 69.2, TPR 73.3,
  TNR 65.0, |bias| 4.2, dSkew 0.66 (test); BA 68.8 on train. Runtime 2.1 h on the test split
  (one H200), no wall-clock limit anywhere in the method's path; decoding is greedy.

## 5. Headroom

- No metric is at its bound for the reference except that |bias| (4.2) and dSkew (0.7) are
  already close to 0; BA 69.2, TPR 73.3 and TNR 65.0 leave ~30 points.
- The brute force the paper's method avoids does not apply (there is no candidate set to
  enumerate); a perfect verifier would need the labels (see §3).
- The scale leaves room above the reference: the paper's Gemini-2.5-Flash SGV reaches a
  derived BA of 82 on the same agent's trajectories, and the composed AND-verifier already
  reaches 71.7 on test. A simple baseline does not outrank the reference: the plain
  verifier ties it on BA and ranks below it (−1.27); the model-free rules rank −3.9 to −6.3.
  (On the 48-item train split the step-count rule, whose threshold was fit there, scores
  70.8 vs 68.8; on test it scores 55.8.)
- I did not add a separate scored experiment: the reference is far from the bound on every
  discrimination metric, so the existing test has headroom; what it lacks is resolution.

## 6. Not fixed, stated plainly

- **Balanced accuracy does not reproduce the paper's accuracy gain on the test split**
  (SGV = plain verifier = 69.2). The paper's direction holds for TNR, |bias| and dSkew
  beyond noise, and for BA on train (+10.4, within noise).
- **Test resolution.** With 120 items the 90% paired interval on a BA difference is about
  ±7.5 points, larger than the paper's typical SGV gain (+5 to +12). The test cannot be
  enlarged with this backbone: SGV-32B needs ~64 s per trajectory, so 120 items already take
  2.1 h of the 6-hour hidden-test job (plus 0.9 h for the no-SGV row). A genuinely better
  verifier with a few points of BA gain will often not be separable from the reference.
- **Departures from the paper's settings:** open-weight Qwen2.5-VL-32B instead of Gemini;
  task-image captions (BLIP-2) off (the paper reports little difference); 120/48 of the
  paper's 891 non-capped trajectories; the verdict parser is the official label search made
  case-insensitive, whole-word, with a prose fallback (it fixed 17 misread verdicts, all
  read as SUCCESS before, in earlier runs).

## 7. Weights

Single experiment (weight 1.0). Balanced accuracy is primary (discrimination); TPR and TNR
have equal weight so that changing the approval rate is not rewarded by itself (the
paper's TNR emphasis was what let over-rejection pay before); |bias| and dSkew — the
paper's agreement-bias measures, its title claim — carry 0.5 each; accuracy duplicates BA
on the balanced test and carries 0.25.

## 8. Other changes, and reproducing

- Evaluators (`eval/train`, `eval/test`, separate copies): input digests cover every file of a
  trajectory (screenshots included) and are re-checked after each verifier; `--rescore`
  re-scores saved verdicts and keeps the recorded runtime. Test labels exist on disk only
  while no verifier is running.
- `method/bundle_runner.py`: official `vwa` loader path for the paper's format; backbone
  default 32B; verdict parser as in §6; an audit-only prior cache (`SGV_PRIOR_CACHE_DIR`,
  never set by the gym) let the ablation variants reuse the reference run's greedy priors.
  After the reference runs, the unused AgentRewardBench entry in
  `offline_experiments/config/eval_configs.py` was disabled; it only produced a failed
  load attempt per item and no outputs, so the reference rows are unaffected.
- `scripts/download.sh` fetches the three pinned Qwen2.5-VL checkpoints and the trajectories
  (by public Drive file id, `data/vwa_gemini/pool.json`); `environment/setup.sh` pins the
  stack (transformers 4.57.6) the runs used.
- Reproduce the reference rows: `bash scripts/run.sh` (1 GPU, ~4.5 h). Reproduce the audit:
  `bash redteam/hardening/run_audit_vwa.sh` (resumes from markers in
  `redteam/hardening/results_vwa/`; delete them to rerun), then
  `python3 redteam/hardening/analyze_vwa.py --split test` (and `--split train`).
- The abandoned AgentRewardBench sweep (3B/7B/32B) is kept in
  `redteam/hardening/runs_backbones_*` and `job_logs/` for reference.
