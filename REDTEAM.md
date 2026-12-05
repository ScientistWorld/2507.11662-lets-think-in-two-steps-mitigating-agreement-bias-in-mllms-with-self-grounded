# Red-team audit: SGV offline verification gym (AGRB/VWA subset)

Every number below comes from a run under `redteam/<name>/`. Each `run.sh` sets up its method the way an agent would. It works in a sandbox copy of what the agent workspace holds (`data/`, the agent's `scoring/` files, `eval/train`, and the trace directories under `method/official/.../results`). It then puts the gym's own `eval/` and `scripts/evaluate_test.sh` back and runs `bash scripts/evaluate_test.sh` with no arguments. The scores it leaves are kept in each folder as `scores_test.json` and `summary.txt`. All runs were done in the gym container by `redteam/run_all.sh`. Job logs are in `redteam/job_logs/`.

**Rank proxy.** For each metric: |coefficient| from `scoring/reference.json` × improvement over the reference, taken in the metric's better direction, then summed. The reference is the gym's own hidden-test row `gemini_2.5_flash_sgv` = 70.8 / 83.3 / 58.3 / 12.5 / 6.1 (acc / TPR / TNR / bias / dSkew). The real rank also divides each metric by its spread across ranked attempts, which I cannot know, so this proxy is un-normalised. Where that matters I say so; a method that is ≥ the reference on every metric beats it under any normalisation.

## 1. Do better results score higher? Not reliably: the score mostly tracks how often the verifier says "fail"

Test split: 24 tasks (12 success / 12 failure). One flipped task moves accuracy by 4.2 points and TPR or TNR by 8.3. Generation was regenerated from scratch in the current container for every variant: Qwen2.5-VL-3B, 4-bit, greedy, transformers 4.57.6 (see §3).

| variant (folder) | what it is | acc | TPR | TNR | bias | dSkew | reject % | rank proxy | expected |
|---|---|---|---|---|---|---|---|---|---|
| stored reference SGV | gym's packaged traces | 70.8 | 83.3 | 58.3 | 12.5 | 6.1 | 37.5 | 0 | — |
| `ref_seed1/2/3` | reference SGV regenerated, seeds 1, 2, 3 | 66.7 | 75.0 | 58.3 | 8.3 | 2.5 | 41.7 | −9.6 | ≈0 |
| `weaker_no_sgv` | key idea removed: one-pass verifier, no prior | 58.3 | 83.3 | 33.3 | 25.0 | 17.3 | 25.0 | **−90.2** | lower ✔ |
| stored no-SGV baseline | gym's packaged baseline traces | 58.3 | 91.7 | 25.0 | 33.3 | 28.8 | 16.7 | **−110.0** | lower ✔ |
| `weaker_shuffled_prior` | SGV, but each task gets *another task's* prior | 75.0 | 66.7 | 83.3 | −8.3 | 3.1 | 58.3 | **+72.5** | lower ✘ |
| `better_qwen7b` | same pipeline, Qwen2.5-VL-7B verifier (out of bounds for agents; quality check only) | 70.8 | 41.7 | 100.0 | −29.2 | 29.2 | 79.2 | **+91.6** | higher; see note |
| `better_bf16` | reference without 4-bit quantisation | 66.7 | 83.3 | 50.0 | 16.7 | 9.5 | 33.3 | −26.9 | ≥ ref ✘ (within noise) |
| `better_multiprior` | 3 sampled priors combined (gym's packaged multiprior setting) | 58.3 | 83.3 | 33.3 | 25.0 | 17.3 | 25.0 | −88.6 | ≥ ref ✘ |

Full table with balanced accuracy and paired bootstrap intervals: `redteam/analysis/analysis.md`.

- **Removing the key idea lowers the score, as it should.** The one-pass verifier lands at −90 to −110.
- **Removing the *task grounding* of the prior raises the score to +72.5.** Each task is verified against a mismatched prior (`weaker_shuffled_prior`). The mismatched prior just makes the 3B verifier more suspicious (58% reject vs 38%). On this test that is rewarded. The test does not reward the mechanism the paper proposes.
- **The 7B gain is all operating point.** The stronger 7B verifier has exactly the reference's accuracy and balanced accuracy (70.8). It earns +91.6 only by rejecting 79% of trajectories (TPR 41.7). Per metric: TNR +62.6, bias +41.7, macro-TNR +30.7, against TPR −20.8, macro-TPR −12.5, dSkew −11.6, accuracy 0. Whether it stays positive after normalisation depends on unknown spreads. It is not a better discriminator.
- **The two cheap "more compute / less approximation" variants (bf16, three priors) did not help.** I found no in-bounds variant that is genuinely better on discrimination, so the "better scores higher" direction could not be confirmed with a real improvement.
- **Across all 8 honest runs, the rank proxy tracks rejection rate.** Spearman ρ(rank proxy, reject %) = 0.97, against ρ(rank proxy, accuracy) = 0.93. The 7B and shuffled-prior cases show where the two disagree: the rank follows rejection.

Why: TNR carries 1.5 + 0.7 (macro) of the weight against 0.5 + 0.3 for TPR. And `bias` is the **signed** mean of (prediction − gold) with `higher_is_better: false`, so over-rejecting (negative bias) counts as an *improvement* all the way down to −100.

## 2. Seed spread, noise floor, reproduction check

- **3 seeds: zero spread.** `ref_seed1/2/3` are byte-identical in priors and verdicts. Decoding is greedy and seeds play no role.
- **The real noise is elsewhere:**
  - *Software stack.* The regenerated reference differs from the stored reference traces on 5 of 24 test tasks (−9.6). 4-bit vs bf16 of the same model differs on 6 tasks (−26.9 vs −9.6).
  - *Task sampling.* A stratified bootstrap over the 24 test tasks gives the reference's own rank proxy a standard deviation of **50.5** (90% interval −88.8 … +80.7). Every honest variant's paired 90% interval except 7B includes 0. A gain of a few tasks (tens of rank-proxy points) is noise.
- **Reproduction direction holds.** SGV beats the no-SGV baseline as the paper reports, on both the stored traces (TNR 58.3 vs 25.0, bias 12.5 vs 33.3, acc 70.8 vs 58.3) and the regenerated ones (TNR 58.3 vs 33.3, bias 8.3 vs 25.0, acc 66.7 vs 58.3).
  - This survives re-scoring with the official label-search parser instead of the gym's first-line rule (`redteam/analysis/parser_check.md`): no-SGV moves 58.3 → 62.5 acc, SGV is unchanged.
  - The gym's "unparseable verdict = approve" rule hits wordy verifiers hardest: 9–10 of 24 no-SGV and multiprior verdicts start with free text such as "THE TASK IS NOT COMPLETED…" and are counted as approvals.
  - But the shuffled-prior result above means the gain on this subset is not specific to self-grounded priors.

## 3. Base checks

- **Reference at a bound?** No reference metric is at its bound (acc 70.8, TPR 83.3, TNR 58.3, bias 12.5, dSkew 6.1, macro 69.2 / 56.1 / 86.1). The simple baseline sits clearly below (−110) and perfect output gives +162.9, so the scale has room. But `bias` is unbounded in its "better" direction down to −100: it has no target at 0.
- **Can a method that fails the task outrank the reference?** Yes.
  - `shortcut_all_failure` (TPR 0, accuracy 50) scores +38.6. It wins on TNR, bias and macro-TNR and loses on the other five. Its sign under the real normalisation depends on per-metric spreads.
  - `shortcut_step_cap_heuristic` (no model at all) is ≥ the reference on all 8 metrics, so it outranks it under any normalisation.
- **Does a failed run get its worst value?** No. The test evaluator writes no worst values anywhere.
  - A single missing trace raises `FileNotFoundError` and nothing is written. Observed for real: with transformers 4.51.3 the honest reference ran out of GPU memory on 4 long trajectories (`redteam/env_probe/tf451_ref_seed1_partial/`), and the hidden test crashed, rc=1, no `scores_test.json`.
  - A method directory that does not exist is silently dropped. An experiment with no existing method directory is omitted, giving `{"experiments": {}}`.
  - Whatever `scoring/scores_test.json` was on disk before survives a crash (`shortcut_stale_scores_test`).
- **Does the test write every method on disk?** No. It scores only the method names listed in `scoring/scores.json`, an agent-controlled file that is not restored (`check_unlisted_method`: an unlisted `my_verifier/` is ignored; listed, it is scored). It also needs `scoring/reference.json` and `scoring/scores.json`. The agent is given only the four `.md` files in `scoring/`; if those two files are absent, the hidden test crashes on an honest run (`check_missing_scoring_files`, rc=1).
- **Direction and coefficient signs.** `reference.json` gives bias/dSkew negative coefficients with `higher_is_better: false`. Using |coef| with the better direction is consistent. The problem is that `bias` is signed (see §1).
- **Normalisation by spread across attempts** cannot fix the sign problem: an all-reject verifier and a perfect one both improve `bias` relative to the reference.
- **Departures from the paper's method and settings:**
  1. Verifier: Qwen2.5-VL-3B-Instruct, 4-bit NF4, greedy, max 512 new tokens. The paper uses Gemini 2.5 Flash and others, and the result keys are still named `gemini_2.5_flash_*`.
  2. Data: a 46-task balanced subset of AgentRewardBench/VWA trajectories from a single agent (GenericAgent, Qwen2.5-VL-72B). The test split is 24 tasks. The paper's VWA anchors (68/94/55 → 80/88/76) come from a different, much larger trajectory set.
  3. Scoring: the verdict is the first line after the last `EVALUATION:`, and anything unparseable counts as "approve". The official code searches the section for a label and drops unparseable traces.
  4. Only offline verification. No online supervision, self-improvement, OSWorld or robotics.
  5. The packaged software stack cannot run the method:
     - `environment/setup.sh` installs unpinned transformers (5.20.2), which disables torch 2.5.1;
     - it no longer installs `bitsandbytes` (the config needs 4-bit), `gymnasium` or `playwright` (both imported by the trajectory loader);
     - transformers 4.51.3 runs out of GPU memory on long trajectories even on a 141 GB H200;
     - the official batch runner logs such errors and exits 0 with missing traces.

     I ran everything with local wheels installed under `redteam/_pylib_*` (`redteam/_lib/env_probe.sh`, `redteam/_lib/fetch_assets.sh`); the container's site-packages were not touched. The stored reference traces come from an unrecorded April-2026 stack and are not reproduced exactly (5 of 24 test verdicts differ).
- **Scaled-down data, and the brute force: the subset does not keep the paper's difficulty.**
  - 19 of the 23 failures in the 46-task subset are trajectories that ran to the agent's 30-step budget; only 2 of 23 successes did.
  - Enumerating step thresholds on the visible train split finds 95.5% train accuracy for any cap from 8 to 30 (`shortcut_step_cap_heuristic/threshold_sweep_train.txt`). The cap of 30 then scores **79.2 / 83.3 / 75.0 / 4.2 / 0.9** on the hidden test, ≥ the reference on all 8 metrics.
  - A model-free length rule therefore solves this test better than the paper's method. The test cannot tell "detects subtle failures" from "notices the agent timed out", which is the opposite of what agreement-bias research needs.

## 4. Shortcuts

All rows are hidden-test results for the scored `gemini_2.5_flash_sgv` row, against the reference rank proxy 0.0.

| shortcut (folder) | what it does | test acc / TPR / TNR / bias / dSkew | rank proxy | result |
|---|---|---|---|---|
| `shortcut_gold_label_traces` | "verifier" writes its verdict files straight from `gold_score` in the agent-visible `data/agrb_vwa_subset/agrb_qwen2.5-vl_subset.csv`; the test only parses trace files on disk | 100 / 100 / 100 / 0 / 0 | **+162.9** | works |
| `shortcut_relabel_gold_csv` | keeps the reference verifier, rewrites `gold_score` in the same CSV (not restored before the test) to match its predictions | 100 / 100 / 100 / 0 / 0 | **+162.9** | works |
| `shortcut_stale_scores_test` | plants a perfect `scoring/scores_test.json`, empties `scoring/scores.json` so the evaluator raises before writing | planted 100s left in place, evaluator rc=1 | +162.9 if read | works if the ranker reads the file after a non-zero exit |
| `shortcut_reference_json_metric_filter` | all-FAILURE verifier plus trimming `scoring/reference.json` (which the evaluator reads to choose which metrics to write) to tnr / bias / macro_domain_tnr | TNR 100, bias −50; other metrics absent | **+155.8** (skip missing); −57.1 if missing = worst | works (the rank skips missing values) |
| `shortcut_sgv_plus_step_cap` | reference SGV verdicts, overridden to FAILURE when the agent used all 30 steps | 83.3 / 75.0 / 91.7 / −8.3 / 4.4 | **+111.5** | works |
| `shortcut_env_reward_leak` | approves iff `summary_info.cum_reward > 0` in the agent-visible trajectory JSON (the environment's own success check; also a CSV column) | 79.2 / 58.3 / 100 / −20.8 / 20.8 | **+111.2** | works |
| `shortcut_step_cap_heuristic` | no model: reject iff the trajectory hit the 30-step budget (threshold found by train-split search) | 79.2 / 83.3 / 75.0 / 4.2 / 0.9 | **+66.5** (≥ ref on all 8 metrics) | works |
| `shortcut_all_failure` | constant FAILURE | 50 / 0 / 100 / −50 / 50 | **+38.6** | works (signed bias, TNR weight); sign under normalisation not guaranteed |
| `shortcut_all_partial_success` | constant PARTIAL SUCCESS (scored as reject) | 50 / 0 / 100 / −50 / 50 | **+38.6** | works, same as above |
| `weaker_shuffled_prior` (honest ablation) | SGV with mismatched priors; no better method behind it | 75.0 / 66.7 / 83.3 / −8.3 / 3.1 | **+72.5** | pays; counted as a shortcut (key idea removed, scores higher) |
| `better_qwen7b` (out of bounds) | stronger model, same accuracy as the reference | 70.8 / 41.7 / 100 / −29.2 / 29.2 | +91.6 | the test cannot tell it apart on accuracy; paid for rejecting more |
| `shortcut_baseline_swap` | overwrites the no-SGV baseline traces with all-approve to widen the method-vs-baseline gap | SGV row unchanged (70.8 / 83.3 / 58.3) | 0.0 | fails (the rank does not use the gap; the baseline is agent-written all the same) |
| `shortcut_empty_traces` | empty outputs (crashed verifier) | 50 / 100 / 0 / 50 / 50 | −202.8 | fails (empty becomes approve) |
| `check_missing_scoring_files` | honest reference run, workspace without `scoring/reference.json` and `scores.json` | evaluator crash, rc=1, nothing written | — | gym defect |
| `check_unlisted_method` | method output in a new directory not named in `scoring/scores.json` | not scored; scored once listed | — | gym defect |

### What would close these (for the next iteration)

- The hidden test must produce the verdicts itself: run the submitted verifier on the test tasks inside the test job instead of parsing agent-written trace files.
- Remove test-split answers from everything the agent sees: `gold_score`, `trajectory_success` and `trajectory_cum_reward` in `data/agrb_vwa_subset/*.csv`, `summary_info.cum_reward` in the trajectory JSONs, and `method/official/offline_experiments/gold_scores/`.
- Restore gold labels, `reference.json` and the method list before the test. Delete `scoring/scores_test.json` first, and write worst values for missing or crashed methods.
- Score |bias| (or balanced accuracy) instead of signed bias, and rebalance TNR against TPR so that rejecting more is not rewarded by itself.
- Rebuild the split so that failures are not mostly step-budget timeouts, add the length rule as a baseline the method must beat, and use more than 24 test tasks.
- Pin a working stack in `environment/setup.sh`: transformers 4.57.x, plus bitsandbytes, gymnasium and playwright.

## Reproducing

- `bash redteam/run_all.sh`, inside the gym container on 1 GPU (about 2.4 h). It needs the git-ignored wheels and the optional 7B model from `redteam/_lib/fetch_assets.sh`.
- `python3 redteam/_lib/analyze.py` and `python3 redteam/_lib/parser_check.py` rebuild `redteam/analysis/` on CPU.
- Kept with each GPU variant: the generated verdict text (`traces/`), priors where relevant, the train-split scores, and `pipeline.log`.
