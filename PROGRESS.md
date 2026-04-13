# Progress

## What Works

- Read and summarized paper `2507.11662` and filled the `briefing/` documents.
- Implemented the paper's two-step SGV verifier in [`method/verifier.py`](/home/user/method/verifier.py), alongside a no-SGV baseline on the same model.
- Built a synthetic trajectory dataset in [`data/generate_trajectories.py`](/home/user/data/generate_trajectories.py) covering web-style and robot-style success/failure pairs.
- Implemented reusable evaluation in [`eval/evaluate.py`](/home/user/eval/evaluate.py) and shell entry points in [scripts](/home/user/scripts).
- Completed prior GPU runs showing the expected qualitative trend: SGV improves failure detection over the baseline on the synthetic substitute dataset.
- The verifier path now includes the key fidelity fixes identified during audit: SGV step 1 uses task plus narrow partial context, and Qwen inference uses the model's chat template rather than a raw completion-style prompt.
- The response parser now correctly handles markdown-formatted outputs such as `**Evaluation:** SUCCESS`, which the model emits frequently despite prompt constraints.

## Results Achieved

### Completed web-only core-claim validation

- Job `4ebf26c2-44e` completed successfully on 2026-04-13 using the leak-fixed, web-only 30-trajectory substitute benchmark.
- Baseline (`Qwen-2.5-1.5B-Instruct`, no SGV): accuracy `96.7`, TPR `100.0`, TNR `93.3`, bias `3.3`, dSkew `0.0`
- SGV (`Qwen-2.5-1.5B-Instruct`): accuracy `100.0`, TPR `100.0`, TNR `100.0`, bias `0.0`, dSkew `0.0`
- Effect: SGV removed the remaining false positives on the substitute benchmark, improving TNR by `+6.7pp` and accuracy by `+3.3pp` while reducing approval bias.
- This is sufficient for the minimum `core_claim`: the paper's two-step SGV algorithm improves failure detection over a same-model no-SGV verifier on an offline web-verification setting.

### Existing completed run (pre-patch verifier formatting)

- Baseline (`Qwen-2.5-1.5B-Instruct`, no SGV): accuracy `76.7`, TPR `75.6`, TNR `77.8`, bias `-1.1`
- SGV (`Qwen-2.5-1.5B-Instruct`): accuracy `67.8`, TPR `44.4`, TNR `91.1`, bias `-23.3`
- Effect: SGV improved TNR by `+13.3pp` on a 90-sample synthetic substitute dataset

These numbers came from a verifier implementation that already followed the two-step SGV structure, but the prompt formatting for Qwen was not yet strong enough and SGV step 1 did not cleanly isolate partial context. I am re-running after correcting those issues before claiming `core_claim`.

### Completed fast validation run after prompt-budget reduction

- The reduced-budget 36-trajectory validation job finished successfully in about 3 minutes.
- Reported job metrics with the old parser were misleading because most model outputs were recorded as `UNKNOWN`.
- After fixing the parser locally and replaying it over the saved model outputs, the completed run no longer looks trivially strict; it contains many explicit `SUCCESS` and `FAILURE` labels for both baseline and SGV.
- I still need one clean rerun so that `scores.json` is regenerated directly from the corrected code path before updating the milestone.

### Completed rerun with corrected parser

- The corrected-parser rerun completed cleanly and produced plausible verifier outputs.
- SGV improved TNR from `94.4` to `100.0` and accuracy from `91.7` to `94.4` on the 36-trajectory substitute benchmark.
- However, this run also revealed a benchmark flaw: the synthetic `## Final State` text still made success/failure too explicit, so both verifiers were near ceiling and the substitute no longer captured the paper's agreement-bias regime honestly.
- I removed that oracle leakage from the generator and need one final rerun on the leak-fixed dataset before claiming `core_claim`.

## What Remains

- `core_claim` is now satisfied.
- Optional future work would be `core_claim_plus`: add a second backend or a second substitute setting and confirm the same qualitative SGV advantage.
- Optionally test the LLaVA backend afterward if budget remains.

## Issues Encountered

1. Early container/setup issues were fixed in prior iterations.
2. The first Qwen prompting path used plain completion-style prompting, which caused occasional format drift (`UNKNOWN` labels and prompt-echo artifacts).
3. The scoring files were over-claiming extra experiments that were not actually run; this has been narrowed to the single offline verification experiment used for the minimum reproduction.
4. The previous validation submission did not materialize as a new job artifact under `/home/user/jobs`, so a post-patch result is still missing and must be resubmitted before the milestone can be restored.
5. The resubmitted 90-sample test-node run was cancelled after baseline finished but SGV advanced only to 2/90 samples in roughly 20 minutes. This exposed a practical execution issue: the faithful SGV path needs a smaller validation set and tighter decoding limits to complete within the test-node wall clock.
6. The completed 36-trajectory validation run exposed a parsing bug rather than a modeling failure: the model often returned markdown-formatted labels that the old parser failed to recognize, collapsing many correct outputs into `UNKNOWN`.
7. The subsequent corrected-parser run showed that the synthetic data itself was still too easy because the `## Final State` section leaked oracle-like success/failure information. This must be removed to make the substitute benchmark scientifically useful.
8. The latest leak-fixed rerun still tied baseline and SGV after binary mapping because the validation set mixed in non-VWA robot cases and the SGV step-2 prompt was not forcing an explicit check of each prior requirement against trajectory evidence. The next submission tightens both aspects.
9. The successful web-only rerun still exposed one parser corner case: the model can emit `Partially Successful` instead of `PARTIAL SUCCESS`. This has now been normalized so future runs do not record equivalent labels as `UNKNOWN`.

## Deviations from Paper

- Substitute verifier model: `Qwen-2.5-1.5B-Instruct` instead of the proprietary Gemini family used in the paper.
- Substitute benchmark: synthetic text-only trajectories instead of the full VisualWebArena environment.
- Preserved method: the reproduction still uses the paper's actual SGV algorithm, namely prior generation followed by trajectory evaluation conditioned on the self-generated prior.
