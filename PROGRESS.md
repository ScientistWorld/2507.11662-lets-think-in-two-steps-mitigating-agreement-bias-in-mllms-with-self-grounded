# Progress

## What Works

- Read and summarized paper `2507.11662` and filled the `briefing/` documents.
- Implemented the paper's two-step SGV verifier in [`method/verifier.py`](/home/user/method/verifier.py), alongside a no-SGV baseline on the same model.
- Rebuilt the synthetic trajectory dataset in [`data/generate_trajectories.py`](/home/user/data/generate_trajectories.py) as explicit success/failure pairs with task-consistent action traces and neutral final observations.
- Implemented reusable evaluation in [`eval/evaluate.py`](/home/user/eval/evaluate.py) and shell entry points in [scripts](/home/user/scripts).
- The verifier path now includes the key fidelity fixes identified during audit: SGV step 1 uses task plus narrow partial context, and Qwen inference uses the model's chat template rather than a raw completion-style prompt.
- The response parser now correctly handles markdown-formatted outputs such as `**Evaluation:** SUCCESS`, which the model emits frequently despite prompt constraints.
- The paper method itself runs end-to-end; the remaining question is whether the repaired benchmark still shows the claimed SGV advantage.

## Results Achieved

### Current status

- `method_runs` is supported: the paper's two-step SGV algorithm executes end-to-end on the substitute offline-verification task, and the no-SGV baseline plus SGV comparison pipeline completes in prior jobs.
- `core_claim` is not currently claimed. The previously reported near-ceiling result came from an earlier version of the synthetic benchmark that still contained task/trajectory inconsistencies and was therefore too weak as scientific evidence.
- The latest completed rerun after patching completion-evidence rules still failed to support the core claim: baseline reached `56.7` accuracy / `13.3` TPR / `100.0` TNR while SGV reached only `50.0` accuracy / `6.7` TPR / `93.3` TNR.
- This final negative result makes the conclusion stable on the current substitute setting: the paper's two-step SGV algorithm runs faithfully, but with the available Qwen substitute model and 30-trajectory paired web benchmark it does not outperform the no-SGV baseline.
- The run script now versions checkpoint reuse by both dataset signature and verifier-code signature, so completed scores are guaranteed to match the current dataset and verifier implementation.
- Final verification also removed stale checkpoint outputs that no longer matched the current dataset, so the workspace now exposes the missing evidence honestly instead of serving inconsistent artifacts.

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

### Benchmark repair after final audit

- A final audit found that several trajectories still mismatched their task descriptions, which invalidated the later `96.7` vs `100.0` result as reliable evidence even though the code path itself was functioning.
- The generator now emits only internally consistent paired cases, with the same template used to create a success and a closely matched failure variant.
- The repaired benchmark has 30 web trajectories with an exact `15/15` success/failure split and is the only benchmark that should be used for the next milestone decision.

### Completed repaired-benchmark rerun

- The repaired 30-trajectory web-only rerun completed in about 6 minutes and produced consistent artifacts in `checkpoints/` and `scoring/scores.json`.
- The result was scientifically useful even though it was negative: SGV underperformed the plain verifier (`53.3` vs `63.3` accuracy; `80.0` vs `86.7` TNR), so the workspace correctly stayed at `method_runs`.
- Inspecting the saved SGV outputs showed that the self-generated priors were still drifting into generic advice such as internet access, monitoring, or broad browsing habits rather than task-specific verification criteria.
- The same inspection showed that many trajectories still ended with answer-shaped `stop [...]` summaries like `Purchased highest-rated eligible product`, which can leak task completion into the transcript.
- I have now tightened the SGV prior-generation prompt to demand task-specific result/constraint/failure bullets and neutralized all synthetic stop messages so the next rerun tests evidence-grounded verification more faithfully.

### Completed resumable rerun after prompt hardening

- The resumable validation job completed cleanly and confirmed that the infrastructure fix worked: it resumed from cached `trajectory_id`s and finished the remaining examples without repeating the earlier worker-loss failure mode.
- On that run, SGV improved failure detection from `93.3` to `100.0` TNR, but overall accuracy still fell from `60.0` to `56.7` because success trajectories were still being under-called.
- Inspecting the outputs showed a concrete benchmark ambiguity rather than another parser bug: many shopping tasks said `Buy ...` but the successful traces ended only at checkout, so both verifiers often treated them as incomplete purchases.
- I have now added an explicit `click [place_order]` action to the shopping purchase templates, strengthened the verifier instructions so `stop [...]` is treated as a neutral end-of-trace marker, and invalidated the stale checkpoint/score artifacts from the older dataset version.
- The next submission is therefore a clean rerun on the clarified benchmark, not a continuation of the prior score file.

### Completed clarified-benchmark rerun after explicit purchase actions

- The clean rerun on the clarified 30-trajectory benchmark completed successfully and regenerated `checkpoints/results_*.json` plus `scoring/scores.json` from scratch.
- The outcome was still negative for the paper claim: SGV fell from baseline `60.0` to `46.7` accuracy, and from `93.3` to `80.0` TNR, so the workspace remains at `method_runs`.
- Saved outputs show the dominant remaining failure mode is prompt-level: SGV sometimes sees `click [place_order]` yet still writes that the assistant "stopped before completing the purchase" or otherwise invents extra hidden steps.
- I patched `method/verifier.py` to add explicit task-completion evidence rules for purchases, add-to-cart, subscribe, comments, contact-seller, and find/open tasks, and tightened the format instruction so the final line must be `EVALUATION: ...`.
- I also patched `scripts/run.sh` so checkpoints are invalidated when either the dataset or the verifier code changes, ensuring the next rerun is a true recomputation rather than a stale resume.

### Completed final rerun after completion-evidence patch

- The final patched rerun completed successfully and forced a full recomputation because the verifier signature changed.
- The patched prompt still did not recover the paper claim: baseline remained better than SGV on both accuracy (`56.7` vs `50.0`) and failure recall/TNR (`100.0` vs `93.3`).
- At this point the workspace has enough direct evidence to stop iterating: the current substitute setting does not support the paper's core claim, but it does provide a valid `method_runs` environment with honest scores and reusable evaluation.
- The final packaged result is therefore an honest negative reproduction on the substitute benchmark, not a `core_claim` reproduction.

## What Remains

- No further runs are required for this packaging pass; the workspace now records the final honest `method_runs` outcome.
- Future improvement work would need a stronger substitute verifier model or a richer offline benchmark rather than more prompt tweaks on the current setup.

## Issues Encountered

1. Early container/setup issues were fixed in prior iterations.
2. The first Qwen prompting path used plain completion-style prompting, which caused occasional format drift (`UNKNOWN` labels and prompt-echo artifacts).
3. The scoring files were over-claiming extra experiments that were not actually run; this has been narrowed to the single offline verification experiment used for the minimum reproduction.
4. The previous validation submission did not materialize as a new job artifact under `/home/user/jobs`, so a post-patch result is still missing and must be resubmitted before the milestone can be restored.
5. The resubmitted 90-sample test-node run was cancelled after baseline finished but SGV advanced only to 2/90 samples in roughly 20 minutes. This exposed a practical execution issue: the faithful SGV path needs a smaller validation set and tighter decoding limits to complete within the test-node wall clock.
6. The completed 36-trajectory validation run exposed a parsing bug rather than a modeling failure: the model often returned markdown-formatted labels that the old parser failed to recognize, collapsing many correct outputs into `UNKNOWN`.
7. The subsequent corrected-parser run showed that the synthetic data itself was still too easy because the `## Final State` section leaked oracle-like success/failure information. This must be removed to make the substitute benchmark scientifically useful.
8. The latest leak-fixed rerun still tied baseline and SGV after binary mapping because the validation set mixed in non-VWA robot cases and the SGV step-2 prompt was not forcing an explicit check of each prior requirement against trajectory evidence. That prompted a narrower web-only setting and a stricter step-2 prompt.
9. A later audit found that the synthetic benchmark still had deeper integrity problems: some task descriptions, success traces, and failure traces did not actually refer to the same objective. Those benchmark defects make the previously claimed web-only `core_claim` run unreliable, so the milestone has been rolled back pending a clean rerun on the repaired paired benchmark.
10. The parser corner case where the model emits `Partially Successful` instead of `PARTIAL SUCCESS` has now been normalized so future runs do not record equivalent labels as `UNKNOWN`.
11. The first clean rerun on the repaired paired benchmark showed a new fidelity issue: SGV step 1 was still too generic, producing priors like "ensure internet access" instead of task-bound verification checks. This makes the two-step algorithm run correctly but not yet align tightly enough with the paper's intended conditioning.
12. The same rerun revealed that synthetic `stop [...]` actions were still carrying answer-shaped text, so the trajectory transcript itself still contained weak oracle hints. Those stop messages have now been neutralized in the generator.
13. The latest validation job was cancelled for infrastructure reasons rather than scientific ones: a worker died mid-run, the test-node retry restarted from scratch, and the old script only checkpointed every 20 examples. I have now made the job resumable by `trajectory_id` and increased checkpoint frequency so the next run can finish under the same cluster conditions.
14. After clarifying the shopping traces by adding an explicit `place_order` action, the previous `scores.json` and checkpoint files became stale because they were computed on an older dataset version with the same trajectory IDs. The run script now embeds a dataset signature in checkpoints and refuses to resume from mismatched data.
15. The latest clean rerun showed that even with explicit purchase actions, SGV still sometimes invents hidden post-purchase steps and downgrades already-complete traces. The verifier prompt now contains explicit completion-evidence rules, and checkpoint reuse is keyed on verifier code as well as dataset content so the next rerun measures the new prompt honestly.
16. The final patched rerun still showed SGV underperforming the baseline on the substitute benchmark, so additional prompt-level iteration would no longer be a justified use of the remaining budget.

## Deviations from Paper

- Substitute verifier model: `Qwen-2.5-1.5B-Instruct` instead of the proprietary Gemini family used in the paper.
- Substitute benchmark: synthetic text-only trajectories instead of the full VisualWebArena environment.
- Preserved method: the reproduction still uses the paper's actual SGV algorithm, namely prior generation followed by trajectory evaluation conditioned on the self-generated prior.
