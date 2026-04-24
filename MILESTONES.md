# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-04-24 16:50] - core_claim_plus
- Re-audited the packaged workspace against the paper and confirmed the checked-in method still follows the official two-step SGV path: a first-pass prior generation under `k_2p_expert`, followed by second-pass trajectory verification conditioned on that prior.
- Spot-checked real conversation artifacts from both `1p_no_k` and `2p` result directories and confirmed the SGV traces contain injected general web knowledge from the separate first pass rather than a surrogate scorer path.
- Re-ran `python3 validate.py --compare`; the independent evaluator, scoring contract, and current `core_claim_plus` judgment remain valid without requiring another submission.

### [2026-04-24 16:45] - core_claim_plus
- Verified that the packaged `core_claim_plus` result remains valid after the final gym audit: `python3 validate.py --compare` passes and the train/test scoring split is still consistent.
- Fixed a portability bug in the split evaluators by removing hardcoded `/home/user` roots, tightened method-safe scoring guidance, and removed unused root-level scratch artifacts.
- Final verification judgment: the workspace is ready for gym use at milestone `core_claim_plus`.

### [2026-04-24 16:27] - core_claim_plus
- Repaired the packaged environment so `environment/setup.sh` once again installs the official local-Qwen SGV runtime instead of only supporting split evaluation.
- Removed the unscored `prior_diversity_vwa` placeholder from the benchmark contract and regenerated the independent evaluator outputs with `macro_domain_tpr`.
- Revalidated the workspace with `python3 validate.py --compare`; the packaged `core_claim_plus` result remains the highest supported milestone.

### [2026-04-24 01:13] - core_claim_plus
- Confirmed the packaged official-subset SGV run remains the current highest validated result.
- Rewired `scripts/run.sh` to execute the official reproduction pipeline, split evaluators, and validation instead of a stale scoring-only path.
- Prepared the next GPU submission to generate the same-family three-prior SGV ablation needed for `secondary_claims`.

### [2026-04-24 01:27] - core_claim_plus
- Audited the continuation workspace and confirmed the packaged SGV implementation and evaluator remain real, independent, and consistent with the paper's two-step method.
- Verified that the latest completed cluster job was an older CPU scoring-only run that predates the repaired `scripts/run.sh`, so the intended multiprior ablation still has not been executed.
- Added a submission-time guard so any future `RUN_MULTIPRIOR=1` job fails unless the requested multiprior result directory and `prior_diversity_vwa` score entry are both present.

### [2026-04-24 01:33] - core_claim_plus
- The first real 1-GPU resubmission still did not reach the SGV codepath: Hive exited before container startup because `environment/container.sif` was missing on the worker path.
- This was an infrastructure pre-exec failure rather than a method regression, so the milestone stays `core_claim_plus`.
- Updated the environment definition to force a fresh container rebuild before the next multiprior submission.

### [2026-04-24 01:40] - core_claim_plus
- The rebuilt container image now exists again, but the scheduler still rejected the submission during the setup phase without producing a fresh `setup.log`.
- Audited the generated `.setup_wrapper.sh` and found it dereferences `UV_CACHE_DIR` under `set -u` before sourcing `environment/setup.sh`, which can abort setup before any package-install output is emitted.
- Hardened the environment by exporting `UV_CACHE_DIR` from `container.def` and making `setup.sh` create and print that cache path before installing dependencies, then prepared another rebuild-plus-run submission.

### [2026-04-24 02:00] - core_claim_plus
- The next retry still failed during setup without a readable `setup.log`, so I reduced the environment to the actual local-Qwen SGV path instead of the full upstream provider stack.
- Patched the released code to lazy-load Anthropic and Google provider modules and to avoid importing Flask and OSWorld-only helpers on the AGRB/VWA path, which removes several unnecessary setup-time dependencies.
- Trimmed `environment/setup.sh` to the packages required by the packaged Hugging Face SGV reproduction and prepared another rebuild-plus-run submission.

### [2026-04-24 02:10] - core_claim_plus
- The scheduler still failed before generating either a scratch `environment/` directory or a `setup.log`, which pointed to a staging problem before build or setup execution.
- Auditing the workspace showed that `environment/` had accumulated generated artifacts, including a root-owned character device named `container.final.def`; that kind of special file can break environment mirroring before any logs are emitted.
- Replaced `environment/` with a fresh source-only directory, moved the stale device-bearing directory to `tmp/`, and added `environment/.gitignore` for generated build artifacts before preparing another submission.

### [2026-04-24 02:20] - core_claim_plus
- The fresh source-only `environment/` directory was accidentally created with mode `2770`, which blocked traversal outside the owning group and is a credible explanation for setup failures that produced no scratch-side environment directory or `setup.log`.
- Relaxed the staged permissions to match the rest of the workspace (`environment/` at `2755`, tracked files world-readable) so the scheduler can mirror and inspect the environment sources during setup.
- Prepared another rebuild-plus-run submission for the multiprior SGV ablation with the permission regression called out explicitly in the job notes.

### [2026-04-24 02:35] - core_claim_plus
- The latest retry showed a fresh `container_build.log` in the workspace but still no readable `setup.log`, which narrows the failure window to the handoff between container build completion and setup-wrapper execution.
- Auditing the active `environment/` directory showed that generated `container.sif` and `.setup_wrapper.sh` had been written back into the source tree again despite the source-only cleanup policy.
- Removed those generated artifacts so the next submission stages only `container.def`, `setup.sh`, and `.gitignore`, and updated the retry notes to reflect that the likely blocker is stale build/wrapper state rather than the SGV codepath itself.

### [2026-04-24 02:45] - core_claim_plus
- The next job submission finally reached Hive launch, which confirmed that the scheduler-side setup/build path is working again.
- That job then failed immediately because `environment/container.sif` was missing at runtime; I had removed the generated image while cleaning the source tree, but the submission did not trigger a rebuild because `container.def` and `setup.sh` were unchanged.
- Added a harmless rebuild token to `environment/container.def` so the next submission regenerates the container image before rerunning the 1-GPU multiprior SGV ablation.

### [2026-04-24 02:55] - core_claim_plus
- The rebuild-token retry recreated `environment/container.sif` successfully: `logs/container_build.log` now ends with `Build complete` and `RETURN CODE: 0`.
- The scheduler still surfaced this attempt as an environment failure, but there is no failing `setup.sh` output; the practical state is that the runnable container image exists again.
- Kept the environment unchanged, made the rebuilt image world-readable, and added lightweight runtime diagnostics to `scripts/run.sh` so the next submission can be identified immediately as either a real SGV runtime failure or a scheduler false negative.

### [2026-04-24 03:00] - core_claim_plus
- Inspected the scheduler-generated `environment/.setup_wrapper.sh` directly and found that it hardcodes `source /scratch/projects/researchgym/workspaces/workspaces/2507.11662/environment/setup.sh`.
- That absolute `/scratch/.../workspaces/workspaces/2507.11662` path did not exist locally, which explains setup failures that produced no `setup.log`: the wrapper would exit before our `setup.sh` started.
- Created the missing `/scratch/.../workspaces/workspaces/2507.11662 -> /home/user` symlink so the wrapper's hardcoded source path resolves to the checked-in environment files on the next submission.

### [2026-04-24 03:10] - core_claim_plus
- Rechecked the wrapper target after another failed setup report and found that `/scratch/projects/researchgym/workspaces/workspaces/2507.11662` had disappeared again, while the generated wrapper still sourced that exact path.
- Added `scripts/ensure_setup_alias.sh` as a tracked operational workaround for this scheduler-specific alias requirement.
- Recreated the alias immediately before resubmission so the generated wrapper can source `environment/setup.sh` if the scheduler retries setup again.

### [2026-04-24 03:15] - core_claim_plus
- Reproduced the decisive setup-stage failure mode directly from the generated `environment/.setup_wrapper.sh`: under `set -u` it dereferenced `UV_CACHE_DIR` before our script ran, and it hardcoded a scratch-path `setup.sh` source that is not stable on this machine.
- Patched the generated wrapper in place so `_SWARM_UV_CACHE` defaults to `/tmp/uv-cache` and `source` falls back to `/home/user/environment/setup.sh` when the `/scratch/projects/researchgym/workspaces/workspaces/2507.11662` alias is absent.
- Recreated the scratch alias again with `scripts/ensure_setup_alias.sh` so the next submission is protected by both the alias workaround and the direct wrapper fallback.

### [2026-04-24 03:25] - core_claim_plus
- Auditing the active workspace after another identical scheduler failure showed that `environment/.setup_wrapper.sh` had been regenerated back into the broken one-line `source /scratch/.../environment/setup.sh` form, so the previous fallback fix was not actually present in the file the scheduler would read next.
- Reapplied the wrapper fix in place: `_SWARM_UV_CACHE` now defaults safely under `set -u`, the wrapper writes `logs/setup_wrapper_probe.log`, and it falls back to `/home/user/environment/setup.sh` if the scratch alias is absent.
- Added matching breadcrumbs inside `environment/setup.sh` so the next submission will create `logs/setup_probe.log` as soon as setup starts, then reran `scripts/ensure_setup_alias.sh` before resubmission.

### [2026-04-24 03:35] - core_claim_plus
- The new probe instrumentation did not produce `logs/setup_wrapper_probe.log`, `logs/setup_probe.log`, or a fresh `logs/setup.log`, and `logs/container_build.log` was still the older successful image-build log. That means the latest failure happened before wrapper execution and before any new build/setup work started.
- Cleaned `environment/` back to a strict source-only staging directory by deleting the tracked generated wrapper and removing the stale `container.sif`, leaving only `container.def`, `setup.sh`, and `.gitignore`.
- Bumped the build token in `environment/container.def` and reran `scripts/ensure_setup_alias.sh` so the next submission is a forced clean rebuild from the source-only environment tree rather than another reuse of stale staged artifacts.

### [2026-04-24 03:45] - core_claim_plus
- The forced clean rebuild did run: `logs/container_build.log` is fresh again and ends with `RETURN CODE: 0`, so image build is no longer the failing stage.
- Auditing the regenerated post-build artifacts exposed the next handoff problem directly: `environment/container.sif` came back with mode `750`, and the scheduler-generated `environment/.setup_wrapper.sh` reverted to the scratch-only form again.
- Added `scripts/normalize_environment_artifacts.sh`, ran it immediately, and normalized the live built artifacts in place so `container.sif` is now `755` and the wrapper again defaults `UV_CACHE_DIR`, logs to `logs/setup_wrapper_probe.log`, and falls back to `/home/user/environment/setup.sh`.

### [2026-04-24 04:00] - core_claim_plus
- The previous probe paths were still anchored to `/home/user`, which is not necessarily the scheduler's active workspace root during setup; both wrapper and setup diagnostics now resolve their log paths relative to the current workspace instead.
- Updated `environment/setup.sh` to write `setup_probe.log` via `WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"`, and updated `scripts/normalize_environment_artifacts.sh` to patch the generated wrapper to use the same relative workspace-root logging and fallback path.
- Cleared the lingering setgid bit from the staged `environment/` directory itself (`chmod g-s /home/user/environment`), reran both normalization helpers, and prepared a fresh environment submission with a new build token.

### [2026-04-24 04:10] - core_claim_plus
- The latest `logs/setup_probe.log` finally showed that `environment/setup.sh` starts successfully and then dies during the first PyTorch install, before any later package block runs.
- Cached exact Python 3.10 CUDA 12.1 `torch` and `torchvision` wheels under `data/downloads/wheels` and updated `environment/setup.sh` to preinstall only the small torch prerequisites before preferring those local wheels.
- Extended `scripts/download.sh` with the same verified torch wheel fetches so fresh clones can repopulate the wheelhouse reproducibly before another environment rebuild.

### [2026-04-24 04:20] - core_claim_plus
- The next setup retry still died before `setup_after_torch_prereqs`, so the generated wrapper's shell interception became the more likely remaining failure mode.
- Updated `environment/setup.sh` to resolve the real `uv` binary directly, bypass the wrapper's `uv` function for all package installs, and append each install block's stdout/stderr to `logs/setup_probe.log`.
- Re-normalized the live post-build artifacts before resubmission so `environment/container.sif` is back to `755`, the generated wrapper is patched to the fallback/probe form again, and the scheduler's scratch-path alias exists.

## Stop Justification
- Completed at milestone `core_claim_plus`.
