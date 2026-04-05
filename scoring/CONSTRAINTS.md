# Scientist Constraints

## Model
The scientist must use an MLLM verifier based on:
- **LLaVA-1.5-7B** (multimodal, vision+text) OR **Qwen-2.5-1.5B-Instruct** (text-only)
- These are the smallest capable models available in our environment
- The scientist may NOT use larger models (GPT-4 class, Gemini-2.5, etc.) as they require API access or proprietary weights not available in this environment
- 4-bit quantization is acceptable and recommended for memory efficiency

**Why**: The paper's core contribution (SGV as a prompting technique) is model-agnostic. The key comparison is between No-SGV and SGV on the SAME model. Using a different (larger) model would not demonstrate methodological innovation.

## Data
The scientist must use the provided **synthetic trajectory dataset** (`data/synthetic_trajectories.json`) for offline verification experiments.
- The dataset contains 30+ trajectory pairs (success + failure variants) across web navigation, reddit, classifieds, and robot manipulation tasks
- The scientist may NOT use the original VisualWebArena or OSWorld datasets (they require complex environment setup with Docker/browser agents)
- For downstream experiments, the scientist should use synthetic task setups, not full benchmark environments

**Why**: The original benchmarks require running full web/computer environments with browser agents. The synthetic dataset preserves the key evaluation structure (trajectory + ground-truth) without the infrastructure overhead.

## Evaluation Protocol
- Use **temperature=0** for deterministic evaluation
- Use **ternary scale** (SUCCESS/PARTIAL SUCCESS/FAILURE), mapped to binary (SUCCESS→1, others→0)
- Report **TNR** as the primary metric — this is the metric most sensitive to agreement bias
- Report **accuracy, TPR, bias, dSkew** as secondary metrics

## Compliance Checklist
- [ ] Using LLaVA-1.5-7B or Qwen-2.5-1.5B-Instruct (not larger proprietary models)
- [ ] Using provided synthetic trajectory dataset (not re-creating original benchmarks)
- [ ] Temperature=0 for evaluation
- [ ] Ternary scale with binary mapping
- [ ] Reporting TNR as primary metric
