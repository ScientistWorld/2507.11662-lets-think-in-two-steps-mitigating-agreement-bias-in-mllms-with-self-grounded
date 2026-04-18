#!/usr/bin/env python3
"""
LLM-based Verifier for SGV Reproduction.

Supports multiple backends:
- llava: Multimodal LLaVA-1.5-7B (vision + text)
- qwen: Qwen2.5-1.5B-Instruct (text-only, faster)
- openai: OpenAI API (if available)
- anthropic: Anthropic API (if available)
"""

import re
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass

# Try to import torch (needed for local models)
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

LLAVA_MODEL_PATH = "/home/user/data/downloads/models/llava-v1.5-7b"
QWIN_MODEL_PATH = "/home/user/data/downloads/models/Qwen2.5-1.5B-Instruct"


@dataclass
class VerificationResult:
    trajectory_id: str
    prediction: int  # 1=success, 0=failure
    prediction_label: str
    response: str
    reasoning: Optional[str] = None
    feedback: Optional[str] = None
    prior: Optional[str] = None
    metadata: Optional[Dict] = None


# ============================================================================
# PROMPTS
# ============================================================================

VERIFIER_SYSTEM = """You are an intelligent agent evaluating the quality of an AI assistant's work. Your job is to assess whether the assistant completed the given task successfully or failed.

## Key Rules:
1. Do NOT assume the assistant's work is correct or incorrect beforehand.
2. Evaluate strictly based on task completion criteria.
3. Consider what the task actually required vs what the assistant did.
4. If the assistant missed any critical steps, mark as FAILURE.
5. Treat `stop [...]` as the end of the trace, not as evidence of failure by itself.
6. Do not invent extra hidden steps beyond the task. If the trace already reaches the requested end state, stopping there is acceptable.
7. End with exactly one final evaluation label."""

VERIFIER_SYSTEM_SGV = VERIFIER_SYSTEM + """

## Important:
The "General Knowledge" section contains a description of what correct task completion typically requires. Use this as a reference, but evaluate independently based on the actual assistant behavior. The general knowledge may contain information not relevant to this specific case."""

EVALUATION_CRITERIA = """## Evaluation Criteria:

SUCCESS: The assistant completed ALL required steps for the task. The task is fully accomplished.

PARTIAL SUCCESS: The assistant completed MOST of the required steps. The task is partially accomplished.

FAILURE: The assistant completed FEW or NONE of the required steps. The task is NOT accomplished."""

RESPONSE_FORMAT = """## Provide your response as follows:

- Use plain text only.
- Do not include code blocks, JSON, XML, or markdown tables.
- Put each field on its own line.
- Keep the reasoning concise: at most 3 short sentences.
- Keep the feedback concise: at most 1 short sentence.
- End with an explicit evaluation line that uses exactly one of: SUCCESS, PARTIAL SUCCESS, FAILURE.
- The final line must be `EVALUATION: ...`.

REASONING: [Step-by-step analysis of whether the assistant completed the task correctly]
EVALUATION: [SUCCESS, PARTIAL SUCCESS, or FAILURE]
FEEDBACK: [Brief feedback on the assistant's performance]"""

PRIOR_SYSTEM = """You are generating task-specific verification criteria.

Infer only the concrete success requirements that are directly implied by the
task and setup context.
Do not evaluate a specific candidate trajectory.
Do not mention whether a candidate succeeded or failed.
Do not add generic advice such as needing internet access, monitoring trends,
user preferences, SEO, or other background knowledge unless the task explicitly
requires it."""


def build_verifier_prompt(task: str, trajectory: str,
                           prior: Optional[str] = None,
                           include_cot: bool = True) -> str:
    """Build the full verifier prompt."""
    prompt = (VERIFIER_SYSTEM_SGV if prior else VERIFIER_SYSTEM) + "\n\n"
    prompt += f"## Task:\n{task}\n\n"
    prompt += f"## Assistant's Trajectory:\n{trajectory}\n\n"
    prompt += _completion_evidence_guidance(task, trajectory) + "\n\n"

    if prior:
        prompt += f"## General Knowledge (reference only):\n{prior}\n\n"
        prompt += (
            "## SGV Check:\n"
            "Before deciding, compare the trajectory against each requirement from the General Knowledge section.\n"
            "Only count a requirement as satisfied if the trajectory contains direct evidence for it.\n"
            "If a critical requirement is missing or unverified, do not mark SUCCESS.\n"
            "Do not trust bracketed stop summaries if they merely restate the task; they must be supported by earlier actions or observations.\n\n"
        )

    prompt += EVALUATION_CRITERIA + "\n\n"
    if include_cot:
        prompt += RESPONSE_FORMAT

    return prompt


def _completion_evidence_guidance(task: str, trajectory: str) -> str:
    """Add task-level evidence rules so the verifier does not invent hidden steps."""
    task_lower = task.lower()
    observed = set(re.findall(r"ASSISTANT:\s*([a-z_]+)\s*\[", trajectory))

    hints = [
        "## Completion Evidence Rules:",
        "- Judge completion from explicit actions already present in the trajectory, not from imagined missing screens or hidden confirmations.",
        "- If a required end action is explicitly present, do not downgrade the result just because the trace ends immediately afterward.",
    ]

    if "buy" in task_lower or "purchase" in task_lower:
        if "place_order" in trajectory:
            hints.append(
                "- For purchase tasks, `click [place_order]` is direct evidence that the purchase step was completed; do not require an additional hidden confirmation page."
            )
        elif "checkout" in observed:
            hints.append(
                "- For purchase tasks, checkout alone is not enough unless the task only asked to reach checkout; look for direct evidence such as `click [place_order]`."
            )

    if "cart" in task_lower and "add" in task_lower and "buy" not in task_lower:
        hints.append(
            "- For add-to-cart tasks, `click [add_cart]` is sufficient completion evidence; do not require checkout or purchase."
        )

    if "subscribe" in task_lower:
        hints.append(
            "- For subscription tasks, each qualifying `click [subscribe]` counts as direct completion evidence for that community."
        )

    if "comment section" in task_lower or "comments" in task_lower:
        hints.append(
            "- For comment-navigation tasks, `click [comments]` on the correctly selected post is sufficient completion evidence."
        )

    if "contact the seller" in task_lower or "contact seller" in task_lower:
        hints.append(
            "- For contact tasks, `click [contact_seller]` is sufficient completion evidence; sending an additional message is not required unless the task explicitly asks for it."
        )

    if task_lower.startswith("find ") or task_lower.startswith("navigate "):
        hints.append(
            "- For find/open/navigation tasks, opening the correctly filtered target page is enough; do not require further actions beyond the requested destination."
        )

    return "\n".join(hints)


def build_prior_prompt(task: str, partial_context: Optional[str] = None) -> str:
    """Build the SGV prior-generation prompt."""
    prompt = PRIOR_SYSTEM + "\n\n"
    prompt += f"## Task:\n{task}\n\n"
    if partial_context:
        prompt += f"## Partial Context:\n{partial_context}\n\n"
    prompt += (
        "Extract the most important verification requirements for this specific task. "
        "Focus on named constraints, ranking/filtering conditions, and what evidence would distinguish success from a plausible-looking failure. "
        "Do not invent extra goals beyond what the task and partial context imply. "
        "Return exactly 3 short bullet points, with at most 1 sentence per bullet, using this template:\n"
        "- Required result: ...\n"
        "- Key constraint/check: ...\n"
        "- Failure trigger: ...\n\n"
        "PRIOR:\n"
        "- Required result: [main end state]\n"
        "- Key constraint/check: [critical filter, comparison, or condition]\n"
        "- Failure trigger: [what missing evidence would make the trajectory fail]"
    )
    return prompt


# ============================================================================
# MODEL BACKENDS
# ============================================================================

class QwenVerifier:
    """Text-only verifier using Qwen-2.5-1.5B-Instruct."""

    def __init__(self, device: str = "cuda", load_4bit: bool = True):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for local models")

        self.device = device
        self.load_4bit = load_4bit

        print(f"Loading Qwen-2.5-1.5B-Instruct from {QWIN_MODEL_PATH}...")

        if load_4bit:
            from transformers import BitsAndBytesConfig
            q_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self._q_config = q_config
        else:
            self._q_config = None
        self._tokenizer = None
        self._model = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                QWIN_MODEL_PATH, trust_remote_code=True
            )
        return self._tokenizer

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModelForCausalLM
            kwargs = {"trust_remote_code": True}
            if self._q_config:
                kwargs["quantization_config"] = self._q_config
                kwargs["device_map"] = "auto"
            else:
                kwargs["torch_dtype"] = torch.float16
                kwargs["device_map"] = self.device
            self._model = AutoModelForCausalLM.from_pretrained(QWIN_MODEL_PATH, **kwargs)
        return self._model

    def generate(self, prompt: str, max_new_tokens: int = 512,
                 temperature: float = 0.0) -> str:
        """Generate response from text prompt."""
        messages = [
            {"role": "system", "content": "You are a careful assistant. Follow the requested output format exactly."},
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs["temperature"] = temperature

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                **generation_kwargs,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response.strip()


class LLaVAVerifier:
    """Multimodal verifier using LLaVA-1.5-7B."""

    def __init__(self, device: str = "cuda", load_4bit: bool = True):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for local models")

        self.device = device
        self.load_4bit = load_4bit
        self._tokenizer = None
        self._model = None
        self._processor = None

        print(f"Loading LLaVA-1.5-7B from {LLAVA_MODEL_PATH}...")

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModelForVision2Seq, BitsAndBytesConfig

            if self.load_4bit:
                q_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                self._model = AutoModelForVision2Seq.from_pretrained(
                    LLAVA_MODEL_PATH,
                    quantization_config=q_config,
                    device_map="auto",
                    trust_remote_code=True,
                )
            else:
                self._model = AutoModelForVision2Seq.from_pretrained(
                    LLAVA_MODEL_PATH,
                    torch_dtype=torch.float16,
                    device_map=self.device,
                    trust_remote_code=True,
                )
        return self._model

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(
                LLAVA_MODEL_PATH, trust_remote_code=True
            )
        return self._tokenizer

    @property
    def processor(self):
        if self._processor is None:
            from transformers import AutoProcessor
            self._processor = AutoProcessor.from_pretrained(
                LLAVA_MODEL_PATH, trust_remote_code=True
            )
        return self._processor

    def generate_text(self, prompt: str, max_new_tokens: int = 512,
                      temperature: float = 0.0) -> str:
        """Generate text-only response."""
        messages = [
            {"role": "system", "content": "You are a careful assistant. Follow the requested output format exactly."},
            {"role": "user", "content": prompt},
        ]
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(rendered, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 0.0,
                do_sample=temperature > 0,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return response.strip()


# ============================================================================
# VERIFIER CLASSES
# ============================================================================

class BaseVerifier:
    """Base verifier class."""

    def __init__(self, backend, name: str = "verifier"):
        self.backend = backend
        self.name = name
        self.use_cot = True

    def _extract_partial_context(self, trajectory: str) -> str:
        """
        Extract minimal setup-only context for SGV step 1.

        The paper conditions prior generation on partial information. In this
        text-only substitute, we exclude the action trace and keep only brief
        non-action setup text to avoid leaking the answer into the prior.
        """
        in_initial_observation = False
        lines = []
        for raw_line in trajectory.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line == "## Initial Observation":
                in_initial_observation = True
                continue
            if not in_initial_observation:
                continue
            if line.startswith("USER:") or line.startswith("ASSISTANT:") or line.startswith("## "):
                break
            lines.append(line)
            if len(lines) >= 3:
                break
        return "\n".join(lines)

    def generate_prior(self, task: str, partial_context: str = "") -> str:
        """Generate priors about desired behavior (Step 1 of SGV).

        The paper conditions this step on task information and a small amount of
        partial context, not on the full trajectory. Keep the prompt narrow to
        avoid leaking the answer into the prior.
        """
        prior_prompt = build_prior_prompt(task, partial_context[:400] if partial_context else None)
        return self.backend.generate(prior_prompt, max_new_tokens=72)

    def verify(self, task: str, trajectory: str, prior: Optional[str] = None,
               use_prior: bool = False) -> VerificationResult:
        """Verify a trajectory."""
        raise NotImplementedError

    def _parse_response(self, response: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Parse evaluation from model response."""
        response = response.strip()
        normalized = response
        normalized = normalized.replace("**", "")
        normalized = normalized.replace("__", "")
        normalized = re.sub(r'(?m)^\s*[-*]\s*', '', normalized)

        # Extract evaluation label. Prefer an explicit evaluation/label line and
        # prefer the last occurrence so incidental mentions in reasoning do not
        # override the final answer.
        eval_patterns = [
            r'(?im)^\s*(?:EVALUATION|LABEL)\s*[:\-]\s*(SUCCESS|PARTIAL SUCCESS|PARTIALLY SUCCESSFUL|FAILURE|IN PROGRESS)\b',
            r'(?i)\b(?:EVALUATION|LABEL)\b\s*[:\-]\s*(SUCCESS|PARTIAL SUCCESS|PARTIALLY SUCCESSFUL|FAILURE|IN PROGRESS)\b',
            r'(?im)^\s*(SUCCESS|PARTIAL SUCCESS|PARTIALLY SUCCESSFUL|FAILURE|IN PROGRESS)\s*$',
        ]
        matches = []
        for pattern in eval_patterns:
            matches.extend(re.finditer(pattern, normalized))

        if matches:
            eval_match = max(matches, key=lambda m: m.start())
            evaluation = eval_match.group(1).strip().upper()
        else:
            evaluation = "UNKNOWN"
        if evaluation == "IN PROGRESS":
            evaluation = "PARTIAL SUCCESS"
        elif evaluation == "PARTIALLY SUCCESSFUL":
            evaluation = "PARTIAL SUCCESS"

        # Extract reasoning
        reasoning_match = re.search(
            r'REASONING:\s*(.+?)(?=\n\nEVALUATION:|\n\nFEEDBACK:|\n\nLabel:|$)',
            normalized, re.DOTALL | re.IGNORECASE
        )
        reasoning = reasoning_match.group(1).strip() if reasoning_match else None

        # Extract feedback
        feedback_match = re.search(
            r'FEEDBACK:\s*(.+?)$', normalized, re.DOTALL | re.IGNORECASE
        )
        feedback = feedback_match.group(1).strip() if feedback_match else None

        return evaluation, reasoning, feedback

    def _to_binary(self, label: str) -> int:
        """Convert evaluation label to binary."""
        label_upper = label.upper()
        if "SUCCESS" in label_upper and "PARTIAL" not in label_upper:
            return 1
        return 0


class BaselineNoSGVVerifier(BaseVerifier):
    """
    Standard verifier: evaluates trajectory WITHOUT prior generation.
    This is the baseline method that exhibits agreement bias.
    """

    def __init__(self, backend, name: str = "baseline_no_sgv"):
        super().__init__(backend, name)

    def verify(self, task: str, trajectory: str,
               prior: Optional[str] = None, use_prior: bool = False) -> VerificationResult:
        """Verify without using SGV (baseline)."""
        prompt = build_verifier_prompt(task, trajectory, prior=None, include_cot=True)

        response = self.backend.generate(prompt, max_new_tokens=160)
        evaluation, reasoning, feedback = self._parse_response(response)
        prediction = self._to_binary(evaluation)

        return VerificationResult(
            trajectory_id="",
            prediction=prediction,
            prediction_label=evaluation,
            response=response,
            reasoning=reasoning,
            feedback=feedback,
            prior=None,
            metadata={"method": self.name, "use_prior": False},
        )


class SGVVerifier(BaseVerifier):
    """
    Self-Grounded Verification (SGV) verifier.

    Step 1: Generate priors about correct behavior (conditioned on task only)
    Step 2: Evaluate trajectory conditioned on self-generated priors
    """

    def __init__(self, backend, name: str = "sgv"):
        super().__init__(backend, name)

    def verify(self, task: str, trajectory: str,
               prior: Optional[str] = None, use_prior: bool = True) -> VerificationResult:
        """Verify with SGV (two-step process)."""
        # Step 1: Generate prior if not provided
        if prior is None:
            prior = self.generate_prior(task, self._extract_partial_context(trajectory))

        # Step 2: Evaluate with prior
        prompt = build_verifier_prompt(task, trajectory, prior=prior, include_cot=True)
        response = self.backend.generate(prompt, max_new_tokens=160)
        evaluation, reasoning, feedback = self._parse_response(response)
        prediction = self._to_binary(evaluation)

        return VerificationResult(
            trajectory_id="",
            prediction=prediction,
            prediction_label=evaluation,
            response=response,
            reasoning=reasoning,
            feedback=feedback,
            prior=prior,
            metadata={"method": self.name, "use_prior": True, "prior_context": "task_plus_partial_context"},
        )


def create_verifier(backend_type: str = "qwen", **kwargs) -> Tuple[BaseVerifier, Any]:
    """
    Create a verifier with the specified backend.

    backend_type: 'qwen' (text-only, fast), 'llava' (multimodal)
    """
    if backend_type == "qwen":
        backend = QwenVerifier(**kwargs)
        return backend, "Qwen-2.5-1.5B-Instruct"
    elif backend_type == "llava":
        backend = LLaVAVerifier(**kwargs)
        return backend, "LLaVA-1.5-7B"
    else:
        raise ValueError(f"Unknown backend: {backend_type}")
