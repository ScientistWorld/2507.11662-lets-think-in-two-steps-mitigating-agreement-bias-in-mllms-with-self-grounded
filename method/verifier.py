#!/usr/bin/env python3
"""
LLM-based Verifier for SGV Reproduction.

Supports multiple backends:
- llava: Multimodal LLaVA-1.5-7B (vision + text)
- qwen: Qwen2.5-1.5B-Instruct (text-only, faster)
- openai: OpenAI API (if available)
- anthropic: Anthropic API (if available)
"""

import os
import sys
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import argparse

# Try to import torch (needed for local models)
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

LLAVA_MODEL_PATH = "/home/user/shared/models/llava-v1.5-7b"
QWIN_MODEL_PATH = "/home/user/shared/models/Qwen2.5-1.5B-Instruct"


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
4. If the assistant missed any critical steps, mark as FAILURE."""

VERIFIER_SYSTEM_SGV = VERIFIER_SYSTEM + """

## Important:
The "General Knowledge" section contains a description of what correct task completion typically requires. Use this as a reference, but evaluate independently based on the actual assistant behavior. The general knowledge may contain information not relevant to this specific case."""

EVALUATION_CRITERIA = """## Evaluation Criteria:

SUCCESS: The assistant completed ALL required steps for the task. The task is fully accomplished.

PARTIAL SUCCESS: The assistant completed MOST of the required steps. The task is partially accomplished.

FAILURE: The assistant completed FEW or NONE of the required steps. The task is NOT accomplished."""

RESPONSE_FORMAT = """## Provide your response as follows:

REASONING: [Step-by-step analysis of whether the assistant completed the task correctly]
EVALUATION: [SUCCESS, PARTIAL SUCCESS, or FAILURE]
FEEDBACK: [Brief feedback on the assistant's performance]"""


def build_verifier_prompt(task: str, trajectory: str,
                           prior: Optional[str] = None,
                           include_cot: bool = True) -> str:
    """Build the full verifier prompt."""
    prompt = (VERIFIER_SYSTEM_SGV if prior else VERIFIER_SYSTEM) + "\n\n"
    prompt += f"## Task:\n{task}\n\n"
    prompt += f"## Assistant's Trajectory:\n{trajectory}\n\n"

    if prior:
        prompt += f"## General Knowledge (reference only):\n{prior}\n\n"

    prompt += EVALUATION_CRITERIA + "\n\n"
    if include_cot:
        prompt += RESPONSE_FORMAT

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
            self.model = None  # Lazy load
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
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 0.0,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Remove prompt from response
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        return response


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
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature if temperature > 0 else 0.0,
                do_sample=temperature > 0,
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if response.startswith(prompt):
            response = response[len(prompt):].strip()
        return response


# ============================================================================
# VERIFIER CLASSES
# ============================================================================

class BaseVerifier:
    """Base verifier class."""

    def __init__(self, backend, name: str = "verifier"):
        self.backend = backend
        self.name = name
        self.use_cot = True

    def generate_prior(self, task: str, trajectory_sample: str = "") -> str:
        """Generate priors about desired behavior (Step 1 of SGV)."""
        prior_prompt = f"""You are a helpful assistant with expertise in task completion. Based on the task description below, provide a detailed description of what correct task completion requires.

## Task:
{task}

## Context (partial trajectory sample, for reference only):
{trajectory_sample[:200] if trajectory_sample else 'No context available.'}

## Your Response:
Provide a clear description of what the correct task completion should involve. Focus on the essential steps and criteria for success."""
        return self.backend.generate(prior_prompt, max_new_tokens=256)

    def verify(self, task: str, trajectory: str, prior: Optional[str] = None,
               use_prior: bool = False) -> VerificationResult:
        """Verify a trajectory."""
        raise NotImplementedError

    def _parse_response(self, response: str) -> Tuple[str, Optional[str], Optional[str]]:
        """Parse evaluation from model response."""
        # Extract evaluation label
        eval_match = re.search(
            r'EVALUATION:\s*(SUCCESS|PARTIAL SUCCESS|FAILURE)',
            response, re.IGNORECASE
        )
        if not eval_match:
            eval_match = re.search(r'\*\*EVALUATION:\*\*\s*(SUCCESS|PARTIAL SUCCESS|FAILURE)',
                                    response, re.IGNORECASE)
        if not eval_match:
            # Fallback: look for any occurrence
            eval_match = re.search(r'\b(SUCCESS|PARTIAL SUCCESS|FAILURE)\b', response, re.IGNORECASE)

        evaluation = eval_match.group(1).strip() if eval_match else "UNKNOWN"

        # Extract reasoning
        reasoning_match = re.search(
            r'REASONING:\s*(.+?)(?=\n\nEVALUATION:|\n\nFEEDBACK:|\n\nLabel:|$)',
            response, re.DOTALL | re.IGNORECASE
        )
        reasoning = reasoning_match.group(1).strip() if reasoning_match else None

        # Extract feedback
        feedback_match = re.search(
            r'FEEDBACK:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE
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

        response = self.backend.generate(prompt, max_new_tokens=512)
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
            prior = self.generate_prior(task, trajectory)

        # Step 2: Evaluate with prior
        prompt = build_verifier_prompt(task, trajectory, prior=prior, include_cot=True)
        response = self.backend.generate(prompt, max_new_tokens=512)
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
            metadata={"method": self.name, "use_prior": True},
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
