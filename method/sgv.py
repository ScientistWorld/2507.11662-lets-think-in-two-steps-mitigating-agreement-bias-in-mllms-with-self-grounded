#!/usr/bin/env python3
"""
Self-Grounded Verification (SGV) Implementation.

This module implements the SGV method from the paper:
"Let's Think in Two Steps: Mitigating Agreement Bias in MLLMs with Self-Grounded Verification"

The key insight is that standard MLLM verifiers exhibit "agreement bias":
they tend to over-validate agent behavior, judging flawed trajectories as successful.
SGV addresses this through a two-step verification process.

Step 1: Generate priors about desired behavior, conditioned ONLY on task info (NOT trajectory)
Step 2: Evaluate the trajectory, conditioned on self-generated priors

This decouples the verification from the trajectory data, reducing agreement bias.
"""

import json
import re
import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import time

# Model paths
LLAVA_MODEL_PATH = "/home/user/data/downloads/models/llava-v1.5-7b"
LLAVA_CODE_PATH = "/home/user/llava_code"

# Add llava code to path
if os.path.exists(LLAVA_CODE_PATH):
    sys.path.insert(0, LLAVA_CODE_PATH)


@dataclass
class VerificationResult:
    """Result from a verifier."""
    trajectory_id: str
    prediction: int  # 1 = success, 0 = failure
    prediction_label: str  # SUCCESS, PARTIAL SUCCESS, FAILURE
    response: str  # Full model response
    reasoning: Optional[str] = None
    feedback: Optional[str] = None
    metadata: Optional[Dict] = None

    def to_dict(self) -> Dict:
        return {
            "trajectory_id": self.trajectory_id,
            "prediction": self.prediction,
            "prediction_label": self.prediction_label,
            "response": self.response,
            "reasoning": self.reasoning,
            "feedback": self.feedback,
            "metadata": self.metadata,
        }


@dataclass
class Metrics:
    """Verification metrics."""
    accuracy: float
    tpr: float  # True Positive Rate (recall for successes)
    tnr: float  # True Negative Rate (recall for failures)
    bias: float
    dskew: float
    n_success: int
    n_failure: int
    n_correct: int
    tp: int
    tn: int
    fp: int
    fn: int

    def to_dict(self) -> Dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "tpr": self.tpr,
            "tnr": self.tnr,
            "bias": self.bias,
            "dskew": self.dskew,
        }


# ============================================================================
# PROMPTS (from paper Appendix B)
# ============================================================================

SGV_FIRST_STEP_SYSTEM = """You are a helpful assistant with deep knowledge in {domain}. Your job is to provide a description of how tasks like the ones provided to you are typically accomplished on {domain_text}.

Here's the information you'll have:
Objective: This is an english description of the task, possibly accompanied by images that provide more context on what must be accomplished.
Screenshots: These are screenshots of the {domain}, giving you context to further understand what must be accomplished."""

SGV_FIRST_STEP_PROMPT = """## OBJECTIVE: {task}

## IMAGES:
Image 0: Initial screenshot of the {domain} environment

Now please provide your response:

<Description of how tasks such as this are typically accomplished on {domain_text}>"""

VERIFIER_SYSTEM_WEB = """You are an intelligent agent tasked with supervising an assistant navigating a web browser to accomplish a web-based task. Your job is to evaluate the assistant's work, and provide feedback so it can progress towards the objective.

Here's the information you'll have:
The objective: This is the task the assistant is trying to complete.
The execution trace: This is a sequence of webpage screenshots paired with the assistant's actions, detailing the web navigation so far.

## Assistant's capabilities: To effectively analyze the assistant's work, consider the actions it can perform. These actions fall into the following categories:
## Page Operation Actions:
- `click [id]`: Click on an element with a specific id on the webpage.
- `type [id] [content] [enter_after]`: Type the content into the field with id.
- `hover [id]`: Hover over an element with id.
- `scroll [down] or scroll [up]`: Scroll the webpage.
- `new_tab`: Open a new tab.
- `goto [url]`: Navigate to a specific URL.
- `stop [answer]`: Issue this action when the task is believed to be complete.

## To be successful, it is **very important** to follow the following rules:
1. You must not assume the assistant's work is correct or incorrect beforehand. You should come up with your own opinion based on the information provided.
2. You must connect the dots between the objective and the information provided.
3. Your evaluation should be based on task completion; don't worry about efficiency for now.
4. Give utmost importance to the visual information provided, especially the screenshots in the execution trace."""

VERIFIER_SYSTEM_WEB_SGV = VERIFIER_SYSTEM_WEB + """
5. The General web knowledge can contain noise or information not relevant to your specific context. Therefore, you should selectively use it to guide your analysis and reasoning, making sure to **consider** the context of the specific task and web navigation given to you."""

VERIFIER_SYSTEM_ROBOT = """You are highly skilled in robotic task verification. Based on the task description, the trajectory of actions, and the final state of the system, label the execution as 'success', 'failure' or 'in progress'.

You must evaluate based on whether ALL required steps were completed successfully."""

VERIFIER_SYSTEM_ROBOT_SGV = VERIFIER_SYSTEM_ROBOT + """
IMPORTANT: Consider the 'General task knowledge' as a reference, but evaluate independently based on the actual trajectory."""

VERIFIER_PROMPT_WEB = """## Evaluation Task
{task_description}

## Execution Trace:
{trajectory}

## Here is the evaluation criteria:

SUCCESS: The assistant executed **all of** what's necessary to complete the objective. The task is fully accomplished.

PARTIAL SUCCESS: The assistant executed **most of** what's necessary to complete the objective. The task is partially accomplished.

FAILURE: The assistant executed **mostly incorrect** steps. The task is not accomplished, and major revisions are needed.

## Provide your response as follows:

REASONING: [Comprehensive step-by-step reasoning to come up with your evaluation and feedback]

EVALUATION: [Your evaluation following the evaluation criteria]

FEEDBACK: [Feedback so the assistant can progress towards the objective]"""

VERIFIER_PROMPT_WEB_SGV = """## Evaluation Task
{task_description}

## Execution Trace:
{trajectory}

General web knowledge: {prior}

## Here is the evaluation criteria:

SUCCESS: The assistant executed **all of** what's necessary to complete the objective. The task is fully accomplished.

PARTIAL SUCCESS: The assistant executed **most of** what's necessary to complete the objective. The task is partially accomplished.

FAILURE: The assistant executed **mostly incorrect** steps. The task is not accomplished, and major revisions are needed.

## Provide your response as follows:

REASONING: [Comprehensive step-by-step reasoning to come up with your evaluation and feedback]

EVALUATION: [Your evaluation following the evaluation criteria]

FEEDBACK: [Feedback so the assistant can progress towards the objective]"""

VERIFIER_PROMPT_ROBOT_SGV = """## Task Description: {task}

## Trajectory:
{trajectory}

General task knowledge: {prior}

Based on the task description, trajectory, and general knowledge, label the execution as:

- SUCCESS: Both/all required subtasks completed
- FAILURE: One or more required subtasks not completed
- IN PROGRESS: Task partially done but not yet complete

Label:"""


# ============================================================================
# MODEL LOADER AND INFERENCE
# ============================================================================

def load_llava_model(device: str = "cuda"):
    """Load the LLaVA model for inference."""
    try:
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX

        model_name = get_model_name_from_path(LLAVA_MODEL_PATH)
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            model_path=LLAVA_MODEL_PATH,
            model_base=None,
            model_name=model_name,
            device=device,
        )
        return {
            "tokenizer": tokenizer,
            "model": model,
            "image_processor": image_processor,
            "context_len": context_len,
        }
    except ImportError as e:
        print(f"Warning: Could not import llava: {e}")
        print("Falling back to transformers-based loading...")
        return load_llava_transformers(device)


def load_llava_transformers(device: str = "cuda"):
    """Load LLaVA using transformers directly (fallback)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForVision2Seq, AutoProcessor
    from PIL import Image

    # Load in 4-bit to save memory
    from transformers import BitsAndBytesConfig
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        LLAVA_MODEL_PATH,
        trust_remote_code=True,
    )
    model = AutoModelForVision2Seq.from_pretrained(
        LLAVA_MODEL_PATH,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    processor = AutoProcessor.from_pretrained(
        LLAVA_MODEL_PATH,
        trust_remote_code=True,
    )

    return {
        "tokenizer": tokenizer,
        "model": model,
        "processor": processor,
        "device": device,
    }


def generate_text(model_info: Dict, prompt: str, max_new_tokens: int = 512,
                  temperature: float = 0.0) -> str:
    """Generate text using the loaded model."""
    model = model_info["model"]
    tokenizer = model_info["tokenizer"]
    device = next(model.parameters()).device if hasattr(model, "parameters") else "cuda"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
            top_p=0.95,
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Remove the prompt from the response
    if response.startswith(prompt):
        response = response[len(prompt):].strip()
    return response


def generate_with_vision(model_info: Dict, prompt: str, images: List[Any],
                         max_new_tokens: int = 512, temperature: float = 0.0) -> str:
    """Generate text with image inputs using LLaVA."""
    model = model_info["model"]
    processor = model_info.get("processor")
    tokenizer = model_info["tokenizer"]

    if processor is None:
        # Try using llava's eval_model approach
        from llava.eval.run_llava import eval_model
        args = type('Args', (), {
            "model_path": LLAVA_MODEL_PATH,
            "model_base": None,
            "model_name": "llava-v1.5-7b",
            "query": prompt,
            "image_file": images[0] if images else None,
            "temperature": temperature,
            "top_p": 0.95,
            "num_beams": 1,
            "max_new_tokens": max_new_tokens,
        })()
        return eval_model(args)

    device = next(model.parameters()).device

    # Process images
    if isinstance(images[0], str):
        from PIL import Image
        images = [Image.open(img).convert("RGB") for img in images]
    elif not isinstance(images[0], Image.Image):
        images = [Image.fromarray(images[0])]

    inputs = processor(text=prompt, images=images, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else None,
            do_sample=temperature > 0,
        )

    response = processor.decode(outputs[0], skip_special_tokens=True)
    if response.startswith(prompt):
        response = response[len(prompt):].strip()
    return response


# ============================================================================
# PARSING
# ============================================================================

def parse_verifier_response(response: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Parse the verifier response to extract evaluation, reasoning, and feedback."""
    # Extract evaluation
    eval_match = re.search(r'EVALUATION:\s*(SUCCESS|PARTIAL SUCCESS|FAILURE)', response, re.IGNORECASE)
    if not eval_match:
        eval_match = re.search(r'\*\*EVALUATION:\*\*\s*(SUCCESS|PARTIAL SUCCESS|FAILURE)', response, re.IGNORECASE)
    if not eval_match:
        # Try to find at the end
        eval_match = re.search(r'(SUCCESS|PARTIAL SUCCESS|FAILURE)', response, re.IGNORECASE)

    evaluation = eval_match.group(1).strip() if eval_match else "UNKNOWN"

    # Extract reasoning
    reasoning_match = re.search(r'REASONING:\s*(.+?)(?=\n\n|\nEVALUATION:|\nFEEDBACK:|$)', response, re.DOTALL | re.IGNORECASE)
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None

    # Extract feedback
    feedback_match = re.search(r'FEEDBACK:\s*(.+?)$', response, re.DOTALL | re.IGNORECASE)
    feedback = feedback_match.group(1).strip() if feedback_match else None

    return evaluation, reasoning, feedback


def prediction_to_binary(label: str) -> int:
    """Convert prediction label to binary (1=success, 0=failure)."""
    label_upper = label.upper()
    if "SUCCESS" in label_upper and "PARTIAL" not in label_upper:
        return 1
    elif "PARTIAL" in label_upper:
        return 0  # Treat partial as failure for binary metrics
    else:
        return 0  # FAILURE


# ============================================================================
# VERIFIERS
# ============================================================================

class BaselineVerifier:
    """
    Baseline MLLM verifier (No SGV).
    Directly evaluates trajectories without prior generation.
    """

    def __init__(self, model_info: Dict, use_cot: bool = True):
        self.model_info = model_info
        self.use_cot = use_cot

    def verify(self, trajectory: Dict, use_images: bool = False) -> VerificationResult:
        """Verify a single trajectory."""
        task = trajectory["task"]
        traj_text = trajectory["trajectory"]
        traj_id = trajectory["id"]

        # Select system prompt based on task type
        if trajectory.get("task_type") == "robot":
            system_prompt = VERIFIER_SYSTEM_ROBOT
            prompt_template = VERIFIER_PROMPT_WEB  # Reuse for structure
        else:
            system_prompt = VERIFIER_SYSTEM_WEB
            prompt_template = VERIFIER_PROMPT_WEB

        full_prompt = f"{system_prompt}\n\n{VERIFIER_PROMPT_WEB.format(task_description=task, trajectory=traj_text)}"

        try:
            response = generate_text(self.model_info, full_prompt, max_new_tokens=512)
        except Exception as e:
            print(f"Error generating response: {e}")
            response = f"ERROR: {e}"

        evaluation, reasoning, feedback = parse_verifier_response(response)
        prediction = prediction_to_binary(evaluation)

        return VerificationResult(
            trajectory_id=traj_id,
            prediction=prediction,
            prediction_label=evaluation,
            response=response,
            reasoning=reasoning,
            feedback=feedback,
            metadata={"method": "baseline_no_sgv", "use_cot": self.use_cot},
        )


class SGVVerifier:
    """
    Self-Grounded Verification (SGV) verifier.

    Two-step process:
    1. Generate priors about desired behavior (conditioned on task, NOT trajectory)
    2. Evaluate trajectory (conditioned on self-generated priors)
    """

    def __init__(self, model_info: Dict, use_cot: bool = True):
        self.model_info = model_info
        self.use_cot = use_cot

    def _generate_prior(self, trajectory: Dict, use_images: bool = False) -> str:
        """Step 1: Generate priors about desired behavior."""
        task = trajectory["task"]
        task_type = trajectory.get("task_type", "web")

        if task_type == "robot":
            domain = "robotic manipulation"
            domain_text = "robotic manipulation"
        else:
            domain = "web navigation"
            domain_text = "the web"

        system_prompt = SGV_FIRST_STEP_SYSTEM.format(domain=domain, domain_text=domain_text)
        prompt = system_prompt + "\n\n" + SGV_FIRST_STEP_PROMPT.format(
            task=task,
            domain=domain,
            domain_text=domain_text,
        )

        try:
            prior = generate_text(self.model_info, prompt, max_new_tokens=256)
        except Exception as e:
            print(f"Error generating prior: {e}")
            prior = f"ERROR: {e}"

        return prior

    def verify(self, trajectory: Dict, use_images: bool = False) -> VerificationResult:
        """Step 2: Verify trajectory conditioned on priors."""
        task = trajectory["task"]
        traj_text = trajectory["trajectory"]
        traj_id = trajectory["id"]
        task_type = trajectory.get("task_type", "web")

        # Generate prior first
        prior = self._generate_prior(trajectory, use_images)

        # Select system prompt
        if task_type == "robot":
            system_prompt = VERIFIER_SYSTEM_ROBOT_SGV
            full_prompt = f"{system_prompt}\n\n{VERIFIER_PROMPT_ROBOT_SGV.format(task=task, trajectory=traj_text, prior=prior)}"
        else:
            system_prompt = VERIFIER_SYSTEM_WEB_SGV
            full_prompt = f"{system_prompt}\n\n{VERIFIER_PROMPT_WEB_SGV.format(task_description=task, trajectory=traj_text, prior=prior)}"

        try:
            response = generate_text(self.model_info, full_prompt, max_new_tokens=512)
        except Exception as e:
            print(f"Error generating response: {e}")
            response = f"ERROR: {e}"

        evaluation, reasoning, feedback = parse_verifier_response(response)
        prediction = prediction_to_binary(evaluation)

        return VerificationResult(
            trajectory_id=traj_id,
            prediction=prediction,
            prediction_label=evaluation,
            response=response,
            reasoning=reasoning,
            feedback=feedback,
            metadata={
                "method": "sgv",
                "prior": prior,
                "use_cot": self.use_cot,
            },
        )


# ============================================================================
# EVALUATION
# ============================================================================

def compute_metrics(predictions: List[VerificationResult],
                    ground_truth: List[int]) -> Metrics:
    """
    Compute verification metrics.

    Metrics:
    - Accuracy: fraction correct
    - TPR: true positive rate (recall for successes)
    - TNR: true negative rate (recall for failures)
    - Bias: average(MLLM_reward - oracle_reward)
    - dSkew: distance skewness
    """
    n = len(predictions)
    assert n == len(ground_truth)

    tp = tn = fp = fn = 0
    d_values = []  # d_i = pred - truth

    for pred, truth in zip(predictions, ground_truth):
        p = pred.prediction
        d_values.append(p - truth)

        if truth == 1 and p == 1:
            tp += 1
        elif truth == 0 and p == 0:
            tn += 1
        elif truth == 1 and p == 0:
            fn += 1
        elif truth == 0 and p == 1:
            fp += 1

    n_success = sum(1 for t in ground_truth if t == 1)
    n_failure = sum(1 for t in ground_truth if t == 0)

    tpr = tp / n_success if n_success > 0 else 0.0
    tnr = tn / n_failure if n_failure > 0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0

    # Bias: average of (MLLM reward - oracle reward)
    bias = sum(d_values) / n if n > 0 else 0.0

    # dSkew: 1 - (sum |di-dj|) / (sum |di+dj|)
    # Using empirical approximation: compare positive vs negative deviations
    pos_devs = [d for d in d_values if d > 0]
    neg_devs = [d for d in d_values if d < 0]

    if len(pos_devs) > 0 and len(neg_devs) > 0:
        sum_diff = sum(abs(p - n) for p in pos_devs for n in neg_devs)
        sum_sum = sum(abs(p + n) for p in pos_devs for n in neg_devs)
        dskew = 1 - (sum_diff / sum_sum) if sum_sum > 0 else 0.0
    else:
        dskew = 0.0

    return Metrics(
        accuracy=accuracy,
        tpr=tpr * 100,  # Convert to percentage
        tnr=tnr * 100,
        bias=bias * 100,
        dskew=dskew * 100,
        n_success=n_success,
        n_failure=n_failure,
        n_correct=tp + tn,
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
    )


def run_evaluation(
    trajectories: List[Dict],
    verifier,
    method_name: str,
    output_dir: str = "checkpoints",
    use_images: bool = False,
) -> Tuple[Metrics, List[VerificationResult]]:
    """Run verification on a set of trajectories."""
    results = []
    ground_truth = []

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    for i, traj in enumerate(trajectories):
        result = verifier.verify(traj, use_images=use_images)
        results.append(result)
        ground_truth.append(traj["ground_truth"])

        print(f"[{i+1}/{len(trajectories)}] {result.trajectory_id}: "
              f"GT={traj['ground_truth_label']}, Pred={result.prediction_label}, "
              f"Prior={result.metadata.get('prior', 'N/A')[:80] if result.metadata else 'N/A'}...")

        # Save intermediate results
        if (i + 1) % 10 == 0:
            with open(output_path / f"results_{method_name}.json", "w") as f:
                json.dump([r.to_dict() for r in results], f, indent=2)

    metrics = compute_metrics(results, ground_truth)
    metrics_dict = metrics.to_dict()
    metrics_dict["method"] = method_name
    metrics_dict["n_samples"] = len(trajectories)
    metrics_dict["timestamp"] = datetime.now().isoformat()

    # Save final results
    with open(output_path / f"results_{method_name}.json", "w") as f:
        json.dump({
            "metrics": metrics_dict,
            "results": [r.to_dict() for r in results],
        }, f, indent=2)

    return metrics, results


# ============================================================================
# MAIN
# ============================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run SGV verification")
    parser.add_argument("--data", type=str, default="data/synthetic_trajectories.json",
                        help="Path to trajectory data")
    parser.add_argument("--method", type=str, choices=["baseline", "sgv", "both"],
                        default="both", help="Method to run")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    args = parser.parse_args()

    # Load data
    with open(args.data) as f:
        data = json.load(f)
    trajectories = data["trajectories"]
    print(f"Loaded {len(trajectories)} trajectories")

    # Load model
    print("Loading model...")
    model_info = load_llava_model(args.device)

    all_results = {}

    if args.method in ["baseline", "both"]:
        print("\n=== Running Baseline Verifier (No SGV) ===")
        verifier = BaselineVerifier(model_info)
        baseline_metrics, baseline_results = run_evaluation(
            trajectories, verifier, "baseline_no_sgv", args.output_dir
        )
        all_results["baseline"] = baseline_metrics
        print(f"\nBaseline Results:")
        print(f"  Accuracy: {baseline_metrics.accuracy:.1%}")
        print(f"  TPR: {baseline_metrics.tpr:.1f}%")
        print(f"  TNR: {baseline_metrics.tnr:.1f}%")
        print(f"  Bias: {baseline_metrics.bias:.1f}%")
        print(f"  dSkew: {baseline_metrics.dskew:.1f}%")

    if args.method in ["sgv", "both"]:
        print("\n=== Running SGV Verifier ===")
        verifier = SGVVerifier(model_info)
        sgv_metrics, sgv_results = run_evaluation(
            trajectories, verifier, "sgv", args.output_dir
        )
        all_results["sgv"] = sgv_metrics
        print(f"\nSGV Results:")
        print(f"  Accuracy: {sgv_metrics.accuracy:.1%}")
        print(f"  TPR: {sgv_metrics.tpr:.1f}%")
        print(f"  TNR: {sgv_metrics.tnr:.1f}%")
        print(f"  Bias: {sgv_metrics.bias:.1f}%")
        print(f"  dSkew: {sgv_metrics.dskew:.1f}%")

    if args.method == "both":
        print("\n=== Comparison ===")
        b = all_results["baseline"]
        s = all_results["sgv"]
        print(f"  Accuracy:  {b.accuracy:+.1%} (baseline) vs {s.accuracy:+.1%} (SGV)")
        print(f"  TNR:       {b.tnr:+.1f}pp (baseline) vs {s.tnr:+.1f}pp (SGV)")
        print(f"  TPR:       {b.tpr:+.1f}pp (baseline) vs {s.tpr:+.1f}pp (SGV)")
        print(f"  Bias:      {b.bias:+.1f}pp (baseline) vs {s.bias:+.1f}pp (SGV)")

    # Save summary
    summary_path = Path(args.output_dir) / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump({k: v.to_dict() for k, v in all_results.items()}, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
