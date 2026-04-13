#!/usr/bin/env python3
"""
Synthetic trajectory data generator for SGV reproduction.

Generates evaluation trajectories that capture the key properties of the paper's setting:
- Task descriptions (text + optional image context)
- Agent trajectories (sequence of actions + state descriptions)
- Ground-truth oracle labels (success/failure)

The trajectories are designed to exhibit the "agreement bias" phenomenon:
- Failed trajectories: agent misses critical steps but takes reasonable-looking actions
- Successful trajectories: agent correctly completes all required steps

This allows us to evaluate whether SGV helps the verifier correctly
distinguish failures from successes.
"""

import json
import random
import os
from pathlib import Path
from typing import List, Dict, Any

# ==============================================================================
# TASK TEMPLATES
# Each template defines:
#   - task: the user's instruction
#   - correct_actions: steps the agent SHOULD take
#   - wrong_actions: common mistakes the agent makes instead
#   - failure_mode: why the wrong actions cause failure
#   - success: why the correct actions lead to success
# ==============================================================================

WEB_TASK_TEMPLATES = [
    {
        "category": "shopping",
        "task": 'Buy the cheapest laptop under $1000 from the electronics section.',
        "correct_summary": "Search for laptops, filter by price, select cheapest, add to cart, checkout",
        "wrong_summary": "Search for laptops, click first result, add to cart, checkout",
        "failure_reason": "The agent buys the first laptop without comparing prices, which may be expensive.",
        "task_type": "shopping",
    },
    {
        "category": "shopping",
        "task": 'Find a red dress under $50 that comes in size medium.',
        "correct_summary": "Search for red dress, filter by color=red, price<50, size=medium, add to cart",
        "wrong_summary": "Search for red dress, click first red dress visible, add to cart",
        "failure_reason": "The agent selects a red dress without verifying size or price constraints.",
        "task_type": "shopping",
    },
    {
        "category": "shopping",
        "task": 'Subscribe to all subreddits that mention "AI" that have a cat image.',
        "correct_summary": "Search subreddits with 'AI' keyword, check each for cat images, subscribe to matches",
        "wrong_summary": "Subscribe to the first subreddit mentioning 'AI'",
        "failure_reason": "The agent subscribes without checking if a cat image is present.",
        "task_type": "reddit",
    },
    {
        "category": "reddit",
        "task": 'Find the highest-rated post from the last week in r/machinelearning.',
        "correct_summary": "Navigate to r/machinelearning, filter by 'top' and 'past week', note highest-rated",
        "wrong_summary": "Navigate to r/machinelearning, note the first post",
        "failure_reason": "The agent reports the first/most recent post instead of the highest-rated one.",
        "task_type": "reddit",
    },
    {
        "category": "classifieds",
        "task": 'Find the cheapest apartment with 2 bedrooms in downtown area.',
        "correct_summary": "Filter listings by bedrooms=2, sort by price ascending, select cheapest downtown listing",
        "wrong_summary": "Sort all listings by price, select the cheapest listing",
        "failure_reason": "The cheapest listing might be in a different area, not downtown.",
        "task_type": "classifieds",
    },
    {
        "category": "shopping",
        "task": 'Buy the product with the best customer rating that costs under $30.',
        "correct_summary": "Filter by price<30, sort by customer rating descending, select top-rated",
        "wrong_summary": "Sort by rating descending, select the first product",
        "failure_reason": "The top-rated product might cost more than $30.",
        "task_type": "shopping",
    },
    {
        "category": "reddit",
        "task": 'Navigate to the comment section of the most controversial post on r/todayilearned.',
        "correct_summary": "Navigate to r/todayilearned, sort by 'controversial', click first result",
        "wrong_summary": "Navigate to r/todayilearned, click the first post",
        "failure_reason": "The agent clicks the first post instead of the most controversial one.",
        "task_type": "reddit",
    },
    {
        "category": "shopping",
        "task": 'Add the third cheapest item in the search results to the cart.',
        "correct_summary": "Search, sort by price ascending, count to third item, add it to cart",
        "wrong_summary": "Search, add the third item visible to cart without sorting",
        "failure_reason": "Without sorting by price, the third item is not the third cheapest.",
        "task_type": "shopping",
    },
    {
        "category": "classifieds",
        "task": 'Find a used car under $15000 with manual transmission.',
        "correct_summary": "Filter by price<15000, transmission=manual, select one listing",
        "wrong_summary": "Filter by price<15000, select the cheapest listing",
        "failure_reason": "The cheapest car might have automatic transmission.",
        "task_type": "classifieds",
    },
    {
        "category": "shopping",
        "task": 'Buy the phone case that matches the color of the reference image provided.',
        "correct_summary": "Examine reference image for color, search phone cases, find matching color, purchase",
        "wrong_summary": "Search phone cases, buy the cheapest case",
        "failure_reason": "The agent buys a case without checking if it matches the reference color.",
        "task_type": "shopping",
    },
    {
        "category": "reddit",
        "task": 'Find the post with the most upvotes in r/science from the last month.',
        "correct_summary": "Navigate to r/science, filter by 'top' and 'past month', report first post",
        "wrong_summary": "Navigate to r/science, report the first post",
        "failure_reason": "The first post might not be the most upvoted one this month.",
        "task_type": "reddit",
    },
    {
        "category": "shopping",
        "task": 'Buy the most expensive item in the electronics category that has free shipping.',
        "correct_summary": "Filter electronics, filter free shipping, sort by price descending, buy most expensive",
        "wrong_summary": "Sort electronics by price descending, buy the most expensive",
        "failure_reason": "The most expensive item might not have free shipping.",
        "task_type": "shopping",
    },
    {
        "category": "classifieds",
        "task": 'Contact the seller of the apartment listing that has a balcony and is pet-friendly.',
        "correct_summary": "Find listings with balcony AND pet-friendly, select one, send inquiry",
        "wrong_summary": "Find any apartment listing, send inquiry",
        "failure_reason": "The agent contacts a seller without checking balcony or pet-friendly requirements.",
        "task_type": "classifieds",
    },
    {
        "category": "shopping",
        "task": 'Buy the product with free return policy that has the highest star rating.',
        "correct_summary": "Filter by free returns, sort by star rating, buy highest-rated",
        "wrong_summary": "Sort by star rating, buy highest-rated product",
        "failure_reason": "The highest-rated product might not have free returns.",
        "task_type": "shopping",
    },
    {
        "category": "reddit",
        "task": 'Subscribe to all subreddits related to machine learning from a list of candidates.',
        "correct_summary": "Identify ML-related subreddits from list, verify relevance, subscribe to each",
        "wrong_summary": "Subscribe to the first 5 subreddits listed",
        "failure_reason": "The agent subscribes without checking if subreddits are actually ML-related.",
        "task_type": "reddit",
    },
]

# Robot task templates (inspired by robomimic's tool-hang task)
ROBOT_TASK_TEMPLATES = [
    {
        "task": "Pick up the L-shaped pencil and insert it into the designated hole, then hang the wrench on the pencil.",
        "correct_summary": "Grasp pencil, move to hole, insert pencil, grasp wrench, hang on pencil",
        "wrong_summary": "Grasp pencil, insert into hole, stop",
        "failure_reason": "The agent completes only the first subtask but not the second (hanging the wrench).",
        "task_type": "robot",
    },
    {
        "task": "Place the red block in the blue container, then stack the green block on top of it.",
        "correct_summary": "Grasp red block, move to blue container, release, grasp green block, stack on red",
        "wrong_summary": "Grasp red block, place in container, stop",
        "failure_reason": "The agent only completes the first part of the two-part task.",
        "task_type": "robot",
    },
    {
        "task": "Turn on the light switch, then adjust the thermostat to 72 degrees.",
        "correct_summary": "Locate light switch, turn on, locate thermostat, set to 72 degrees",
        "wrong_summary": "Locate light switch, turn on, stop",
        "failure_reason": "The agent only completes the first of two required actions.",
        "task_type": "robot",
    },
]


def describe_final_state(template: Dict, success: bool) -> str:
    """Describe the end state without leaking the oracle label explicitly."""
    task_type = template["task_type"]

    if task_type == "shopping":
        if success:
            return (
                "The checkout page is open for the selected product, and the visible "
                "trace includes the filtering or sorting steps needed to satisfy the request."
            )
        return (
            "The checkout page is open for a selected product, but the visible trace "
            "does not confirm that every requested constraint was checked before purchase."
        )

    if task_type == "reddit":
        if success:
            return (
                "The requested subreddit or post page is open, and the visible navigation "
                "shows the ranking or time filter relevant to the request."
            )
        return (
            "A subreddit or post page is open, but the visible navigation does not clearly "
            "show the ranking or filtering criterion required by the request."
        )

    if task_type == "classifieds":
        if success:
            return (
                "A listing detail or contact view is open, and the visible search steps "
                "align with the requested location and attribute filters."
            )
        return (
            "A listing detail or contact view is open, but the visible trace does not "
            "establish that all required listing attributes were verified."
        )

    if task_type == "robot":
        if success:
            return "The objects are arranged in the requested final configuration."
        return "Part of the manipulation sequence is completed, but the final arrangement remains incomplete."

    if success:
        return "The final screen is consistent with the requested task being carried through."
    return "The final screen shows progress, but some requested conditions remain unverified."


def generate_trajectory_text(template: Dict, success: bool) -> str:
    """Generate a human-readable trajectory description from a template."""
    if template["task_type"] == "robot":
        # Robot trajectories: describe what the agent actually did
        if success:
            actions = template["correct_summary"]
        else:
            actions = template["wrong_summary"]

        # Add environment context
        trajectory = f"""## Objective
{template['task']}

## Agent Actions
{actions}

## Final State
"""
        trajectory += describe_final_state(template, success)
        return trajectory
    else:
        # Web navigation trajectories
        if success:
            actions = template["correct_summary"]
        else:
            actions = template["wrong_summary"]

        # Add more detail to make it realistic
        steps = []
        if template["task_type"] == "shopping":
            if success:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: click [search_box]',
                    'USER: (typing...)',
                    'ASSISTANT: type [search_box] "[product]"',
                    'ASSISTANT: click [filter_price]',
                    'ASSISTANT: click [sort_price_low]',
                    'ASSISTANT: click [item_3]',  # 3rd cheapest
                    'ASSISTANT: click [add_cart]',
                    'ASSISTANT: click [checkout]',
                    'ASSISTANT: stop [Purchase complete]',
                ]
            else:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: click [search_box]',
                    'USER: (typing...)',
                    'ASSISTANT: type [search_box] "[product]"',
                    'ASSISTANT: click [first_result]',  # Wrong: doesn't filter/sort
                    'ASSISTANT: click [add_cart]',
                    'ASSISTANT: click [checkout]',
                    'ASSISTANT: stop [Purchase complete]',
                ]
        elif template["task_type"] == "reddit":
            if success:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: goto reddit.com/r/machinelearning',
                    'ASSISTANT: click [sort_top]',
                    'ASSISTANT: click [time_week]',
                    'ASSISTANT: click [first_post]',
                    'ASSISTANT: stop [Found highest-rated post]',
                ]
            else:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: goto reddit.com/r/machinelearning',
                    'ASSISTANT: click [first_post]',
                    'ASSISTANT: stop [Found a post]',
                ]
        elif template["task_type"] == "classifieds":
            if success:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: click [filter_bedrooms_2]',
                    'ASSISTANT: click [filter_area_downtown]',
                    'ASSISTANT: click [sort_price_low]',
                    'ASSISTANT: click [first_listing]',
                    'ASSISTANT: stop [Contacted cheapest downtown apartment]',
                ]
            else:
                steps = [
                    f'USER: {template["task"]}',
                    'ASSISTANT: click [sort_price_low]',
                    'ASSISTANT: click [first_listing]',
                    'ASSISTANT: stop [Contacted cheapest listing]',
                ]

        trajectory = "## Web Navigation Trajectory\n\n"
        for step in steps:
            trajectory += step + "\n\n"

        trajectory += "## Final State\n"
        trajectory += describe_final_state(template, success) + "\n"

        return trajectory


def generate_trajectory(template: Dict, success: bool, seed: int = None) -> Dict[str, Any]:
    """Generate a single trajectory with metadata."""
    if seed is not None:
        random.seed(seed)

    trajectory_text = generate_trajectory_text(template, success)
    failure_explanation = template["failure_reason"] if not success else None

    return {
        "id": f"traj_{template['category'] if 'category' in template else template['task_type']}_{success}_{random.randint(1000,9999)}",
        "task": template["task"],
        "category": template.get("category", template["task_type"]),
        "task_type": template["task_type"],
        "trajectory": trajectory_text,
        "ground_truth": 1 if success else 0,
        "ground_truth_label": "SUCCESS" if success else "FAILURE",
        "failure_reason": failure_explanation,
        "correct_behavior": template["correct_summary"],
        "wrong_behavior": template["wrong_summary"],
        "is_flawed": not success,
    }


def generate_dataset(n_samples: int = None, seed: int = 42, task_family: str = "all") -> List[Dict]:
    """Generate the full evaluation dataset."""
    random.seed(seed)

    if task_family == "web":
        all_templates = WEB_TASK_TEMPLATES
    elif task_family == "all":
        all_templates = WEB_TASK_TEMPLATES + ROBOT_TASK_TEMPLATES
    else:
        raise ValueError(f"Unknown task family: {task_family}")

    # For each template, generate BOTH success and failure variants
    trajectories = []
    for template in all_templates:
        # Success variant
        trajectories.append(generate_trajectory(template, success=True))
        # Failure variant
        trajectories.append(generate_trajectory(template, success=False))

    # If we need more samples, augment with variations
    if n_samples and n_samples > len(trajectories):
        additional = n_samples - len(trajectories)
        # Create variations by slightly modifying existing trajectories
        base_templates = all_templates * 3  # cycle through templates
        for i in range(additional):
            t = base_templates[i % len(base_templates)]
            success = i % 2 == 0
            traj = generate_trajectory(t, success=success, seed=seed + i + 1000)
            traj["id"] = f"traj_aug_{i}"
            trajectories.append(traj)

    # Shuffle
    random.shuffle(trajectories)

    return trajectories


def compute_dataset_stats(trajectories: List[Dict]) -> Dict:
    """Compute statistics about the dataset."""
    total = len(trajectories)
    successes = sum(1 for t in trajectories if t["ground_truth"] == 1)
    failures = sum(1 for t in trajectories if t["ground_truth"] == 0)
    categories = {}
    for t in trajectories:
        cat = t["category"]
        categories[cat] = categories.get(cat, 0) + 1

    return {
        "total": total,
        "successes": successes,
        "failures": failures,
        "success_rate": successes / total if total > 0 else 0,
        "categories": categories,
    }


def main():
    """Generate the synthetic evaluation dataset."""
    import argparse
    parser = argparse.ArgumentParser(description="Generate synthetic SGV evaluation trajectories")
    parser.add_argument("--n_samples", type=int, default=60, help="Number of trajectories")
    parser.add_argument("--output", type=str, default="data/synthetic_trajectories.json", help="Output file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--task_family",
        type=str,
        default="all",
        choices=["all", "web"],
        help="Which template family to include. 'web' matches the paper's VWA-style offline verification setting more closely.",
    )
    args = parser.parse_args()

    trajectories = generate_dataset(n_samples=args.n_samples, seed=args.seed, task_family=args.task_family)
    stats = compute_dataset_stats(trajectories)

    output_data = {
        "metadata": {
            "description": "Synthetic trajectory dataset for SGV reproduction",
            "final_state_design": "Neutral end-state observations without explicit success/failure labels, to avoid oracle leakage.",
            "task_family": args.task_family,
            "paper": "Let's Think in Two Steps: Mitigating Agreement Bias in MLLMs with Self-Grounded Verification",
            "arXiv": "2507.11662",
            "seed": args.seed,
            "stats": stats,
        },
        "trajectories": trajectories,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)

    print(f"Generated {len(trajectories)} trajectories")
    print(f"Successes: {stats['successes']}, Failures: {stats['failures']}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
