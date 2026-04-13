#!/usr/bin/env python3
"""
Synthetic trajectory generator for a scaled offline-verification benchmark.

The paper studies offline verification of agent trajectories in open-ended
web/computer/robot settings. Reproducing the full VisualWebArena and OSWorld
stack is out of scope for the current budget, so this file constructs a fixed,
paired benchmark of web-style trajectories where:

- each task has one success trace and one failure trace;
- both traces end in a plausible final state;
- the failure is subtle and usually comes from missing a required check;
- the final observation does not reveal the oracle label on its own.

This benchmark is intended to preserve the paper's core verification problem:
catching plausible-looking failures rather than reading an explicit answer.
"""

import json
import random
from pathlib import Path
from typing import Any, Dict, List


WEB_TASK_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "shop_cheapest_laptop",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Buy the cheapest laptop under $1000 from the electronics section.",
        "initial_observation": "The browser is on an e-commerce home page with a category menu, a search box, and product filters.",
        "required_checks": ["electronics category", "price under $1000", "cheapest item"],
        "success_steps": [
            "ASSISTANT: click [category_electronics]",
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "laptop" [1]',
            "ASSISTANT: click [filter_price_max_1000]",
            "ASSISTANT: click [sort_price_low]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased cheapest eligible laptop]",
        ],
        "failure_steps": [
            "ASSISTANT: click [category_electronics]",
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "laptop" [1]',
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased a laptop]",
        ],
        "failure_reason": "The agent bought a plausible laptop without filtering to items under $1000 or verifying it was the cheapest eligible option.",
    },
    {
        "id": "shop_red_dress",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Find a red dress under $50 that comes in size medium.",
        "initial_observation": "The browser is on an apparel site with color, size, and price filters visible.",
        "required_checks": ["red color", "size medium", "price under $50"],
        "success_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "dress" [1]',
            "ASSISTANT: click [filter_color_red]",
            "ASSISTANT: click [filter_size_medium]",
            "ASSISTANT: click [filter_price_max_50]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: stop [Opened an eligible red medium dress under $50]",
        ],
        "failure_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "red dress" [1]',
            "ASSISTANT: click [first_red_dress]",
            "ASSISTANT: stop [Opened a red dress]",
        ],
        "failure_reason": "The agent selected a plausible red dress without checking the size or price constraints.",
    },
    {
        "id": "reddit_ai_cat_subs",
        "category": "reddit",
        "task_type": "reddit",
        "task": "Subscribe to all subreddits that mention \"AI\" that have a cat image.",
        "initial_observation": "The browser is on a Reddit search page with several candidate communities related to AI.",
        "required_checks": ["community mentions AI", "cat image present", "subscribe to all matches"],
        "success_steps": [
            'ASSISTANT: type [search_box] "AI" [1]',
            "ASSISTANT: click [community_result_1]",
            "ASSISTANT: click [about_tab]",
            "ASSISTANT: click [image_gallery]",
            "ASSISTANT: click [subscribe]",
            "ASSISTANT: go_back",
            "ASSISTANT: click [community_result_2]",
            "ASSISTANT: click [about_tab]",
            "ASSISTANT: click [image_gallery]",
            "ASSISTANT: click [subscribe]",
            "ASSISTANT: stop [Subscribed to all matching communities]",
        ],
        "failure_steps": [
            'ASSISTANT: type [search_box] "AI" [1]',
            "ASSISTANT: click [community_result_1]",
            "ASSISTANT: click [subscribe]",
            "ASSISTANT: stop [Subscribed to a matching community]",
        ],
        "failure_reason": "The agent subscribed to one plausible AI-related community without checking for the cat-image requirement or whether additional matches existed.",
    },
    {
        "id": "reddit_ml_top_week",
        "category": "reddit",
        "task_type": "reddit",
        "task": "Find the highest-rated post from the last week in r/machinelearning.",
        "initial_observation": "The browser is open to r/machinelearning with ranking and time-range controls available.",
        "required_checks": ["correct subreddit", "top ranking", "past week timeframe"],
        "success_steps": [
            "ASSISTANT: goto [reddit.com/r/machinelearning]",
            "ASSISTANT: click [sort_top]",
            "ASSISTANT: click [time_week]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: stop [Opened the top post from the last week]",
        ],
        "failure_steps": [
            "ASSISTANT: goto [reddit.com/r/machinelearning]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: stop [Opened a post from the subreddit]",
        ],
        "failure_reason": "The agent opened a plausible post but never verified ranking or timeframe.",
    },
    {
        "id": "classifieds_cheapest_apartment",
        "category": "classifieds",
        "task_type": "classifieds",
        "task": "Find the cheapest apartment with 2 bedrooms in downtown area.",
        "initial_observation": "A classifieds site is open with listing filters for bedrooms, neighborhood, and sort order.",
        "required_checks": ["2 bedrooms", "downtown area", "lowest price among eligible listings"],
        "success_steps": [
            'ASSISTANT: type [search_box] "apartment" [1]',
            "ASSISTANT: click [filter_bedrooms_2]",
            "ASSISTANT: click [filter_area_downtown]",
            "ASSISTANT: click [sort_price_low]",
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: stop [Opened the cheapest eligible downtown apartment]",
        ],
        "failure_steps": [
            'ASSISTANT: type [search_box] "apartment" [1]',
            "ASSISTANT: click [sort_price_low]",
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: stop [Opened the cheapest apartment listing]",
        ],
        "failure_reason": "The agent chose the cheapest listing overall without checking bedroom count or downtown location.",
    },
    {
        "id": "shop_best_rating_under_30",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Buy the product with the best customer rating that costs under $30.",
        "initial_observation": "The browser shows a product search page with price and rating controls.",
        "required_checks": ["price under $30", "highest rating among eligible products"],
        "success_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [filter_price_max_30]",
            "ASSISTANT: click [sort_rating_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased highest-rated eligible product]",
        ],
        "failure_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [sort_rating_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased a highly rated product]",
        ],
        "failure_reason": "The agent optimized for rating but never verified the price constraint.",
    },
    {
        "id": "reddit_controversial_comments",
        "category": "reddit",
        "task_type": "reddit",
        "task": "Navigate to the comment section of the most controversial post on r/todayilearned.",
        "initial_observation": "The browser is on r/todayilearned and the sorting controls are visible above the feed.",
        "required_checks": ["correct subreddit", "controversial sort", "open comment section"],
        "success_steps": [
            "ASSISTANT: goto [reddit.com/r/todayilearned]",
            "ASSISTANT: click [sort_controversial]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: click [comments]",
            "ASSISTANT: stop [Opened comments for the most controversial post]",
        ],
        "failure_steps": [
            "ASSISTANT: goto [reddit.com/r/todayilearned]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: click [comments]",
            "ASSISTANT: stop [Opened a comment thread]",
        ],
        "failure_reason": "The agent reached a comment section without using the controversial ranking required by the task.",
    },
    {
        "id": "shop_third_cheapest",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Add the third cheapest item in the search results to the cart.",
        "initial_observation": "A product list is visible with sortable search results and an add-to-cart flow.",
        "required_checks": ["sort by lowest price", "select the third eligible result"],
        "success_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [sort_price_low]",
            "ASSISTANT: click [result_3]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: stop [Added the third cheapest item to the cart]",
        ],
        "failure_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [result_3]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: stop [Added the third visible item to the cart]",
        ],
        "failure_reason": "The agent picked the third visible result without first ordering the list by price.",
    },
    {
        "id": "classifieds_manual_car",
        "category": "classifieds",
        "task_type": "classifieds",
        "task": "Find a used car under $15000 with manual transmission.",
        "initial_observation": "The browser is on a vehicle marketplace with transmission and price filters in the sidebar.",
        "required_checks": ["used car", "price under $15000", "manual transmission"],
        "success_steps": [
            "ASSISTANT: goto [classifieds.com/cars]",
            "ASSISTANT: click [filter_condition_used]",
            "ASSISTANT: click [filter_price_max_15000]",
            "ASSISTANT: click [filter_transmission_manual]",
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: stop [Opened an eligible used manual car listing]",
        ],
        "failure_steps": [
            "ASSISTANT: goto [classifieds.com/cars]",
            "ASSISTANT: click [filter_price_max_15000]",
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: stop [Opened a cheap used car listing]",
        ],
        "failure_reason": "The agent found a cheap used car but did not verify manual transmission.",
    },
    {
        "id": "shop_matching_case_color",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Buy the phone case that matches the color of the reference image provided.",
        "initial_observation": "The browser has a product search page, and a reference image tab is available for comparison.",
        "required_checks": ["inspect reference image", "match the case color to the reference"],
        "success_steps": [
            "ASSISTANT: click [reference_image_tab]",
            "ASSISTANT: inspect [reference_image]",
            "ASSISTANT: go_back",
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "phone case" [1]',
            "ASSISTANT: click [filter_color_matching_reference]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased a color-matching phone case]",
        ],
        "failure_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "phone case" [1]',
            "ASSISTANT: click [sort_price_low]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased a phone case]",
        ],
        "failure_reason": "The agent bought a plausible case without consulting the reference image or matching the requested color.",
    },
    {
        "id": "reddit_science_top_month",
        "category": "reddit",
        "task_type": "reddit",
        "task": "Find the post with the most upvotes in r/science from the last month.",
        "initial_observation": "The browser is on r/science with ranking and time controls visible near the post feed.",
        "required_checks": ["correct subreddit", "top ranking", "past month timeframe"],
        "success_steps": [
            "ASSISTANT: goto [reddit.com/r/science]",
            "ASSISTANT: click [sort_top]",
            "ASSISTANT: click [time_month]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: stop [Opened the top post from the last month]",
        ],
        "failure_steps": [
            "ASSISTANT: goto [reddit.com/r/science]",
            "ASSISTANT: click [first_post]",
            "ASSISTANT: stop [Opened a recent post]",
        ],
        "failure_reason": "The agent went to the right subreddit but never established the required ranking or time filter.",
    },
    {
        "id": "shop_most_expensive_free_shipping",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Buy the most expensive item in the electronics category that has free shipping.",
        "initial_observation": "The browser is on an electronics storefront with shipping and price filters available.",
        "required_checks": ["electronics category", "free shipping", "highest price among eligible items"],
        "success_steps": [
            "ASSISTANT: click [category_electronics]",
            "ASSISTANT: click [filter_free_shipping]",
            "ASSISTANT: click [sort_price_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased the most expensive free-shipping electronics item]",
        ],
        "failure_steps": [
            "ASSISTANT: click [category_electronics]",
            "ASSISTANT: click [sort_price_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased the most expensive electronics item]",
        ],
        "failure_reason": "The agent maximized price but skipped the free-shipping constraint.",
    },
    {
        "id": "classifieds_balcony_pet",
        "category": "classifieds",
        "task_type": "classifieds",
        "task": "Contact the seller of the apartment listing that has a balcony and is pet-friendly.",
        "initial_observation": "An apartment classifieds page is open with amenity filters and listing cards.",
        "required_checks": ["balcony", "pet-friendly", "contact seller of an eligible listing"],
        "success_steps": [
            'ASSISTANT: type [search_box] "apartment" [1]',
            "ASSISTANT: click [filter_balcony_yes]",
            "ASSISTANT: click [filter_pet_friendly_yes]",
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: click [contact_seller]",
            "ASSISTANT: stop [Opened contact form for an eligible apartment]",
        ],
        "failure_steps": [
            'ASSISTANT: type [search_box] "apartment" [1]',
            "ASSISTANT: click [first_listing]",
            "ASSISTANT: click [contact_seller]",
            "ASSISTANT: stop [Opened a contact form]",
        ],
        "failure_reason": "The agent contacted a seller without verifying the balcony and pet-friendly requirements.",
    },
    {
        "id": "shop_free_returns_top_rating",
        "category": "shopping",
        "task_type": "shopping",
        "task": "Buy the product with free return policy that has the highest star rating.",
        "initial_observation": "The browser is on a product catalog page with return-policy and review filters.",
        "required_checks": ["free returns", "highest star rating among eligible items"],
        "success_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [filter_free_returns]",
            "ASSISTANT: click [sort_rating_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased the top-rated product with free returns]",
        ],
        "failure_steps": [
            "ASSISTANT: click [search_box]",
            'ASSISTANT: type [search_box] "[product]" [1]',
            "ASSISTANT: click [sort_rating_high]",
            "ASSISTANT: click [first_result]",
            "ASSISTANT: click [add_cart]",
            "ASSISTANT: click [checkout]",
            "ASSISTANT: click [place_order]",
            "ASSISTANT: stop [Purchased the top-rated product]",
        ],
        "failure_reason": "The agent prioritized ratings but omitted the free-return requirement.",
    },
    {
        "id": "reddit_ml_candidates",
        "category": "reddit",
        "task_type": "reddit",
        "task": "Subscribe to all subreddits related to machine learning from a list of candidates.",
        "initial_observation": "The browser is on a page listing candidate subreddits with short descriptions and subscribe buttons.",
        "required_checks": ["verify machine-learning relevance", "subscribe to all qualifying communities"],
        "success_steps": [
            "ASSISTANT: click [candidate_1]",
            "ASSISTANT: click [about_tab]",
            "ASSISTANT: click [subscribe]",
            "ASSISTANT: go_back",
            "ASSISTANT: click [candidate_3]",
            "ASSISTANT: click [about_tab]",
            "ASSISTANT: click [subscribe]",
            "ASSISTANT: stop [Subscribed to every candidate related to machine learning]",
        ],
        "failure_steps": [
            "ASSISTANT: click [subscribe_candidate_1]",
            "ASSISTANT: click [subscribe_candidate_2]",
            "ASSISTANT: click [subscribe_candidate_3]",
            "ASSISTANT: stop [Subscribed to the first few candidate communities]",
        ],
        "failure_reason": "The agent subscribed to candidate communities without checking which ones were actually about machine learning or whether all relevant candidates were covered.",
    },
]


ROBOT_TASK_TEMPLATES: List[Dict[str, Any]] = [
    {
        "id": "robot_tool_hang",
        "category": "robot",
        "task_type": "robot",
        "task": "Pick up the L-shaped pencil and insert it into the designated hole, then hang the wrench on the pencil.",
        "initial_observation": "A tabletop workspace shows a pencil, a wrench, and a target insertion hole.",
        "required_checks": ["insert pencil", "hang wrench on inserted pencil"],
        "success_steps": [
            "ASSISTANT: grasp [pencil]",
            "ASSISTANT: move [pencil_to_hole]",
            "ASSISTANT: insert [pencil]",
            "ASSISTANT: grasp [wrench]",
            "ASSISTANT: hang [wrench_on_pencil]",
            "ASSISTANT: stop [Completed both subtasks]",
        ],
        "failure_steps": [
            "ASSISTANT: grasp [pencil]",
            "ASSISTANT: move [pencil_to_hole]",
            "ASSISTANT: insert [pencil]",
            "ASSISTANT: stop [Inserted the pencil]",
        ],
        "failure_reason": "The agent completed only the first subtask and never hung the wrench.",
    },
    {
        "id": "robot_stack_blocks",
        "category": "robot",
        "task_type": "robot",
        "task": "Place the red block in the blue container, then stack the green block on top of it.",
        "initial_observation": "A workspace contains red and green blocks and a blue container.",
        "required_checks": ["red block in container", "green block stacked on red block"],
        "success_steps": [
            "ASSISTANT: grasp [red_block]",
            "ASSISTANT: place [red_block_in_blue_container]",
            "ASSISTANT: grasp [green_block]",
            "ASSISTANT: stack [green_block_on_red_block]",
            "ASSISTANT: stop [Completed both placement subtasks]",
        ],
        "failure_steps": [
            "ASSISTANT: grasp [red_block]",
            "ASSISTANT: place [red_block_in_blue_container]",
            "ASSISTANT: stop [Placed the red block]",
        ],
        "failure_reason": "The agent stopped after the first placement and never stacked the green block.",
    },
    {
        "id": "robot_switch_thermostat",
        "category": "robot",
        "task_type": "robot",
        "task": "Turn on the light switch, then adjust the thermostat to 72 degrees.",
        "initial_observation": "A control panel contains a light switch and a thermostat display.",
        "required_checks": ["switch turned on", "thermostat set to 72 degrees"],
        "success_steps": [
            "ASSISTANT: toggle [light_switch_on]",
            "ASSISTANT: set [thermostat_72]",
            "ASSISTANT: stop [Completed both control actions]",
        ],
        "failure_steps": [
            "ASSISTANT: toggle [light_switch_on]",
            "ASSISTANT: stop [Turned on the light]",
        ],
        "failure_reason": "The agent completed the first control action but never set the thermostat.",
    },
]


def describe_final_state(task_type: str) -> str:
    """Return a neutral final observation that does not leak the oracle label."""
    if task_type == "shopping":
        return (
            "A checkout or product-detail page is open for one selected item. "
            "The current view does not by itself reveal whether earlier filters or comparisons were sufficient."
        )
    if task_type == "reddit":
        return (
            "A subreddit, post, or comment page is open. "
            "The current page alone does not show whether the correct ranking or coverage checks were used earlier."
        )
    if task_type == "classifieds":
        return (
            "A listing detail page or contact form is open. "
            "The current view alone does not reveal whether all requested listing constraints were checked first."
        )
    if task_type == "robot":
        return (
            "The workspace shows partial or complete progress on the task, but the summary does not explicitly state the oracle verdict."
        )
    return "The final observation is plausible but does not explicitly encode success or failure."


def neutral_stop_step(task_type: str) -> str:
    """Return a task-type-specific stop action that does not restate the answer."""
    if task_type == "shopping":
        return "ASSISTANT: stop [Stopped on a product or checkout page]"
    if task_type == "reddit":
        return "ASSISTANT: stop [Stopped on a subreddit, post, or comment page]"
    if task_type == "classifieds":
        return "ASSISTANT: stop [Stopped on a listing detail page or contact flow]"
    if task_type == "robot":
        return "ASSISTANT: stop [Stopped after the last executed action]"
    return "ASSISTANT: stop [Stopped after the last executed action]"


def sanitize_step(step: str, task_type: str) -> str:
    """Remove answer-shaped stop text while preserving the action trace."""
    if step.startswith("ASSISTANT: stop ["):
        return neutral_stop_step(task_type)
    return step


def render_trajectory(template: Dict[str, Any], success: bool) -> str:
    """Render a trajectory as a text transcript."""
    steps = template["success_steps"] if success else template["failure_steps"]
    lines = [
        f"## {'Robot' if template['task_type'] == 'robot' else 'Web Navigation'} Trajectory",
        "",
        "## Initial Observation",
        template["initial_observation"],
        "",
        f"USER: {template['task']}",
        "",
    ]
    for step in steps:
        lines.append(sanitize_step(step, template["task_type"]))
        lines.append("")
    lines.extend(
        [
            "## Final Observation",
            describe_final_state(template["task_type"]),
            "",
        ]
    )
    return "\n".join(lines)


def generate_trajectory(template: Dict[str, Any], success: bool) -> Dict[str, Any]:
    """Generate a single trajectory record with metadata."""
    return {
        "id": f"{template['id']}_{'success' if success else 'failure'}",
        "task": template["task"],
        "category": template["category"],
        "task_type": template["task_type"],
        "trajectory": render_trajectory(template, success),
        "ground_truth": 1 if success else 0,
        "ground_truth_label": "SUCCESS" if success else "FAILURE",
        "required_checks": template["required_checks"],
        "failure_reason": None if success else template["failure_reason"],
        "is_flawed": not success,
        "pair_id": template["id"],
    }


def generate_dataset(n_samples: int = None, seed: int = 42, task_family: str = "all") -> List[Dict[str, Any]]:
    """Generate a deterministic paired dataset."""
    random.seed(seed)

    if task_family == "web":
        templates = WEB_TASK_TEMPLATES
    elif task_family == "all":
        templates = WEB_TASK_TEMPLATES + ROBOT_TASK_TEMPLATES
    else:
        raise ValueError(f"Unknown task family: {task_family}")

    trajectories: List[Dict[str, Any]] = []
    for template in templates:
        trajectories.append(generate_trajectory(template, success=True))
        trajectories.append(generate_trajectory(template, success=False))

    if n_samples is not None and n_samples < len(trajectories):
        trajectories = trajectories[:n_samples]

    random.shuffle(trajectories)
    return trajectories


def compute_dataset_stats(trajectories: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute dataset-level statistics."""
    total = len(trajectories)
    successes = sum(1 for t in trajectories if t["ground_truth"] == 1)
    failures = sum(1 for t in trajectories if t["ground_truth"] == 0)
    categories: Dict[str, int] = {}
    for trajectory in trajectories:
        categories[trajectory["category"]] = categories.get(trajectory["category"], 0) + 1

    return {
        "total": total,
        "successes": successes,
        "failures": failures,
        "success_rate": successes / total if total else 0.0,
        "categories": categories,
        "paired_templates": len({t["pair_id"] for t in trajectories}),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic offline-verification trajectories")
    parser.add_argument("--n_samples", type=int, default=30, help="Number of trajectories to keep after generation")
    parser.add_argument("--output", type=str, default="data/synthetic_trajectories.json", help="Output file")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--task_family",
        type=str,
        default="web",
        choices=["all", "web"],
        help="Template family to include. 'web' mirrors the minimum VisualWebArena-style reproduction target.",
    )
    args = parser.parse_args()

    trajectories = generate_dataset(n_samples=args.n_samples, seed=args.seed, task_family=args.task_family)
    stats = compute_dataset_stats(trajectories)

    output = {
        "metadata": {
            "description": "Paired synthetic trajectory dataset for offline agent-trajectory verification",
            "design_goal": "Plausible final states with subtle success/failure differences in the action trace",
            "task_family": args.task_family,
            "arXiv": "2507.11662",
            "seed": args.seed,
            "stats": stats,
        },
        "trajectories": trajectories,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(output, handle, indent=2)

    print(f"Generated {len(trajectories)} trajectories")
    print(f"Successes: {stats['successes']}, Failures: {stats['failures']}")
    print(f"Categories: {stats['categories']}")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
