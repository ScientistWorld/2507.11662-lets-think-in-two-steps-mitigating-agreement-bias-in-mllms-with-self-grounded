# fmt:off
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[5]

task_list_vwa = ""
task_list_osw = ""
task_list_agrb_vwa = str(WORKSPACE_ROOT / "data" / "agrb_vwa_subset" / "task_list.txt")

models_fp = [
    "qwen2.5-vl-3b-local-sgv-prior-a",
    "qwen2.5-vl-3b-local-sgv-prior-b",
    "qwen2.5-vl-3b-local-sgv-prior-c",
]
model_v = "qwen2.5-vl-3b-local-zero-random"

ann_v = ""
ann_k = ""

batch_mode = True
max_batch_runners = 1
sequential_min_fire_batch = 1
max_api_keys = 1

overwrite = False
dump_html = False

traj_data_agrb = [{"agent_id": "agrb_qwen2.5-vl-subset"}]

CASES = [
    {
        "2p": {
            "eval_criterias": ["tri"],
            "sys_prompts": ["base"],
            "cot_parts": ["basic_cot"],
            "rules": ["rule_2p_k"],
            "trace_infos": [{"type": "actions", "idxs": []}],
            "img_ann_types": ["som"],
            "k_configs": [[
                {
                    "k_prompt_id": "k_2p_expert",
                    "fp_model": models_fp[0],
                    "img_ann_types": "",
                    "additional_config": {"caption_input_images": False},
                },
                {
                    "k_prompt_id": "k_2p_expert",
                    "fp_model": models_fp[1],
                    "img_ann_types": "",
                    "additional_config": {"caption_input_images": False},
                },
                {
                    "k_prompt_id": "k_2p_expert",
                    "fp_model": models_fp[2],
                    "img_ann_types": "",
                    "additional_config": {"caption_input_images": False},
                },
            ]],
            "trajectories_data": traj_data_agrb,
            "additional_config": {"caption_input_images": False, "multimodel_k": True},
        }
    },
]
