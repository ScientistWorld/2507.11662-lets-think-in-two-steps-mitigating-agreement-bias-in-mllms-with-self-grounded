import os
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[4]

# The gym's bundle runner (method/bundle_runner.py) points these at a per-run work
# directory and at a label-free trajectory list built from the input bundle.
results_dir_base = os.environ.get("SGV_RESULTS_DIR", "offline_experiments/results")
out_dir_template = f"{results_dir_base}/{{env}}/{{agent_id}}/{{model_name}}/{{full_config_name}}/{{domain}}"

all_env_configs = {
    "vwa": {
        "domains": ["classifieds", "shopping", "reddit"],
        # Label-free list of the trajectories in the current input bundle (columns:
        # task_id, domain, traj_source_path), written by method/bundle_runner.py. The
        # upstream gold-score CSVs (gemini-2.5-30s / -60s) are not shipped.
        "trajectories_data": [
            {"agent_id": "bundle", "source_file_list": os.environ.get("SGV_BUNDLE_CSV", "")},
        ],
    },
    "osw": {
        "domains": [
            "chrome",
            "gimp",
            "libreoffice_calc",
            "libreoffice_impress",
            "libreoffice_writer",
            "multi_apps",
            "os",
            "thunderbird",
            "vlc",
            "vs_code",
        ],
        "trajectories_data": [
            {"agent_id": "uitars_50s_apr25", "source_file_list": ""},
        ],
    },
    "agrb_vwa": {
        "domains": ["classifieds", "shopping", "reddit"],
        # Label-free list of the trajectories in the current input bundle
        # (columns: task_id, domain, traj_source_path). The gold-label CSVs that the
        # upstream code read from offline_experiments/gold_scores/ are not shipped.
        "trajectories_data": [
            {"agent_id": "bundle", "source_file_list": os.environ.get("SGV_BUNDLE_CSV", "")},
        ],
    },
    "agrb_wa": {
        "domains": ["classifieds", "shopping", "gitlab", "shopping_admin", "map"],
        "trajectories_data": [],
    },
}
DOMAINS = [
    "shopping",
    "classifieds",
    "reddit",
    "chrome",
    "gimp",
    "libreoffice_calc",
    "libreoffice_impress",
    "libreoffice_writer",
    "multi_apps",
    "os",
    "thunderbird",
    "vlc",
    "vs_code",
]
VWA_DOCKER_INSTANCE_ID = 90
