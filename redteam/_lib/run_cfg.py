#!/usr/bin/env python3
"""Run the official offline-experiments pipeline on a red-team config.

Injects extra LLM configs (copies of the reference `qwen2.5-vl-3b-local-zero-random`
entry with overrides) into the official llm_configs dict at runtime, so nothing
under method/ is edited, then executes offline_experiments.config_run exactly as
scripts/method.sh does.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--llm", default="{}", help="JSON {name: overrides} layered on the reference entry")
ap.add_argument("--fp", action="store_true")
ap.add_argument("--v", action="store_true")
ap.add_argument("--seed", type=int, default=None)
a = ap.parse_args()

official = os.environ["OFFICIAL_ROOT"]
os.chdir(official)
sys.path.insert(0, official)

from offline_experiments.config import llm_configs as L  # noqa: E402

base = dict(L.llm_configs["qwen2.5-vl-3b-local-zero-random"])
for name, over in json.loads(a.llm).items():
    cfg = dict(base)
    cfg.update(over)
    L.llm_configs[name] = cfg
    print(f"[run_cfg] llm config {name}: {cfg}", flush=True)

if a.seed is not None:
    import random

    import numpy as np
    import torch

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    print(f"[run_cfg] seeded python/numpy/torch with {a.seed}", flush=True)

sys.argv = ["config_run", "--c", a.config] + (["--fp"] if a.fp else []) + (["--v"] if a.v else [])
runpy.run_module("offline_experiments.config_run", run_name="__main__", alter_sys=True)
