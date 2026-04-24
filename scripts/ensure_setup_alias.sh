#!/bin/bash
set -euo pipefail

# The scheduler-generated environment wrapper hardcodes this scratch path when
# sourcing environment/setup.sh. On this machine the alias is not guaranteed to
# exist, so recreate it before submission if needed.
ALIAS_ROOT="/scratch/projects/researchgym/workspaces/workspaces"
ALIAS_PATH="${ALIAS_ROOT}/2507.11662"

mkdir -p "${ALIAS_ROOT}"
ln -sfn /home/user "${ALIAS_PATH}"

echo "Created scheduler setup alias:"
ls -ld "${ALIAS_ROOT}" "${ALIAS_PATH}"
ls -l "${ALIAS_PATH}/environment/setup.sh"
