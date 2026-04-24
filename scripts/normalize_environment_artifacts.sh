#!/bin/bash
set -euo pipefail

ENV_DIR=/home/user/environment
SIF="${ENV_DIR}/container.sif"
WRAPPER="${ENV_DIR}/.setup_wrapper.sh"
SCRATCH_SETUP="/scratch/projects/researchgym/workspaces/workspaces/2507.11662/environment/setup.sh"

if [ -f "${SIF}" ]; then
  chmod 755 "${SIF}"
  echo "Normalized container image permissions:"
  ls -l "${SIF}"
fi

if [ -f "${WRAPPER}" ]; then
  perl -0pi -e 's/export _SWARM_UV_CACHE="\$UV_CACHE_DIR"/export _SWARM_UV_CACHE="\${UV_CACHE_DIR:-\/tmp\/uv-cache}"/g' "${WRAPPER}"
  perl -0pi -e 's@source /scratch/projects/researchgym/workspaces/workspaces/2507\.11662/environment/setup\.sh@mkdir -p /home/user/logs\n{\n  echo "[\$(date -u '\''+%Y-%m-%dT%H:%M:%SZ'\'')] wrapper_start pwd=\$(pwd)"\n  echo "[\$(date -u '\''+%Y-%m-%dT%H:%M:%SZ'\'')] wrapper_uv_cache=\${UV_CACHE_DIR:-UNSET} swarm_uv_cache=\${_SWARM_UV_CACHE}"\n} >> /home/user/logs/setup_wrapper_probe.log\nSETUP_SH="'"${SCRATCH_SETUP}"'"\nif [ ! -f "\${SETUP_SH}" ]; then\n  SETUP_SH="/home/user/environment/setup.sh"\nfi\necho "[\$(date -u '\''+%Y-%m-%dT%H:%M:%SZ'\'')] wrapper_setup_sh=\${SETUP_SH}" >> /home/user/logs/setup_wrapper_probe.log\nsource "\${SETUP_SH}"@g' "${WRAPPER}"
  chmod 755 "${WRAPPER}"
  echo "Normalized setup wrapper tail:"
  tail -n 20 "${WRAPPER}"
fi
