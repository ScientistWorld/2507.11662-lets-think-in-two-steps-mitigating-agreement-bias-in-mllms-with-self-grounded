#!/bin/bash
set -euo pipefail

cd /home/user

echo "=== Train/test evaluation scoring run ==="
date -u

bash /home/user/scripts/evaluate_train.sh
bash /home/user/scripts/evaluate_test.sh
