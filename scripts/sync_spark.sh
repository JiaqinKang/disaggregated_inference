#!/usr/bin/env bash
# Mirror the source tree to the Spark (code only; results/ and build/ stay per-node).
set -euo pipefail
cd "$(dirname "$0")/.."
SPARK=${SPARK:-spark}
rsync -a --delete --exclude build/ --exclude third_party/ --exclude results/ --exclude .git/ --exclude __pycache__/ \
  --exclude logs/ --exclude weights/ --exclude /model ./ "$SPARK:~/disaggregated_Inf/"
