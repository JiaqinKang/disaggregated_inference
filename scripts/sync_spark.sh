#!/usr/bin/env bash
# Mirror the source tree to node B (code only; results/ and build/ stay per-node).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/cluster.sh
ssh "$NODE_B_SSH" "mkdir -p $NODE_B_REPO"
rsync -a --delete --exclude build/ --exclude third_party/ --exclude results/ --exclude .git/ --exclude __pycache__/ \
  --exclude logs/ --exclude weights/ --exclude /model ./ "$NODE_B_SSH:$NODE_B_REPO/"
