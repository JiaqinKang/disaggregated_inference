# Sourced by the other scripts: loads config/cluster.env (environment variables of the same name win)
# and defines on_b, which runs a command on node B inside its repo checkout.
_CLUSTER_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
while IFS='=' read -r _k _v; do
  _k="${_k// /}"; [[ -z "$_k" || "$_k" == \#* ]] && continue
  _v="${_v%%#*}"; _v="${_v%"${_v##*[![:space:]]}"}"; _v="${_v%\"}"; _v="${_v#\"}"; _v="${_v%\'}"; _v="${_v#\'}"
  if [ -z "${!_k:-}" ]; then export "$_k=$_v"; fi   # an already-set variable wins
done < "$_CLUSTER_ROOT/config/cluster.env"
unset _k _v
expand_home() { local p="$1"; echo "${p/#\~/$HOME}"; }
on_b() { ssh "$NODE_B_SSH" "cd $NODE_B_REPO && $*"; }
# Python of the vllm035 env: A_VLLM_PY runs on node A; B_VLLM_PY is expanded on node B (use it inside on_b "...").
A_VLLM_PY="$(expand_home "$NODE_A_VLLM035_BIN")/python"
B_VLLM_PY="$NODE_B_VLLM035_BIN/python"
