#!/usr/bin/env bash
# Recreate third_party/ without root (x86_64 prefill node, Ubuntu 24.04):
#   third_party/sysroot : RDMA headers + perftest, *downloaded and unpacked*, not installed (the Makefile
#                         compiles against sysroot/usr/include and links the system libibverbs.so.1)
#   third_party/data    : WikiText-2 raw test split (source of results/prompts/prompts.json), sha256-checked
# With sudo you can instead `apt install libibverbs-dev librdmacm-dev ibverbs-utils perftest` and skip the sysroot.
# The Spark (aarch64) needs no sysroot: it builds against the system libibverbs (see Makefile).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party/sysroot third_party/data
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$tmp" && apt-get download libibverbs-dev librdmacm-dev perftest ibverbs-utils librdmacm1t64)
for d in "$tmp"/*.deb; do dpkg -x "$d" third_party/sysroot; done
ls "$tmp"/*.deb | xargs -n1 basename > third_party/sysroot/PACKAGES

URL=https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet
SHA=5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91
curl -fsSL "$URL" -o third_party/data/wikitext2_test.parquet
echo "$SHA  third_party/data/wikitext2_test.parquet" | sha256sum -c -
echo "third_party ready"
