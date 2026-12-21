#!/usr/bin/env bash
# spark_bg.sh NAME TIMEOUT_S CMD...  — (re)start a background process on node B, log to /tmp/pd_NAME.log.
# The kill and the launch are separate ssh sessions so `pkill -f` never matches its own shell.
set -u
source "$(dirname "$0")/cluster.sh"
name=$1; to=$2; shift 2
ssh "$NODE_B_SSH" "pkill -f -- '$name' ; true" >/dev/null 2>&1 || true
sleep 0.3
ssh "$NODE_B_SSH" "cd $NODE_B_REPO && (setsid nohup timeout $to $* > /tmp/pd_$name.log 2>&1 < /dev/null &)" < /dev/null
