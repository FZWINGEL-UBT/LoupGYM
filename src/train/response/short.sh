#!/usr/bin/env bash
set -euo pipefail
bin=${1:-short}
source <(sed '/^cp bridge.cuh schedule.cuh/a python3 partition.py "$work"' build.sh) "$bin"
sha256sum partition.py short.sh >> "$bin.sha256"
