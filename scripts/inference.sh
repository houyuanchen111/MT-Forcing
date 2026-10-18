#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo "Usage: bash scripts/inference.sh CONFIG.yaml REQUEST.json [KEY=VALUE ...]" >&2
    exit 2
fi
config_path=$1
request_path=$2
shift 2
exec "${PYTHON:-python}" -m inference.run --config "$config_path" --request "$request_path" "$@"
