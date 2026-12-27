#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python -u train.py --data-dir data --output-dir outputs --threads 4 "$@"
