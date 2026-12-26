#!/bin/bash
# Reference solution: installs the program at /app/read_chip.py.
set -euo pipefail
APP_DIR="${APP_DIR:-/app}"
cp "$(dirname "$0")/read_chip.py" "$APP_DIR/read_chip.py"
