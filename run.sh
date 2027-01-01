#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  start) shift; exec python3 -B -m api.start_keye "$@" ;;
  keye-chat|gemma-chat) shift; exec python3 -m api.keye_chat "$@" ;;
  prepare) python3 src/prepare.py; python3 -m unittest discover -s tests -v ;;
  candidate-train) shift; exec python3 training/gemma4_candidate.py "$@" ;;
  *) echo "Usage: $0 {start [--profile full-q4|full-q5] [--install]|keye-chat|gemma-chat|prepare|candidate-train [options]}. Historical non-Gemma commands are retired." >&2; exit 2 ;;
esac
