#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
image=assistant-finetune:local
run() {
  local network="$1"; shift
  docker run --rm --network="$network" --cpus=4 --memory=6g --pids-limit=256 \
    --security-opt=no-new-privileges --cap-drop=ALL \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/tmp/hf \
    -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
    -v "$PWD:/work" -w /work "$image" "$@"
}
case "${1:-}" in
  build) python3 src/fetch_torch.py; docker build -t "$image" . ;;
  prepare) python3 src/prepare.py; python3 -m unittest discover -s tests -v ;;
  download) python3 src/fetch.py ;;
  train) run none python src/train.py --epochs "${2:-2}" ;;
  evaluate) run none python src/evaluate.py ;;
  golden) run none python src/evaluate.py --golden ;;
  baselines) run none python src/baselines.py --epochs "${2:-15}" ;;
  benchmark) run none python src/benchmark.py ;;
  dpo-train) run none python src/train_dpo.py --epochs "${2:-1}" ;;
  dpo-evaluate) run none python src/evaluate_dpo.py ;;
  generation-sweep) run none python src/generation_sweep.py ;;
  diagnose-multilingual) run none python src/diagnose_multilingual.py ;;
  dpo-v2-train) run none python src/train_dpo.py --variant v2 ;;
  dpo-v2-evaluate) run none python src/evaluate_dpo.py --variant v2 ;;
  coder-train) run none python src/coder.py train --epochs "${2:-1}" ;;
  coder-evaluate) run none python src/coder.py evaluate ;;
  coder-repair) run none python src/coder.py repair ;;
  start) shift; exec python3 -B -m api.start_keye "$@" ;;
  keye-chat|gemma-chat) shift; exec python3 -m api.keye_chat "$@" ;;
  legacy-keye-gpu) shift; exec python3 src/keye_gpu.py pilot "$@" ;;
  legacy-keye-chat) shift; exec python3 src/keye_gpu.py chat "$@" ;;
  serve) echo "Use ./run.sh start for the full fine-tuned local Gemma assistant." >&2; exit 2 ;;
  legacy-serve)
    : "${ASSISTANT_API_KEY:?Set ASSISTANT_API_KEY first}"
    docker run --rm --network bridge --cpus=4 --memory=6g --pids-limit=256 \
      --security-opt=no-new-privileges --cap-drop=ALL --user "$(id -u):$(id -g)" \
      -e ASSISTANT_API_KEY -e ASSISTANT_WEB_SEARCH -e WEB_SEARCH_PROVIDER -e SEARXNG_BASE_URL -e ASSISTANT_DOCKER_LOCAL_ONLY=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_DISABLE_TELEMETRY=1 \
      -p 127.0.0.1:8089:8089 \
      -v "$PWD/src:/work/src:ro" \
      -v "$PWD/artifacts/base:/work/artifacts/base:ro" \
      -v "$PWD/artifacts/adapter:/work/artifacts/adapter:ro" \
      -v "$PWD/reports/base-model.json:/work/reports/base-model.json:ro" \
      -v "$PWD/reports/training.json:/work/reports/training.json:ro" \
      -w /work "$image" python src/api.py --host 0.0.0.0
    ;;
  interactive|chat) echo "Use ./run.sh start for the full fine-tuned Gemma browser assistant; legacy experiments are opt-in." >&2; exit 2 ;;
  legacy-interactive)
    shift
    # The explicitly selected Ollama mode runs on the host because its only
    # endpoint is host loopback. Other models retain offline Docker isolation.
    # Honor the last explicit model selection without interpreting title text
    # as a model flag. Python validates the complete unchanged argument list.
    cli_argc=$#
    cli_args=("$@")
    cli_model=auto
    while [ "$#" -gt 0 ]; do
      case "$1" in
        --model) [ "$#" -ge 2 ] || break; cli_model="$2"; shift 2 ;;
        --model=*) cli_model="${1#--model=}"; shift ;;
        --title) [ "$#" -ge 2 ] || break; shift 2 ;;
        --title=*) shift ;;
        --skill) [ "$#" -ge 2 ] || break; shift 2 ;;
        --skill=*) shift ;;
        *) shift ;;
      esac
    done
    if [ "$cli_argc" -gt 0 ]; then set -- "${cli_args[@]}"; else set --; fi
    if [ "$cli_model" = "qwen3-4b" ]; then
      exec python3 src/interactive.py "$@"
    fi
    terminal_flags=(-i)
    if [ -t 0 ] && [ -t 1 ]; then terminal_flags+=(-t); fi
    docker run --rm "${terminal_flags[@]}" --network none --cpus=4 --memory=6g --pids-limit=128 \
      --security-opt=no-new-privileges --cap-drop=ALL --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
      -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4 \
      -v "$PWD/src:/work/src:ro" -v "$PWD/artifacts:/work/artifacts:ro" \
      -v "$PWD/reports:/work/reports:ro" -w /work "$image" python src/interactive.py "$@"
    ;;
  legacy-chat) shift; run none python src/evaluate.py --prompt "$*" ;;
  audit) run bridge pip-audit --format json --output /work/reports/dependency-audit.json ;;
  versions) run none sh -c 'pip freeze > /work/reports/dependency-versions.txt' ;;
  *) echo "Usage: $0 {build|prepare|download|train [epochs]|evaluate|golden|baselines [epochs]|benchmark|coder-train|coder-evaluate|coder-repair|start [--profile full-q4|full-q5] [--install]|keye-chat|gemma-chat|legacy-keye-gpu [--batch]|legacy-keye-chat [--prompt PROMPT]|legacy-serve|legacy-interactive [options]|legacy-chat PROMPT|audit|versions}"; exit 2 ;;
esac
