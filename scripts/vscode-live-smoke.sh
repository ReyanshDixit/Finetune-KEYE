#!/usr/bin/env bash
# Only fixed synthetic test prompts are recorded; never log ordinary chat.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .cache
log="$(mktemp .cache/vscode-synthetic-dialogue.XXXXXX)"
{
  printf '%s\n' 'Synthetic dialogue smoke (experimental 4B; raw quality still unverified)'
  printf '%s\n' 'Prompt 1: Hi, how are you?' 'Prompt 2: Accha, Hinglish mein batao tum kaise ho?' 'Prompt 3: Google kab bana? Ek line mein jawab do.'
  printf '%s\n' 'Hi, how are you?' 'Accha, Hinglish mein batao tum kaise ho?' 'Google kab bana? Ek line mein jawab do.' /quit |
    ./run.sh interactive --model qwen3-4b --title 'Live Dialogue Smoke'
} | tee "$log"
printf 'Synthetic-only result: %s\n' "$log"
