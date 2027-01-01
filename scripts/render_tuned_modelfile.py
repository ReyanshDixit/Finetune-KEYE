#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))

from orchestrator.native_tuning import NativeTuning


def main():
    parser = argparse.ArgumentParser(description="Render an optional standalone Ollama model configuration; does not load or download models")
    parser.add_argument("--base", required=True)
    parser.add_argument("--physical-cores", required=True, type=int)
    parser.add_argument("--gpu-layers", required=True, type=int, help="Measured maximum fitting the GPU budget, or zero on CPU")
    parser.add_argument("--mode", choices=("compact", "chat", "agent"), default="chat")
    parser.add_argument("--ram-gib", type=int, required=True)
    parser.add_argument("--free-percent", type=int, required=True)
    args = parser.parse_args()
    try:
        if not 1 <= args.ram_gib <= 1024 or not 0 <= args.free_percent <= 100:
            raise ValueError("Invalid observed RAM or free-memory percentage")
        tuning = NativeTuning.select(args.mode, args.physical_cores,
                                     ram_bytes=args.ram_gib * 1024 ** 3, free_percent=args.free_percent)
        print(tuning.ollama_modelfile(args.base, args.gpu_layers), end="")
        print(" ".join(f"{key}={value}" for key, value in tuning.ollama_environment.items()), file=sys.stderr)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
