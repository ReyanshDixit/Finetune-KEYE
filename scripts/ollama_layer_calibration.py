"""Read-only calibration of a separately verified standalone Gemma model."""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "services") not in sys.path:
    sys.path.insert(0, str(ROOT / "services"))
from orchestrator.native_tuning import NativeTuning

MAX_BODY = 262144
MAX_TRIALS = 256
QUANTIZATIONS = ("Q4_K_M", "Q5_K_M")
CONTEXTS = {"chat": 32768, "agent": 65536}


def digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:sha256:)?[a-f0-9]{64}", value):
        raise ValueError("Expected exact model digest")
    return value.removeprefix("sha256:")


def positive_int(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"Invalid {name}")
    return value


def snapshot(port=11434):
    positive_int(port, "port", 65535)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request("GET", "/api/ps", headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError("Local Ollama /api/ps unavailable")
        raw = response.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            raise ValueError("Oversized Ollama response")
        return json.loads(raw)
    finally:
        connection.close()


def inspect_ps(payload, *, model, sha256, quantization, context):
    if quantization not in QUANTIZATIONS or context not in CONTEXTS.values():
        raise ValueError("Unsupported profile")
    rows = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ValueError("Calibration requires exactly one loaded model")
    row = rows[0]
    details = row.get("details")
    family = details.get("family", "") if isinstance(details, dict) else ""
    if (row.get("name") != model or digest(row.get("digest")) != digest(sha256)
            or not isinstance(family, str) or not re.fullmatch(r"gemma(?:[234])?", family.casefold())
            or details.get("quantization_level") != quantization
            or type(row.get("context_length")) is not int or row["context_length"] != context):
        raise ValueError("Loaded model identity, quantization, or context mismatch")
    size = positive_int(row.get("size"), "loaded model size", 1 << 50)
    vram = row.get("size_vram")
    if type(vram) is not int or vram < 0 or vram > size:
        raise ValueError("Invalid observed GPU allocation")
    return {"name": model, "digest": digest(sha256), "quantization": quantization,
            "context": context, "size": size, "size_vram": vram}


def select_layers(trials, *, model, sha256, quantization, context, budget_bytes, reserve_bytes):
    positive_int(budget_bytes, "VRAM budget", 1 << 50)
    positive_int(reserve_bytes, "VRAM reserve", budget_bytes)
    if reserve_bytes >= budget_bytes or not isinstance(trials, list) or not 1 <= len(trials) <= MAX_TRIALS:
        raise ValueError("Invalid trial set or available VRAM budget")
    verified = {}
    seen = set()
    for trial in trials:
        if not isinstance(trial, dict) or set(trial) != {"requested_layers", "effective_layers", "ps"}:
            raise ValueError("Each trial requires requested and log-confirmed effective layers plus /api/ps")
        requested, effective = trial["requested_layers"], trial["effective_layers"]
        if type(requested) is not int or not 0 <= requested <= 4096 or type(effective) is not int or not 0 <= effective <= requested:
            raise ValueError("Invalid layer count")
        if requested in seen:
            raise ValueError("Duplicate layer trial")
        seen.add(requested)
        row = inspect_ps(trial["ps"], model=model, sha256=sha256, quantization=quantization, context=context)
        if requested != effective or (effective > 0 and row["size_vram"] == 0):
            continue
        if row["size_vram"] <= budget_bytes - reserve_bytes:
            verified[effective] = row
    if not verified:
        raise ValueError("No measured GPU placement fits the requested budget and reserve")
    layers = max(verified)
    return {"num_gpu": layers, "size_vram": verified[layers]["size_vram"],
            "budget_bytes": budget_bytes, "reserve_bytes": reserve_bytes,
            "tested": len(trials), "verified_fitting": len(verified),
            "scope": "maximum_verified_tested_layers_not_theoretical_capacity"}


def load_trials(path):
    with Path(path).open("rb") as handle:
        data = handle.read(MAX_BODY + 1)
    if len(data) > MAX_BODY:
        raise ValueError("Oversized calibration input")
    return json.loads(data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Print the actual loopback /api/ps snapshot; no model changes")
    capture.add_argument("--port", type=int, default=11434)
    select = commands.add_parser("select", help="Render a Modelfile from verified local calibration trials")
    select.add_argument("--trials", type=Path, required=True)
    select.add_argument("--model", required=True)
    select.add_argument("--digest", required=True)
    select.add_argument("--quantization", choices=QUANTIZATIONS, required=True)
    select.add_argument("--mode", choices=CONTEXTS, default="agent")
    select.add_argument("--vram-budget-mib", type=int, required=True)
    select.add_argument("--reserve-mib", type=int, default=1024)
    select.add_argument("--physical-cores", type=int, required=True)
    select.add_argument("--ram-gib", type=int, required=True)
    select.add_argument("--free-percent", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            print(json.dumps(snapshot(args.port), indent=2))
            return 0
        result = select_layers(load_trials(args.trials), model=args.model, sha256=args.digest,
                               quantization=args.quantization, context=CONTEXTS[args.mode],
                               budget_bytes=args.vram_budget_mib * (1 << 20), reserve_bytes=args.reserve_mib * (1 << 20))
        tuning = NativeTuning.select(args.mode, args.physical_cores,
                                     ram_bytes=args.ram_gib * (1 << 30), free_percent=args.free_percent)
        print(tuning.ollama_modelfile(args.model, result["num_gpu"]), end="")
        print(json.dumps({**result, **tuning.ollama_environment}, sort_keys=True), file=sys.stderr)
        return 0
    except (ValueError, OSError, http.client.HTTPException) as exc:
        parser.exit(2, f"Calibration blocked: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
