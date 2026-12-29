"""Separately pinned, synthetic-only gradient comparison; never steps the optimizer."""
from __future__ import annotations

import hashlib
import json
import random

from training import t4_fp16_experiment as pilot

CONFIG = pilot.ROOT / "training/experiments/t4_fp16_scale_probe.json"
CONFIG_SHA256 = "eb76854a3d4759e951935193af7e663807bb1cb0585179591e35f1665503b9a2"
RUN_ROOT = pilot.ROOT / "runs/keye-t4-fp16-scale-probe"
ORDER = (1024, 65536)
CHECKPOINT_UPDATES = 2
ADAPTER_SHA256 = "cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3"
WALL_SECONDS = 300


def validate_config(path=None):
    path = CONFIG if path is None else path
    if pilot.file_hash(path) != CONFIG_SHA256:
        raise ValueError("scale probe config hash mismatch")
    expected = {"schema_version": 1, "profile": "t4-fp16-synthetic-scale-probe",
                "classification": "EXPERIMENT_ONLY", "promotion": "NON_PROMOTABLE",
                "pilot_config_sha256": pilot.CONFIG_SHA256, "checkpoint_updates": CHECKPOINT_UPDATES,
                "probe_order": list(ORDER), "max_wall_seconds": WALL_SECONDS,
                "checkpoint_adapter_sha256": ADAPTER_SHA256, "input_mode": "synthetic-only",
                "probe_optimizer_updates": 0}
    if pilot.canonical(json.loads(path.read_bytes())) != pilot.canonical(expected):
        raise ValueError("scale probe config contract mismatch")
    return CONFIG_SHA256


def fingerprint(torch, value, deadline):
    result = hashlib.sha256()

    def visit(item):
        deadline()
        if torch.is_tensor(item):
            raw = item.detach().cpu().contiguous()
            result.update(pilot.canonical(["tensor", str(raw.dtype), list(raw.shape)]))
            result.update(raw.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            result.update(pilot.canonical(["dict", len(item)]))
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            result.update(pilot.canonical(["sequence", len(item)]))
            for entry in item:
                visit(entry)
        else:
            result.update(pilot.canonical(["scalar", item]))
    visit(value)
    return result.hexdigest()


def rng_fingerprint(torch, np, deadline):
    ns = np.random.get_state()
    return fingerprint(torch, [random.getstate(), (ns[0], ns[1].tolist(), *ns[2:]),
                               torch.get_rng_state(), torch.cuda.get_rng_state_all()], deadline)


class _ProbeBoundary(Exception):
    pass


def no_step_window(torch, optimizer, scaler, params, window, loss_fn, deadline, budget, backend):
    reports = []

    def stop_before_step(record):
        reports.append(record)
        raise _ProbeBoundary

    def forbid_step(*_):
        raise RuntimeError("optimizer step forbidden in scale probe")

    hook = optimizer.register_step_pre_hook(forbid_step)
    try:
        try:
            pilot.effective_update(torch, optimizer, scaler, params, window, loss_fn, deadline,
                                   budget, backend, CHECKPOINT_UPDATES + 1, stop_before_step)
        except _ProbeBoundary:
            deadline()
            budget()
        else:
            raise RuntimeError("scale probe did not stop at pre-optimizer boundary")
    finally:
        hook.remove()
    if len(reports) != 1:
        raise RuntimeError("missing or repeated scale probe record")
    return reports[0]


def classification(record):
    before, after = record["scaled"]["classification"], record["unscaled"]["classification"]
    if any(value not in {"FINITE", "NONFINITE"} for value in (before, after)):
        raise RuntimeError("missing or unclassified gradients in scale probe")
    if record["gradient_guard_failed"] != (after != "FINITE"):
        raise RuntimeError("scale probe disagrees with gradient guard")
    if before != after:
        raise RuntimeError("scaled and unscaled gradient classifications disagree")
    return "NONFINITE" if "NONFINITE" in (before, after) else "FINITE"


def check_pair(candidate, baseline):
    if (candidate["scale"], baseline["scale"]) != ORDER:
        raise RuntimeError("unexpected scale probe order")
    if (candidate["microbatches"] != baseline["microbatches"]
            or candidate["weighted_loss"] != baseline["weighted_loss"]):
        raise RuntimeError("unmatched forward loss or token weights; scale comparison invalid")
    if classification(candidate) != "FINITE":
        raise RuntimeError("conservative scale gradient guard failed")
    return ("SCALE_SENSITIVITY_OBSERVED" if classification(baseline) == "NONFINITE"
            else "BASELINE_FAILURE_NOT_REPRODUCED")


def execute_probe(run, torch, np, optimizer, params, model, identity, encoded, order,
                  loss_fn, deadline, budget, backend):
    checkpoint = run / f"checkpoint-{CHECKPOINT_UPDATES}"
    record = pilot.checkpoint_metadata(checkpoint, identity)
    if record["files"]["adapter/adapter_model.safetensors"] != ADAPTER_SHA256:
        raise RuntimeError("fresh checkpoint adapter does not reproduce observed hash")
    if record["metrics"][-1]["scale_after"] != ORDER[-1]:
        raise RuntimeError("fresh checkpoint scale does not match baseline")
    indices = order[record["cursor"]:]
    window = [encoded[i] for i in indices]
    pilot.window_weights(window)
    model.train()
    reference_weights = fingerprint(torch, params, deadline)
    reference_buffers = fingerprint(torch, list(model.buffers()), deadline)
    previous_state = None
    reports = []
    for scale in ORDER:
        deadline()
        if pilot.checkpoint_metadata(checkpoint, identity) != record:
            raise RuntimeError("fresh checkpoint changed between scale arms")
        restored_scaler = torch.amp.GradScaler("cuda")
        pilot.restore_state(checkpoint, optimizer, restored_scaler, torch, np)
        pilot.check_optimizer_state(torch, optimizer, params, CHECKPOINT_UPDATES)
        scaler = torch.amp.GradScaler("cuda", init_scale=scale)
        if not scaler.is_enabled() or float(scaler.get_scale()) != scale:
            raise RuntimeError("requested probe scale not active")
        state = {"weights_sha256": fingerprint(torch, params, deadline),
                 "buffers_sha256": fingerprint(torch, list(model.buffers()), deadline),
                 "optimizer_sha256": fingerprint(torch, optimizer.state_dict(), deadline),
                 "rng_sha256": rng_fingerprint(torch, np, deadline)}
        if (state["weights_sha256"] != reference_weights or state["buffers_sha256"] != reference_buffers
                or (previous_state is not None and state != previous_state)):
            raise RuntimeError("unmatched checkpoint state between scale arms")
        previous_state = state
        budget()
        stats = no_step_window(torch, optimizer, scaler, params, window, loss_fn, deadline, budget, backend)
        status = classification(stats)
        pilot.check_optimizer_state(torch, optimizer, params, CHECKPOINT_UPDATES)
        if (fingerprint(torch, params, deadline) != state["weights_sha256"]
                or fingerprint(torch, list(model.buffers()), deadline) != state["buffers_sha256"]
                or fingerprint(torch, optimizer.state_dict(), deadline) != state["optimizer_sha256"]):
            raise RuntimeError("probe mutated weights or optimizer state")
        budget()
        result = {**stats, "probe_classification": status, "fixture_indices": indices,
                  "matched_state": state, "probe_optimizer_updates": 0}
        pilot.atomic_json(run / f"scale-{scale}.json", result)
        reports.append(result)
        if scale == ORDER[0] and status != "FINITE":
            raise RuntimeError("conservative scale nonfinite; no second arm attempted")
    decision = check_pair(*reports)
    deadline()
    if (run / "checkpoint-3").exists() or pilot.checkpoint_metadata(checkpoint, identity) != record:
        raise RuntimeError("checkpoint cursor changed during scale probe")
    pilot.atomic_json(run / "result.json", {**pilot.MARKER, "status": "PROBE_RECORDED",
                     "decision": decision, "identity": identity, "updates": CHECKPOINT_UPDATES,
                     "probe_optimizer_updates": 0, "checkpoint_adapter_sha256": ADAPTER_SHA256,
                     "scale_probe_config_sha256": CONFIG_SHA256, "probe_order": list(ORDER),
                     "matched_fixture_indices": indices, "arms": reports,
                     "evidence": "scale sensitivity only; no successful third optimizer update or release evidence"})
