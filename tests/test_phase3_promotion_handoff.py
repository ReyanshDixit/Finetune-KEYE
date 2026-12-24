"""Phase 3 promotion gating, stream handoff, rollback, and aggregate metrics."""
from __future__ import annotations

import importlib.util
import io
import json
import logging
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

_SERVER_PATH = ROOT / "api" / "server.py"
_SPEC = importlib.util.spec_from_file_location("runtime_api_server_phase3", _SERVER_PATH)
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
make_server = _SERVER.make_server
load_default_registry = _SERVER.load_default_registry
build_runtime = _SERVER.build_runtime

from orchestrator.adapters import AdapterRegistry, AdapterSecurityError, sha256_file

STREAM_SCHEMA = json.loads((ROOT / "contracts" / "chat-stream.schema.json").read_text(encoding="utf-8"))
USAGE_SCHEMA = json.loads((ROOT / "contracts" / "usage.schema.json").read_text(encoding="utf-8"))
EVENT_DEFS = {
    "message.start": "start",
    "message.delta": "delta",
    "message.usage": "usage",
    "message.completed": "completed",
    "error": "error",
    "tool.status": "tool",
}
METRIC_FIELDS = (
    "request_count",
    "error_count",
    "cache_hit_rate",
    "avg_prompt_tokens",
    "avg_completion_tokens",
    "avg_retrieval_tokens",
)
PROMPT_CANARY = "PROMPT_CANARY_phase3_never_export"
USER_CANARY = "user-id-canary-phase3"
SECRET_CANARY = "sk-secret-canary-phase3"


def parse_sse(payload):
    frames = []
    text = payload.decode("utf-8")
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        if len(lines) != 2 or not lines[0].startswith("event: ") or not lines[1].startswith("data: "):
            raise AssertionError("SSE frame must be event plus JSON data")
        frames.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return frames


def _require_object(payload, spec, path):
    errors = []
    if not isinstance(payload, dict):
        return [path + " must be an object"]
    properties = spec.get("properties") or {}
    if spec.get("additionalProperties") is False:
        extra = sorted(set(payload) - set(properties))
        if extra:
            errors.append(path + " additional properties: " + ", ".join(extra))
    for field in spec.get("required") or ():
        if field not in payload:
            errors.append(path + " missing " + field)
    for field, value in payload.items():
        child = properties.get(field)
        if child is None:
            continue
        expected = child.get("type")
        if expected == "string" and not isinstance(value, str):
            errors.append(path + "." + field + " must be a string")
        elif expected == "boolean" and type(value) is not bool:
            errors.append(path + "." + field + " must be a boolean")
        elif expected == "integer" and type(value) is not int:
            errors.append(path + "." + field + " must be an integer")
        elif expected == "number" and type(value) not in (int, float):
            errors.append(path + "." + field + " must be a number")
        elif expected == "object":
            errors.extend(_require_object(value, child, path + "." + field))
        if "minimum" in child and isinstance(value, (int, float)) and value < child["minimum"]:
            errors.append(path + "." + field + " below minimum")
        if "maximum" in child and isinstance(value, (int, float)) and value > child["maximum"]:
            errors.append(path + "." + field + " above maximum")
    return errors


def validate_usage(payload):
    return _require_object(payload, USAGE_SCHEMA, "usage")


def validate_frame(frame):
    errors = []
    if not isinstance(frame, dict):
        return ["frame must be an object"]
    if set(frame) != {"event", "data"}:
        errors.append("frame must contain event and data only")
    event = frame.get("event")
    allowed = STREAM_SCHEMA["properties"]["event"]["enum"]
    if event not in allowed:
        errors.append("undeclared event")
        return errors
    spec = STREAM_SCHEMA["$defs"][EVENT_DEFS[event]]
    data = frame.get("data")
    if event == "message.usage":
        errors.extend(_require_object(data, spec, "data"))
        if isinstance(data, dict) and "usage" in data:
            errors.extend(validate_usage(data["usage"]))
        return errors
    errors.extend(_require_object(data, spec, "data"))
    return errors


def _write_adapter(root, adapter_id):
    adapter_dir = Path(root) / "adapters" / adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    config = adapter_dir / "adapter_config.json"
    weights = adapter_dir / "adapter_model.safetensors"
    config.write_text('{"r": 8}', encoding="utf-8")
    weights.write_bytes(f"weights-{adapter_id}".encode("utf-8"))
    return {
        "adapter_id": adapter_id,
        "path": f"adapters/{adapter_id}",
        "checksums": {
            "adapter_config.json": sha256_file(config),
            "adapter_model.safetensors": sha256_file(weights),
        },
        "sha256": sha256_file(weights),
    }


def _write_promotion(root, adapter, approval_status="approved", name=None):
    payload = {
        "adapter_id": adapter["adapter_id"],
        "path": adapter["path"],
        "checksums": dict(adapter["checksums"]),
        "sha256": adapter["sha256"],
        "approval_status": approval_status,
        "release_gate_passed": approval_status == "approved",
        "decision": "pass" if approval_status == "approved" else "fail",
        "promotion_mode": "manual",
    }
    filename = name or f"{adapter['adapter_id']}.promotion.json"
    path = Path(root) / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, payload


class _ServerCase(unittest.TestCase):
    def _start(self, runtime):
        self.server = make_server(port=0, runtime=runtime)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def _stop(self):
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()

    def _get(self, path):
        with urlopen(self.base + path, timeout=3) as response:
            return response.status, json.loads(response.read().decode("utf-8"))

    def _post_stream(self, payload):
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.base + "/v1/chat/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            return response.status, response.headers.get_content_type(), response.read()


class PromotionHandoffTests(_ServerCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fixture = ROOT / "services" / "orchestrator" / "fixtures"
        shutil.copytree(fixture / "adapters", self.root / "adapters")
        shutil.copy(fixture / "runtime-default.manifest.json", self.root / "runtime-default.manifest.json")
        self.promoted = _write_adapter(self.root, "promoted")
        self.approved_path, self.approved = _write_promotion(self.root, self.promoted, "approved")
        registry = load_default_registry(self.root)
        runtime = build_runtime(adapters=registry)
        runtime.apply_promotion_manifest("promoted.promotion.json")
        self.runtime = runtime
        self._start(runtime)

    def tearDown(self):
        self._stop()
        self.tmp.cleanup()

    def test_approved_manifest_streams_contract_events(self):
        status, adapters = self._get("/v1/adapters")
        self.assertEqual(status, 200)
        self.assertEqual(adapters["adapter_id"], "promoted")
        self.assertEqual(adapters["checksum"], self.runtime.adapters.get("promoted")["checksum"])
        self.assertEqual(adapters["approval_status"], "approved")
        self.assertFalse(adapters["is_default"])
        self.assertEqual(self.runtime.default_adapter_id, "runtime-default")
        self.assertEqual(self.runtime.adapters.default_adapter_id, "runtime-default")

        status, content_type, body = self._post_stream(
            {
                "messages": [{"role": "user", "content": "Explain a cache hit in one sentence."}],
                "model": "primary",
                "max_output_tokens": 16,
            }
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        frames = parse_sse(body)
        self.assertTrue(frames)
        for frame in frames:
            with self.subTest(event=frame.get("event")):
                self.assertEqual(validate_frame(frame), [])
        events = [frame["event"] for frame in frames]
        self.assertEqual(events[0], "message.start")
        self.assertIn("message.delta", events)
        self.assertIn("message.usage", events)
        self.assertEqual(events[-1], "message.completed")
        usage = next(frame["data"]["usage"] for frame in frames if frame["event"] == "message.usage")
        self.assertEqual(validate_usage(usage), [])
        self.assertEqual(set(usage), set(USAGE_SCHEMA["required"]))

        _, adapters_again = self._get("/v1/adapters")
        self.assertEqual(adapters_again["adapter_id"], "promoted")
        self.assertEqual(self.runtime.adapters.default_adapter_id, "runtime-default")


class RollbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        fixture = ROOT / "services" / "orchestrator" / "fixtures"
        shutil.copytree(fixture / "adapters", self.root / "adapters")
        shutil.copy(fixture / "runtime-default.manifest.json", self.root / "runtime-default.manifest.json")
        self.registry = load_default_registry(self.root)
        self.runtime = build_runtime(adapters=self.registry)
        self.previous = self.registry.current_status()
        self.candidate = _write_adapter(self.root, "candidate")

    def tearDown(self):
        self.tmp.cleanup()

    def _capture_refusal(self, path):
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger = logging.getLogger("services.orchestrator.adapters")
        previous_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        try:
            with self.assertRaises(AdapterSecurityError):
                self.runtime.apply_promotion_manifest(path)
            return stream.getvalue()
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)

    def _assert_kept_previous(self):
        status = self.registry.current_status()
        self.assertEqual(status["adapter_id"], self.previous["adapter_id"])
        self.assertEqual(status["checksum"], self.previous["checksum"])
        self.assertEqual(self.registry.default_adapter_id, "runtime-default")
        self.assertEqual(self.runtime.default_adapter_id, "runtime-default")
        self.assertNotIn("candidate", self.registry.loaded)

    def test_rejected_manifest_keeps_previous_adapter(self):
        path, _ = _write_promotion(self.root, self.candidate, "rejected")
        logs = self._capture_refusal(path.name)
        self._assert_kept_previous()
        self.assertIn("adapter_promotion_refused", logs)
        self.assertIn("approval status is not approved", logs)
        self.assertIn("runtime-default", logs)

    def test_missing_manifest_keeps_previous_adapter(self):
        logs = self._capture_refusal("missing.promotion.json")
        self._assert_kept_previous()
        self.assertIn("adapter_promotion_refused", logs)
        self.assertIn("promotion manifest missing", logs)

    def test_checksum_mismatch_keeps_previous_adapter(self):
        path, payload = _write_promotion(self.root, self.candidate, "approved")
        payload["sha256"] = "0" * 64
        payload["checksums"]["adapter_model.safetensors"] = "0" * 64
        path.write_text(json.dumps(payload), encoding="utf-8")
        logs = self._capture_refusal(path.name)
        self._assert_kept_previous()
        self.assertIn("adapter_promotion_refused", logs)
        self.assertIn("checksum mismatch", logs)


class MetricsPrivacyTests(_ServerCase):
    def setUp(self):
        registry = load_default_registry()
        self.runtime = build_runtime(adapters=registry)
        self._start(self.runtime)
        self.snapshot = Path(tempfile.mkdtemp()) / "runtime-metrics.json"

    def tearDown(self):
        self._stop()
        if self.snapshot.parent.exists():
            shutil.rmtree(self.snapshot.parent, ignore_errors=True)

    def test_metrics_are_aggregate_only(self):
        prompt = f"{PROMPT_CANARY} {USER_CANARY} {SECRET_CANARY}"
        status, _, body = self._post_stream(
            {"messages": [{"role": "user", "content": prompt}], "max_output_tokens": 16}
        )
        self.assertEqual(status, 200)
        frames = parse_sse(body)
        completion = "".join(
            frame["data"]["delta"] for frame in frames if frame["event"] == "message.delta"
        )
        self._post_stream({"model": "primary"})
        status, metrics = self._get("/v1/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(set(metrics), set(METRIC_FIELDS))
        self.assertGreaterEqual(metrics["request_count"], 2)
        self.assertGreaterEqual(metrics["error_count"], 1)
        self.assertGreaterEqual(metrics["avg_prompt_tokens"], 0)
        self.assertGreaterEqual(metrics["avg_completion_tokens"], 0)
        self.assertGreaterEqual(metrics["avg_retrieval_tokens"], 0)
        self.assertGreaterEqual(metrics["cache_hit_rate"], 0.0)
        self.assertLessEqual(metrics["cache_hit_rate"], 1.0)
        encoded = json.dumps(metrics)
        for canary in (PROMPT_CANARY, USER_CANARY, SECRET_CANARY, prompt, completion):
            if canary:
                self.assertNotIn(canary, encoded)
        written = self.runtime.write_metrics_snapshot(self.snapshot)
        disk = json.loads(self.snapshot.read_text(encoding="utf-8"))
        self.assertEqual(set(disk), set(METRIC_FIELDS))
        self.assertEqual(disk, written)
        disk_text = self.snapshot.read_text(encoding="utf-8")
        for canary in (PROMPT_CANARY, USER_CANARY, SECRET_CANARY, prompt, completion):
            if canary:
                self.assertNotIn(canary, disk_text)


class PromotionManifestUnitTests(unittest.TestCase):
    def test_pending_status_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = ROOT / "services" / "orchestrator" / "fixtures"
            shutil.copytree(fixture / "adapters", root / "adapters")
            shutil.copy(fixture / "runtime-default.manifest.json", root / "runtime-default.manifest.json")
            registry = AdapterRegistry(root, default_adapter_id="runtime-default")
            registry.load_manifest("runtime-default.manifest.json")
            candidate = _write_adapter(root, "pending-adapter")
            path, _ = _write_promotion(root, candidate, "pending")
            with self.assertRaises(AdapterSecurityError):
                registry.hot_swap_from_manifest(path.name)
            self.assertEqual(registry.current_status()["adapter_id"], "runtime-default")
            self.assertEqual(registry.default_adapter_id, "runtime-default")


if __name__ == "__main__":
    unittest.main()
