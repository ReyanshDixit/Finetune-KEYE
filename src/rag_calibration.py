"""Reproduce evidence-based score selection without promoting unverified thresholds."""
from dataclasses import dataclass
from hashlib import sha256
from math import ceil, isfinite
from pathlib import Path
import json
import os
import re
import stat

SCHEMA_VERSION = 1
MODEL_DIGEST = "bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a"
DATASET_DIGEST = "b51147fe429426179ad19c9936326b4fdf30a968f3ec1134965ae300bca1ae52"
EMBEDDING_SOURCE = "native_gguf_q4_k_m"
LEGACY_THRESHOLD = 0.72
MIN_MARGIN = 0.08
MAX_SCORE_BYTES = 512 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
_CANDIDATE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _score(value):
    if type(value) not in (float, int) or not isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Invalid cosine score")
    return float(value)


@dataclass(frozen=True)
class Policy:
    mode: str
    value: float
    report_digest: str | None = None

    def allows(self, score, runner_up=None):
        score = _score(score)
        if self.mode == "legacy":
            return score >= self.value
        if self.mode == "threshold":
            return score > self.value
        if self.mode == "margin":
            return runner_up is not None and score - _score(runner_up) >= self.value
        return False


LEGACY = Policy("legacy", LEGACY_THRESHOLD)
BLOCKED = Policy("blocked", 1.0)


def _validate_input(payload, expected_model=MODEL_DIGEST):
    if (not isinstance(payload, dict) or set(payload) != {
        "schema_version", "model_digest", "tokenizer_sha256", "dataset_manifest_sha256",
        "embedding_source", "observations",
    } or type(payload["schema_version"]) is not int or payload["schema_version"] != SCHEMA_VERSION
            or payload["model_digest"] != expected_model or expected_model != MODEL_DIGEST
            or not isinstance(payload["tokenizer_sha256"], str)
            or not _DIGEST.fullmatch(payload["tokenizer_sha256"])
            or payload["dataset_manifest_sha256"] != DATASET_DIGEST
            or payload["embedding_source"] != EMBEDDING_SOURCE):
        raise ValueError("Calibration provenance mismatch")
    observations = payload["observations"]
    if not isinstance(observations, list) or len(observations) != 100:
        raise ValueError("Exactly 80 calibration and 20 frozen fixture queries required")
    groups = {"calibration": [], "fixture": []}
    hashes = set()
    for row in observations:
        if not isinstance(row, dict) or set(row) != {"query_sha256", "split", "scores"}:
            raise ValueError("Malformed observation")
        digest = row["query_sha256"]
        if not isinstance(digest, str) or not _DIGEST.fullmatch(digest) or digest in hashes:
            raise ValueError("Duplicate or invalid query digest")
        hashes.add(digest)
        if row["split"] not in groups:
            raise ValueError("Invalid split")
        data = row["scores"]
        if not isinstance(data, list) or not 2 <= len(data) <= 40:
            raise ValueError("Invalid score count")
        names = set()
        pairs = []
        for item in data:
            if (not isinstance(item, dict) or set(item) != {"candidate_id", "relevant", "score"}
                    or not isinstance(item["candidate_id"], str)
                    or not _CANDIDATE.fullmatch(item["candidate_id"]) or item["candidate_id"] in names
                    or type(item["relevant"]) is not bool):
                raise ValueError("Invalid candidate label")
            names.add(item["candidate_id"])
            pairs.append((_score(item["score"]), item["relevant"]))
        if sum(label for _, label in pairs) != 1:
            raise ValueError("Exactly one independently labeled relevant chunk is required")
        groups[row["split"]].append(sorted(pairs, key=lambda item: -item[0]))
    if len(groups["calibration"]) != 80 or len(groups["fixture"]) != 20:
        raise ValueError("Calibration/fixture split mismatch")
    return groups


def _distribution(values):
    ordered = sorted(values)
    return {"min": ordered[0], "p50": ordered[ceil(.50 * len(ordered)) - 1],
            "p95": ordered[ceil(.95 * len(ordered)) - 1], "max": ordered[-1],
            "count": len(ordered)}


def _metrics(groups, policy):
    accepted_correct = accepted_incorrect = rejected_incorrect = rank1_correct = 0
    total_wrong = 0
    for scores in groups:
        # Ties cannot prove a unique rank-1.
        if scores[0][1] and scores[0][0] > scores[1][0]:
            rank1_correct += 1
        total_wrong += sum(not label for _, label in scores)
        selected = []
        if policy.mode == "margin":
            if policy.allows(scores[0][0], scores[1][0]):
                selected = scores[:1]
        else:
            selected = [item for item in scores if policy.allows(item[0])][:3]
        accepted_correct += sum(label for _, label in selected)
        accepted_incorrect += sum(not label for _, label in selected)
        # The threshold gate must reject at least 95% of incorrect chunks,
        # before top-3 truncation hides incorrectly qualified results.
        if policy.mode == "threshold":
            rejected_incorrect += sum(not label and not policy.allows(score) for score, label in scores)
        else:
            rejected_incorrect += sum(not label for _, label in scores) - sum(not label for _, label in selected)
    return {"queries": len(groups), "rank1_correct": rank1_correct,
            "accepted_correct": accepted_correct, "accepted_incorrect": accepted_incorrect,
            "rejected_incorrect": rejected_incorrect, "incorrect_total": total_wrong,
            "incorrect_rejection_rate": rejected_incorrect / total_wrong}


def calibrate(payload, *, expected_model=MODEL_DIGEST):
    groups = _validate_input(payload, expected_model)
    calibration = groups["calibration"]
    positive = [next(score for score, label in scores if label) for scores in calibration]
    hardest_negative = [max(score for score, label in scores if not label) for scores in calibration]
    cutoff = _distribution(hardest_negative)["p95"]
    threshold = Policy("threshold", cutoff)
    training_metrics = _metrics(calibration, threshold)
    policy = threshold
    if (training_metrics["accepted_correct"] != 80 or training_metrics["incorrect_rejection_rate"] < .95):
        policy = Policy("margin", MIN_MARGIN)
        training_metrics = _metrics(calibration, policy)
    # Never choose a policy using the fixture data. This is a holdout gate.
    fixture_metrics = _metrics(groups["fixture"], policy)
    open_gate = (training_metrics["accepted_correct"] == 80
                 and training_metrics["rank1_correct"] == 80
                 and training_metrics["incorrect_rejection_rate"] >= .95
                 and fixture_metrics["accepted_correct"] == 20
                 and fixture_metrics["rank1_correct"] == 20
                 and fixture_metrics["accepted_incorrect"] == 0)
    report = {"status": "open" if open_gate else "blocked",
              "mode": policy.mode, "value": policy.value, "model_digest": expected_model,
              "tokenizer_sha256": payload["tokenizer_sha256"],
              "dataset_manifest_sha256": DATASET_DIGEST, "embedding_source": EMBEDDING_SOURCE,
              "calibration_metrics": training_metrics, "fixture_metrics": fixture_metrics,
              "positive_scores": _distribution(positive),
              "rank2_or_hardest_negative_scores": _distribution(hardest_negative),
              "strict_threshold": True,
              "observations_sha256": sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                                       allow_nan=False).encode()).hexdigest()}
    return report


def load_observations(path):
    fd = os.open(Path(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SCORE_BYTES:
            raise ValueError("Calibration observations must be a bounded regular file")
        raw = handle.read(MAX_SCORE_BYTES + 1)
    if len(raw) > MAX_SCORE_BYTES:
        raise ValueError("Score observations exceed the size limit")
    def no_duplicate(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return value
    return json.loads(raw, object_pairs_hook=no_duplicate)


def load_policy(path, model_digest):
    """Local trusted deployment may point at scored observations; recompute, don't trust a status flag."""
    if not path:
        return BLOCKED
    try:
        payload = load_observations(path)
        report = calibrate(payload, expected_model=model_digest)
        if report["status"] != "open":
            return BLOCKED
        return Policy(report["mode"], report["value"], report["observations_sha256"])
    except (OSError, ValueError, TypeError, OverflowError, KeyError, RecursionError):
        return BLOCKED
