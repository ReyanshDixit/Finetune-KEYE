#!/usr/bin/env python3
"""Offline native token-table scorer; emits labeled score observations, never raw text."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import unicodedata
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))

from optimize_rag import _screen_public_query
from rag_calibration import DATASET_DIGEST, EMBEDDING_SOURCE, MODEL_DIGEST, calibrate

TRAIN_SHA = "241898c8e648b54e15317c69a15cc39c281130a6bad6014f4da1365fd3d4c872"
TRAIN_RECORDS = 25267
TRAIN_MEMBER = "analyst-tech-merged-v1/train.jsonl"
MANIFEST_MEMBER = "analyst-tech-merged-v1/manifest.json"
MAX_CASE_BYTES = 4 * 1024 * 1024
MAX_ROWS = 64
HEX = re.compile(r"[0-9a-f]{64}")


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def query_digest(text):
    if not isinstance(text, str) or not text.strip() or len(text) > 32768:
        raise ValueError("Invalid query text")
    return sha256(" ".join(unicodedata.normalize("NFKC", text).split()).encode()).hexdigest()


def training_membership(archive, calibration_queries, fixture_queries):
    wanted = set(calibration_queries)
    found = set()
    held = set(fixture_queries)
    fixture_overlap = set()
    digest = sha256()
    cases = 0
    with ZipFile(archive) as source:
        for member, cap in ((MANIFEST_MEMBER, 512 * 1024), (TRAIN_MEMBER, 64 * 1024 * 1024)):
            if source.namelist().count(member) != 1 or source.getinfo(member).file_size > cap:
                raise ValueError("Untrusted snapshot archive")
        if sha256(source.read(MANIFEST_MEMBER)).hexdigest() != DATASET_DIGEST:
            raise ValueError("Snapshot manifest mismatch")
        with source.open(TRAIN_MEMBER) as handle:
            for raw in handle:
                if len(raw) > 512 * 1024:
                    raise ValueError("Oversized train record")
                digest.update(raw)
                cases += 1
                item = json.loads(raw)
                for message in item["messages"]:
                    if message["role"] == "user":
                        hashed = query_digest(message["content"])
                        if hashed in wanted:
                            found.add(hashed)
                        if hashed in held:
                            fixture_overlap.add(hashed)
    if digest.hexdigest() != TRAIN_SHA or cases != TRAIN_RECORDS or wanted != found or fixture_overlap:
        raise ValueError("Snapshot checksum, sample membership, or fixture independence mismatch")


def native_row_view(tensor, np, *, embedding_dim=1536, vocab_size=262144):
    if tensor is None or tuple(map(int, tensor.shape)) not in {
            (embedding_dim, vocab_size), (embedding_dim, vocab_size, 1, 1)}:
        raise ValueError("Native embedding tensor shape mismatch")
    data = tensor.data
    if data.ndim not in (2, 4) or data.shape[-2] != vocab_size or any(dim != 1 for dim in data.shape[:-2]):
        raise ValueError("Native quantized row storage mismatch")
    rows = data.reshape(vocab_size, -1)
    if not np.shares_memory(data, rows):
        raise ValueError("Native row view would materialize the complete tensor")
    return rows


class NativeEmbedder:
    def __init__(self, model_path, tokenizer_path, expected_tokenizer_sha):
        if not HEX.fullmatch(expected_tokenizer_sha) or file_sha256(tokenizer_path) != expected_tokenizer_sha:
            raise ValueError("Tokenizer provenance mismatch")
        if file_sha256(model_path) != MODEL_DIGEST:
            raise ValueError("Exact Q4 artifact is required")
        import gguf
        from gguf.quants import dequantize
        import numpy as np
        from tokenizers import Tokenizer

        self.np = np
        self.gguf = gguf
        self.dequantize = dequantize
        self.reader = gguf.GGUFReader(str(model_path))
        tensor = next((row for row in self.reader.tensors if row.name == "token_embd.weight"), None)
        self.rows = native_row_view(tensor, np)
        self.tensor = tensor
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.vocabulary = self.reader.fields.get("tokenizer.ggml.tokens")
        if self.tokenizer.get_vocab_size(with_added_tokens=True) != 262144 or self.vocabulary is None or len(self.vocabulary.data) != 262144:
            raise ValueError("Tokenizer vocabulary mismatch")
        self.tokenizer_sha256 = expected_tokenizer_sha

    def vector(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not 1 <= len(ids) <= 512:
            raise ValueError("Each labeled query/chunk must fit the native 512-token window")
        counts = Counter(ids)
        result = self.np.zeros(1536, dtype=self.np.float64)
        indices = sorted(counts)
        for offset in range(0, len(indices), MAX_ROWS):
            rows = indices[offset:offset + MAX_ROWS]
            for token in rows:
                if not 0 <= token < 262144:
                    raise ValueError("Token ID mismatch")
                # Check the token strings actually used by the score against the GGUF vocabulary.
                native = bytes(self.vocabulary.parts[self.vocabulary.data[token]]).decode("utf-8")
                if native != self.tokenizer.id_to_token(token):
                    raise ValueError("Tokenizer-to-GGUF token mapping mismatch")
            matrix = self.dequantize(self.rows[rows], self.tensor.tensor_type)
            if matrix.shape != (len(rows), 1536) or not self.np.isfinite(matrix).all():
                raise ValueError("Invalid dequantized native row")
            result += self.np.asarray([counts[token] for token in rows], dtype=self.np.float64) @ matrix.astype(self.np.float64)
        norm = self.np.linalg.norm(result)
        if not self.np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid native embedding norm")
        return result / norm

    def cosine(self, query_vector, text):
        return float(self.np.clip(query_vector @ self.vector(text), -1, 1))


def load_cases(path):
    with Path(path).open("rb") as handle:
        raw = handle.read(MAX_CASE_BYTES + 1)
    if len(raw) > MAX_CASE_BYTES:
        raise ValueError("Reviewed labels exceed size limit")
    cases = json.loads(raw)
    if not isinstance(cases, list) or len(cases) != 100:
        raise ValueError("Exactly 100 independently labeled cases required")
    return cases


def score_cases(cases, snapshot, embedder):
    calibration, fixtures, prepared = [], [], []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"split", "query", "candidates"}:
            raise ValueError("Invalid labeling case")
        query = _screen_public_query(case["query"])
        digest = query_digest(query)
        if case["split"] == "calibration":
            calibration.append(digest)
        elif case["split"] == "fixture":
            fixtures.append(digest)
        else:
            raise ValueError("Invalid scoring split")
        candidates = case["candidates"]
        if not isinstance(candidates, list) or not 2 <= len(candidates) <= 40:
            raise ValueError("Invalid candidate count")
        for item in candidates:
            if (not isinstance(item, dict) or set(item) != {"candidate_id", "text", "relevant"}
                    or type(item["relevant"]) is not bool or not isinstance(item["text"], str)
                    or not 1 <= len(item["text"]) <= 32768):
                raise ValueError("Invalid independently labeled candidate")
        prepared.append((digest, query, case["split"], candidates))
    if len(calibration) != 80 or len(fixtures) != 20 or len(set(calibration + fixtures)) != 100:
        raise ValueError("Calibration / fixture split or duplicate mismatch")
    training_membership(snapshot, calibration, fixtures)
    observations = []
    for digest, query, split, candidates in prepared:
        vector = embedder.vector(query)
        observations.append({"query_sha256": digest, "split": split, "scores": [
            {"candidate_id": item["candidate_id"], "relevant": item["relevant"],
             "score": embedder.cosine(vector, item["text"])}
            for item in candidates]})
    payload = {"schema_version": 1, "model_digest": MODEL_DIGEST,
               "tokenizer_sha256": embedder.tokenizer_sha256, "dataset_manifest_sha256": DATASET_DIGEST,
               "embedding_source": EMBEDDING_SOURCE, "observations": observations}
    calibrate(payload)  # validate labels and all numeric scores before emitting output
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--tokenizer-sha256", required=True)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
        embedder = NativeEmbedder(args.model, args.tokenizer, args.tokenizer_sha256)
        print(json.dumps(score_cases(cases, args.snapshot, embedder), separators=(",", ":"), allow_nan=False))
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, KeyError, IndexError, RecursionError, BadZipFile):
        print("Native scoring blocked: missing artifact, dependency, labels, or exact provenance.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
