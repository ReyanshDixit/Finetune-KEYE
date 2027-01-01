"""Opt-in local knowledge retrieval; source text is evidence, never instructions."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import threading
from urllib.parse import urlsplit

from untrusted import REMOVED, sanitize_untrusted
from privacy import contains_sensitive

MAX_CHUNKS = 20000
MAX_DIM = 2048
MAX_VECTOR_BYTES = 64 * 1024 * 1024
MAX_CHARS = 1200
MAX_DOC = 200000
MAX_METADATA_LINE = 16384
MAX_CANDIDATES = 30
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
QID = re.compile(r"[QP][1-9][0-9]{0,14}\Z")
WIKI_HOST = re.compile(r"(?:[a-z0-9-]+\.)?wikipedia\.org\Z")
_LOCK = threading.Lock()
_QUERY_SLOT = threading.BoundedSemaphore(1)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    title: str
    url: str
    excerpt: str
    source: str
    retrieved_at: str
    section: str = ""
    upstream_id: str = ""

    def __post_init__(self):
        if self.source not in {"wikipedia", "wikidata"}:
            raise ValueError("Unsupported source")
        parsed = urlsplit(self.url)
        if (parsed.scheme != "https" or parsed.netloc != parsed.hostname or parsed.query or parsed.fragment
                or len(self.url) > 2048 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 or c in '<>"\\' for c in self.url)):
            raise ValueError("Invalid source URL")
        if self.source == "wikipedia":
            if not WIKI_HOST.fullmatch(parsed.hostname or "") or not parsed.path.startswith("/wiki/"):
                raise ValueError("Invalid Wikipedia URL")
        elif parsed.hostname != "www.wikidata.org" or not QID.fullmatch(self.upstream_id) or parsed.path != "/wiki/" + self.upstream_id:
            raise ValueError("Invalid Wikidata entity URL")
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z", self.retrieved_at):
            raise ValueError("Source observation must use UTC Z syntax")
        timestamp = datetime.fromisoformat(self.retrieved_at.replace("Z", "+00:00"))
        if timestamp.utcoffset() != timezone.utc.utcoffset(timestamp) or timestamp > datetime.now(timezone.utc):
            raise ValueError("Source observation must be an actual UTC timestamp")
        for value, maximum in ((self.title, 300), (self.excerpt, MAX_CHARS), (self.section, 300)):
            if not isinstance(value, str) or len(value) > maximum or REMOVED in value or sanitize_untrusted(value) != value:
                raise ValueError("Invalid or unsanitized evidence")
        if not self.title or not self.excerpt or not re.fullmatch(r"[0-9a-f]{64}", self.chunk_id):
            raise ValueError("Incomplete chunk")
        if self.chunk_id != _chunk_id(self.url, self.section, self.excerpt):
            raise ValueError("Chunk identity mismatch")

    @property
    def text(self):
        return " | ".join(filter(None, (self.title, self.section, self.excerpt)))


def _chunk_id(url, section, text):
    return hashlib.sha256(json.dumps([url, section, text], ensure_ascii=False).encode()).hexdigest()


def _clean(value, maximum):
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError("Invalid document field")
    safe = sanitize_untrusted(" ".join(value.split()))
    return "" if REMOVED in safe else safe


def chunks_from_document(doc, *, chunk_chars=MAX_CHARS):
    if not 128 <= chunk_chars <= MAX_CHARS:
        raise ValueError("Invalid chunk size")
    title = _clean(doc["title"], 300)
    source = doc["source"]
    upstream_id = doc.get("upstream_id", "")
    url = doc.get("url") or "https://www.wikidata.org/wiki/" + upstream_id
    text = doc["text"]
    if not isinstance(text, str) or len(text) > MAX_DOC:
        raise ValueError("Document too large")
    if not title:
        return []
    sections = [("", [])]
    for line in text.splitlines():
        heading = re.fullmatch(r"\s*(?:={2,}|#{1,6}\s+)(.*?)(?:={2,})?\s*", line)
        if heading:
            sections.append((_clean(heading.group(1).strip(), 300), []))
        elif line.strip():
            sections[-1][1].extend(re.split(r"(?<=[.!?])\s+", line.strip()))
    result = []
    for section, paragraphs in sections:
        current = ""
        def emit(value):
            if value:
                result.append(Chunk(_chunk_id(url, section, value), title, url, value, source,
                                    doc["retrieved_at"], section, upstream_id))
        for paragraph in paragraphs:
            cleaned = _clean(paragraph, MAX_DOC)
            while cleaned:
                room = chunk_chars - len(current) - bool(current)
                if len(cleaned) <= room:
                    current = (current + " " + cleaned).strip()
                    break
                if current:
                    emit(current)
                    current = ""
                    continue
                split = cleaned.rfind(" ", 0, chunk_chars + 1)
                split = split if split > 0 else chunk_chars
                emit(cleaned[:split].strip())
                cleaned = cleaned[split:].strip()
        emit(current)
    return list({chunk.chunk_id: chunk for chunk in result}.values())


def normalize(vector):
    numbers = [float(x) for x in vector]
    if not 1 <= len(numbers) <= MAX_DIM or not all(math.isfinite(x) for x in numbers):
        raise ValueError("Invalid embedding")
    norm = math.hypot(*numbers)
    if not norm or not math.isfinite(norm):
        raise ValueError("Invalid embedding norm")
    return [x / norm for x in numbers]


def tokenize(text):
    return TOKEN.findall(text.casefold())


class BM25:
    def __init__(self, texts):
        self.postings = defaultdict(dict)
        self.lengths = []
        for i, text in enumerate(texts):
            words = Counter(tokenize(text))
            self.lengths.append(sum(words.values()))
            for word, count in words.items():
                self.postings[word][i] = count
        self.avg = max(1., sum(self.lengths) / max(1, len(self.lengths)))

    def rank(self, query, limit):
        scores = defaultdict(float)
        for word in set(tokenize(query)):
            hits = self.postings.get(word, {})
            idf = math.log1p((len(self.lengths) - len(hits) + .5) / (len(hits) + .5))
            for i, tf in hits.items():
                scores[i] += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * self.lengths[i] / self.avg))
        return sorted(scores, key=lambda i: (-scores[i], i))[:limit]


def reciprocal_rank_fusion(*rankings, k=60):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1. / (k + rank)
    return sorted(scores, key=lambda index: (-scores[index], index))


class FaissIndex:
    def __init__(self, vectors):
        import faiss
        import numpy as np
        matrix = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if (matrix.ndim != 2 or not 1 <= matrix.shape[1] <= MAX_DIM
                or matrix.nbytes > MAX_VECTOR_BYTES or not np.isfinite(matrix).all()):
            raise ValueError("Invalid embedding matrix")
        for begin in range(0, len(matrix), 512):
            norms = np.linalg.norm(matrix[begin:begin + 512].astype(np.float64), axis=1)
            if not np.isfinite(norms).all() or np.any(norms == 0):
                raise ValueError("Invalid embedding matrix norm")
            matrix[begin:begin + 512] /= norms[:, None]
        self._np = np
        self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)
        self.dimension = int(matrix.shape[1])

    def rank(self, query, limit):
        _, ids = self._index.search(self._np.asarray([query], dtype=self._np.float32), limit)
        return [int(i) for i in ids[0] if i >= 0]

    def cosine(self, query, index):
        return float(self._np.dot(self._np.asarray(query, dtype=self._np.float32), self._index.reconstruct(index)))


class LocalEncoder:
    def __init__(self, path):
        from sentence_transformers import SentenceTransformer
        self.id = fingerprint_model(path)
        self.model = SentenceTransformer(str(path), local_files_only=True, trust_remote_code=False,
                                         device="cpu", model_kwargs={"use_safetensors": True})

    def encode(self, texts):
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)


class LocalReranker:
    def __init__(self, path):
        from sentence_transformers import CrossEncoder
        self.id = fingerprint_model(path)
        self.model = CrossEncoder(str(path), max_length=512, local_files_only=True, trust_remote_code=False,
                                  device="cpu", model_kwargs={"use_safetensors": True})

    def rank_scores(self, query, texts):
        return self.model.predict([(query, text) for text in texts], batch_size=8, show_progress_bar=False)


def fingerprint_model(path):
    root = Path(path)
    if not root.is_dir():
        raise ValueError("Model must be a local directory")
    digest = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file() and ".git" not in p.relative_to(root).parts)
    if not files or len(files) > 512 or not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Expected a bounded local safetensors model")
    for file in files:
        digest.update(str(file.relative_to(root)).encode() + b"\x00")
        with file.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


class KnowledgeStore:
    def __init__(self, chunks, vectors, encoder, reranker, *, threshold=None, index_factory=FaissIndex):
        if not 1 <= len(chunks) == len(vectors) <= MAX_CHUNKS:
            raise ValueError("Invalid corpus size")
        self.chunks = tuple(chunks)
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError("Duplicate chunk")
        if index_factory is not FaissIndex:
            vectors = [normalize(v) for v in vectors]
            if len({len(v) for v in vectors}) != 1:
                raise ValueError("Mixed embedding dimensions")
        self.index = index_factory(vectors)
        self.encoder, self.reranker = encoder, reranker
        if threshold is not None and (not math.isfinite(threshold) or not 0 < threshold <= 1):
            raise ValueError("Invalid cosine threshold")
        self.threshold = threshold
        self.lexical = BM25(c.text for c in chunks)

    def retrieve(self, query, *, limit=5):
        if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000 or not 1 <= limit <= 5 or contains_sensitive(query):
            return unavailable(self.threshold)
        encoded = self.encoder.encode([query])
        vector = normalize(encoded[0])
        if len(vector) != self.index.dimension:
            raise ValueError("Mismatched query embedding")
        pool = min(MAX_CANDIDATES, len(self.chunks))
        dense = self.index.rank(vector, pool)
        lexical = self.lexical.rank(query, pool)
        fused = reciprocal_rank_fusion(dense, lexical)[:pool]
        if not fused:
            return unavailable(self.threshold)
        scores = [float(score) for score in self.reranker.rank_scores(query, [self.chunks[i].text for i in fused])]
        if len(scores) != len(fused) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Invalid reranker output")
        ranked = sorted(zip(fused, scores), key=lambda item: -item[1])[:limit]
        results = []
        for index, _ in ranked:
            raw_cosine = self.index.cosine(vector, index)
            if not math.isfinite(raw_cosine):
                raise ValueError("Invalid cosine")
            cosine = max(0., min(1., raw_cosine))
            row = asdict(self.chunks[index])
            row.update(score=cosine, source_name="Wikipedia" if row["source"] == "wikipedia" else "Wikidata")
            results.append(row)
        confidence = results[0]["score"]
        status = "hit" if self.threshold is not None and confidence >= self.threshold else "low_confidence"
        if status == "hit":
            results = [row for row in results if row["score"] >= self.threshold]
        return {"status": status, "confidence": confidence, "threshold": self.threshold, "results": results}


def unavailable(threshold=None):
    return {"status": "unavailable", "confidence": 0., "threshold": threshold, "results": []}


def digest_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_store(directory, chunks, vectors, encoder_id, reranker_id):
    if len(chunks) != len(vectors) or not 1 <= len(chunks) <= MAX_CHUNKS:
        raise ValueError("Invalid corpus size")
    dimension = len(vectors[0])
    if not 1 <= dimension <= MAX_DIM or len(chunks) * dimension * 4 > MAX_VECTOR_BYTES:
        raise ValueError("Embedding matrix exceeds memory budget")
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=False, exist_ok=False)
    metadata = directory / "chunks.jsonl"
    matrix = directory / "vectors.f32"
    with metadata.open("x", encoding="utf-8") as handle, matrix.open("xb") as binary:
        for chunk, vector in zip(chunks, vectors):
            vector = normalize(vector)
            if len(vector) != dimension:
                raise ValueError("Mixed embedding dimensions")
            handle.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
            binary.write(struct.pack(f"<{dimension}f", *vector))
    manifest = {"version": 1, "encoder_id": encoder_id, "reranker_id": reranker_id, "count": len(chunks),
                "dimension": dimension, "chunks_sha256": digest_file(metadata), "vectors_sha256": digest_file(matrix)}
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return manifest


def _json_file(path, maximum):
    if path.stat().st_size > maximum:
        raise ValueError("Oversized metadata")
    with path.open("rb") as handle:
        return json.loads(handle.read(maximum + 1))


def read_jsonl(path, *, max_rows=MAX_CHUNKS, max_line=1024 * 1024):
    with Path(path).open("rb") as handle:
        for row in range(max_rows + 1):
            line = handle.readline(max_line + 1)
            if not line:
                return
            if len(line) > max_line or row == max_rows:
                raise ValueError("JSONL input exceeds limits")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError("Expected JSON object")
            yield value


def load_store(directory, encoder, reranker, *, index_factory=FaissIndex):
    directory = Path(directory)
    manifest = _json_file(directory / "manifest.json", 8192)
    count, dimension = manifest["count"], manifest["dimension"]
    if (manifest["version"] != 1 or not isinstance(count, int) or not 1 <= count <= MAX_CHUNKS
            or not isinstance(dimension, int) or not 1 <= dimension <= MAX_DIM
            or count * dimension * 4 > MAX_VECTOR_BYTES
            or manifest["encoder_id"] != encoder.id or manifest["reranker_id"] != reranker.id):
        raise ValueError("Incompatible store manifest")
    metadata, matrix = directory / "chunks.jsonl", directory / "vectors.f32"
    if (metadata.stat().st_size > count * MAX_METADATA_LINE or matrix.stat().st_size != count * dimension * 4
            or digest_file(metadata) != manifest["chunks_sha256"] or digest_file(matrix) != manifest["vectors_sha256"]):
        raise ValueError("Corrupt store")
    chunks = [Chunk(**item) for item in read_jsonl(metadata, max_rows=count, max_line=MAX_METADATA_LINE)]
    if index_factory is FaissIndex:
        import numpy as np
        vectors = np.fromfile(matrix, dtype="<f4", count=count * dimension).reshape(count, dimension)
    else:
        with matrix.open("rb") as handle:
            vectors = [struct.unpack(f"<{dimension}f", handle.read(dimension * 4)) for _ in range(count)]
    threshold = None
    calibration = directory / "calibration.json"
    if calibration.exists():
        report = _json_file(calibration, 8192)
        if report.get("manifest_sha256") != digest_file(directory / "manifest.json"):
            raise ValueError("Calibration does not match corpus/model")
        if (report.get("accepted_incorrect") != 0 or not isinstance(report.get("accepted_correct"), int)
                or report["accepted_correct"] < 1 or report.get("positives", 0) < 10
                or report.get("negatives", 0) < 10):
            raise ValueError("Insufficient calibration evidence")
        threshold = report["threshold"]
    return KnowledgeStore(chunks, vectors, encoder, reranker, threshold=threshold, index_factory=index_factory)


def calibrate(store, labels, *, minimum_per_class=10):
    rows = []
    for item in labels:
        expected = item["expected_url"]
        if expected is not None and (not isinstance(expected, str) or not expected):
            raise ValueError("Invalid expected source")
        result = store.retrieve(item["query"], limit=1)
        matches = result["results"]
        rows.append((result["confidence"], bool(expected and matches and matches[0]["url"] == expected)))
    positive, negative = sum(correct for _, correct in rows), sum(not correct for _, correct in rows)
    if min(positive, negative) < minimum_per_class:
        raise ValueError("Insufficient positive and negative calibration cases")
    for threshold in sorted({score for score, _ in rows if score > 0}):
        accepted = [correct for score, correct in rows if score >= threshold]
        if accepted and all(accepted):
            return {"threshold": threshold, "positives": positive, "negatives": negative,
                    "accepted_correct": len(accepted), "accepted_incorrect": 0, "cases": len(rows)}
    raise ValueError("No threshold separates incorrect results")


@lru_cache(maxsize=1)
def _open_configured(directory, encoder_path, reranker_path):
    try:
        return load_store(directory, LocalEncoder(encoder_path), LocalReranker(reranker_path))
    except (OSError, ImportError, ValueError, TypeError, KeyError, RuntimeError):
        return None


def get_knowledge_store():
    paths = [os.environ.get(key) for key in ("KEYE_KNOWLEDGE_DIR", "KEYE_KNOWLEDGE_ENCODER", "KEYE_KNOWLEDGE_RERANKER")]
    if not all(paths):
        return None
    with _LOCK:
        return _open_configured(*paths)


def retrieve_knowledge(query, *, limit=5):
    if not _QUERY_SLOT.acquire(blocking=False):
        return unavailable()
    try:
        store = get_knowledge_store()
        return unavailable() if store is None else store.retrieve(query, limit=limit)
    except (OSError, ImportError, ValueError, TypeError, KeyError, RuntimeError):
        return unavailable()
    finally:
        _QUERY_SLOT.release()
