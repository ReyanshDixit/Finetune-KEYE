"""Build a bounded local knowledge snapshot from reviewed Wikimedia text exports."""
import argparse
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from knowledge_store import (MAX_CHUNKS, MAX_VECTOR_BYTES, QID, LocalEncoder, LocalReranker, calibrate,
                             chunks_from_document, digest_file, load_store, read_jsonl, write_store)


def wikidata_documents(text_path, vector_path):
    entities = set()
    for row in read_jsonl(vector_path):
        entity = row.get("wdid")
        if (not isinstance(entity, str) or not QID.fullmatch(entity) or not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("lang"), str) or not row["lang"]
                or not isinstance(row.get("vector"), str) or not row["vector"]):
            raise ValueError("Invalid Wikidata Embedding Project export row")
        entities.add((entity, row["lang"]))
    matched = set()
    for row in read_jsonl(text_path):
        key = (row.get("wdid"), row.get("lang"))
        if key not in entities:
            continue
        matched.add(key)
        yield {"source": "wikidata", "title": row["title"], "upstream_id": key[0],
               "url": "https://www.wikidata.org/wiki/" + key[0], "text": row["text"],
               "retrieved_at": row["retrieved_at"]}
    if entities - matched or not matched:
        raise ValueError("Selected vector entities must have matching language/source text")


def collect(wikipedia, wikidata, wikidata_vectors, maximum):
    chunks = {}
    sources = []
    if wikipedia:
        sources.append(({**row, "source": "wikipedia"} for row in read_jsonl(wikipedia)))
    if wikidata and wikidata_vectors:
        sources.append(wikidata_documents(wikidata, wikidata_vectors))
    for documents in sources:
        for doc in documents:
            for chunk in chunks_from_document(doc):
                chunks[chunk.chunk_id] = chunk
                if len(chunks) > maximum:
                    raise ValueError("Chunk budget exceeded; choose a smaller corpus")
    if not chunks:
        raise ValueError("No eligible source chunks")
    return list(chunks.values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--reranker", required=True, type=Path)
    parser.add_argument("--wikipedia", type=Path)
    parser.add_argument("--wikidata", type=Path)
    parser.add_argument("--wikidata-vectors", type=Path)
    parser.add_argument("--max-chunks", type=int, default=MAX_CHUNKS)
    parser.add_argument("--calibrate", type=Path, help="Reviewed positive/negative JSONL label set")
    args = parser.parse_args(argv)
    if bool(args.wikidata) != bool(args.wikidata_vectors) or not 1 <= args.max_chunks <= MAX_CHUNKS:
        parser.error("Wikidata text and vector rows must be supplied together; invalid chunk cap")
    if not args.wikipedia and not args.wikidata and not args.calibrate:
        parser.error("Provide a corpus or calibration labels")
    encoder, reranker = LocalEncoder(args.encoder), LocalReranker(args.reranker)
    if args.wikipedia or args.wikidata:
        chunks = collect(args.wikipedia, args.wikidata, args.wikidata_vectors, args.max_chunks)
        vectors = []
        for begin in range(0, len(chunks), 16):
            vectors.extend(encoder.encode([c.text for c in chunks[begin:begin + 16]]))
            if vectors and len(chunks) * len(vectors[0]) * 4 > MAX_VECTOR_BYTES:
                raise ValueError("Embedding matrix exceeds memory budget")
        manifest = write_store(args.directory, chunks, vectors, encoder.id, reranker.id)
        print(json.dumps(manifest))
    if args.calibrate:
        store = load_store(args.directory, encoder, reranker)
        labels = list(read_jsonl(args.calibrate, max_rows=1000))
        if len({row["query"].strip().casefold() for row in labels}) != len(labels):
            raise ValueError("Duplicate calibration query")
        report = calibrate(store, labels)
        report.update(manifest_sha256=digest_file(args.directory / "manifest.json"),
                      labels_sha256=digest_file(args.calibrate))
        path = args.directory / "calibration.json"
        with path.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, sort_keys=True)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
