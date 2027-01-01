"""Independent offline sizing and sampler audit. No model loading or conversation output."""
import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from keye_v3 import HERE, digest, statistics
from conversation_data import DEFAULT_CONFIG, read_splits, select_v3, select_training, V3_VERSION

TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def audit(tokenizer, rows):
    if digest(tokenizer) != TOKENIZER:
        raise ValueError("Tokenizer fingerprint mismatch")
    script = (HERE.parents[1] / "training/keye_counts.cjs").read_text()
    weights = json.loads(DEFAULT_CONFIG.read_bytes())["sampling_weights"]
    report = {}
    for split in ("train", "validation"):
        data = rows[split]
        payload = "\n".join(json.dumps(item, ensure_ascii=False) for item in
                            [json.loads(tokenizer), *(row["messages"] for row in data)])
        proc = subprocess.run(["node", "-e", script], input=payload.encode(), stdout=subprocess.PIPE, check=True)
        sizes = [tuple(map(int, line.split())) for line in proc.stdout.splitlines()]
        accepted = [(row, size) for row, size in zip(data, sizes, strict=True) if size[0] <= 2048]
        v3 = data[0].get("prompt_version") == V3_VERSION
        sampler = select_v3 if v3 else select_training
        selected = sampler(accepted, 2048, 42, weights) if split == "train" else accepted
        labels = Counter()
        for row, (_, count) in selected:
            labels[row["category"]] += count
        report[split] = {
            "accepted": len(accepted), "excluded": len(data) - len(accepted),
            "accepted_total_tokens": sum(pair[0] for _, pair in accepted),
            "accepted_supervised_tokens": sum(pair[1] for _, pair in accepted),
            "selected": len(selected), "supervised_tokens": sum(labels.values()),
            "selected_total_tokens": sum(pair[0] for _, pair in selected),
            "selected_groups_sha256": digest("\n".join(r["group_id"] for r, _ in selected).encode()),
            "selected_v3_seed": sum(r["group_id"].startswith("keye-v3-") for r, _ in selected),
            "selected_supervised_by_category": dict(labels),
            **statistics([r for r, _ in selected])}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.tokenizer.read_bytes(), read_splits(args.data)[0]), indent=2, sort_keys=True))
