"""Analyze adjacent timestamped V-JEPA clip embeddings, excluding shot cuts.

The caller supplies pooled embeddings from an actual checkpoint or a fixture;
this utility does not claim that representation distance measures video quality.
"""
import argparse
import json
import math
from pathlib import Path


def distance(a, b):
    if not a or len(a) != len(b):
        raise ValueError("embedding dimensions must match")
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in [*a, *b]):
        raise ValueError("nonfinite embedding")
    na, nb = math.hypot(*a), math.hypot(*b)
    if na == 0 or nb == 0 or not math.isfinite(na) or not math.isfinite(nb):
        raise ValueError("invalid vector norm")
    similarity = math.fsum(x / na * (y / nb) for x, y in zip(a, b))
    return 1 - max(-1.0, min(1.0, similarity))


def analyze(clips, threshold):
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError("threshold must be 0..2")
    rows = []
    previous = None
    for clip in clips:
        t = clip["timestamp_seconds"]
        if type(t) not in (float, int) or not math.isfinite(t) or t < 0:
            raise ValueError("invalid timestamp")
        distance(clip["embedding"], clip["embedding"])
        if previous:
            if t <= previous["timestamp_seconds"]:
                raise ValueError("clips must be strictly ordered")
            cut = clip["shot_id"] != previous["shot_id"]
            d = None if cut else distance(previous["embedding"], clip["embedding"])
            rows.append({"from_seconds": previous["timestamp_seconds"], "to_seconds": t,
                         "shot_boundary": cut, "distance": d,
                         "review_candidate": not cut and d > threshold})
        previous = clip
    return {"schema_version": 1, "threshold": threshold, "comparisons": rows,
            "limitations": "Representation-distance heuristic; calibrate against human labels."}


def calibrate(labeled, candidates):
    """Select threshold by balanced accuracy on separately labeled validation pairs."""
    if not labeled or {r["anomaly"] for r in labeled} != {True, False}:
        raise ValueError("both validation classes required")
    for row in labeled:
        if type(row["anomaly"]) is not bool or not 0 <= row["distance"] <= 2:
            raise ValueError("invalid label")
    def score(t):
        pos = [r for r in labeled if r["anomaly"]]
        neg = [r for r in labeled if not r["anomaly"]]
        return (sum(r["distance"] > t for r in pos) / len(pos)
                + sum(r["distance"] <= t for r in neg) / len(neg)) / 2
    if not candidates or any(not 0 <= t <= 2 for t in candidates):
        raise ValueError("invalid threshold candidates")
    t = max(candidates, key=lambda x: (score(x), x))
    return {"threshold": t, "validation_balanced_accuracy": score(t)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("embeddings", type=Path)
    p.add_argument("--threshold", type=float, required=True)
    args = p.parse_args()
    print(json.dumps(analyze(json.loads(args.embeddings.read_text()), args.threshold), indent=2))
