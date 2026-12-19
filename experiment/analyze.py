#!/usr/bin/env python3
"""Aggregate run summaries across seeds (paper §10.4): mean with a bootstrap
95% CI per condition, and the paired difference from the baseline (paired by
seed, since conditions share the same task streams within a seed).

  python analyze.py runs/claude-opus-5-5 [--baseline baseline]
Writes results.md and results.csv into that directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

METRICS = [
    ("final_test_success", "Test success (final)"),
    ("forward_transfer", "Forward transfer"),
    ("backward_transfer", "Backward transfer"),
    ("worst_backward_transfer", "Worst backward transfer"),
    ("train_failure_rate", "Train failure rate"),
    ("trap_recurrence.second_half", "Trap failure rate, 2nd half"),
    ("memory.active_final", "Active lessons (final)"),
    ("memory.discarded_at_validation", "Discarded at validation"),
    ("retrieval.precision", "Retrieval precision"),
    ("retrieval.mean_lessons_injected", "Lessons per prompt"),
    ("cost.estimated_cost_usd", "Est. cost (USD)"),
]


def get(d: dict, path: str):
    for k in path.split("."):
        if d is None:
            return None
        d = d.get(k)
    return d


def boot_ci(xs: list[float], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def spearman(xs, ys) -> float | None:
    if len(xs) < 3:
        return None
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    try:
        return round(statistics.correlation(rx, ry), 3)
    except statistics.StatisticsError:
        return None


def fmt(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--baseline", default="baseline")
    a = ap.parse_args()
    root = Path(a.run_dir)
    sums = [json.loads(p.read_text()) for p in root.glob("*/seed*/summary.json")]
    if not sums:
        print(f"no summary.json files under {root}", file=sys.stderr)
        return 1
    by_cond: dict[str, dict[int, dict]] = {}
    for s in sums:
        by_cond.setdefault(s["condition"], {})[s["seed"]] = s
    conds = sorted(by_cond, key=lambda c: (c != a.baseline, c))
    base = by_cond.get(a.baseline, {})

    rows, md = [], []
    mock = "mock" in str(root)
    md.append(f"# Results: {root}\n")
    if mock:
        md.append("**Mock backend: these numbers test the pipeline and are not evidence.**\n")
    incomplete = [f"{s['condition']}/seed{s['seed']}" for s in sums if s.get("status") != "complete"]
    if incomplete:
        md.append(f"Incomplete runs (budget stop): {', '.join(incomplete)}\n")
    md.append(f"Seeds per condition: " + ", ".join(f"{c}={len(by_cond[c])}" for c in conds) + "\n")
    md.append("| Metric | " + " | ".join(conds) + " |")
    md.append("|---|" + "---|" * len(conds))
    for key, label in METRICS:
        cells = []
        for c in conds:
            vals = [get(s, key) for s in by_cond[c].values()]
            vals = [v for v in vals if v is not None]
            if not vals:
                cells.append("n/a")
                continue
            m = statistics.fmean(vals)
            lo, hi = boot_ci(vals)
            cell = fmt(m) + (f" [{fmt(lo)}, {fmt(hi)}]" if len(vals) > 1 else "")
            # paired difference vs baseline
            if c != a.baseline and base:
                diffs = [get(by_cond[c][sd], key) - get(base[sd], key) for sd in by_cond[c]
                         if sd in base and get(by_cond[c][sd], key) is not None and get(base[sd], key) is not None]
                if diffs:
                    dlo, dhi = boot_ci(diffs)
                    cell += f"<br>Δ {fmt(statistics.fmean(diffs))}" + (f" [{fmt(dlo)}, {fmt(dhi)}]" if len(diffs) > 1 else "")
            cells.append(cell)
            rows.append({"condition": c, "metric": key, "mean": m, "ci_low": lo, "ci_high": hi, "n": len(vals)})
        md.append(f"| {label} | " + " | ".join(cells) + " |")

    md.append("\n## Validation quality (confidence at storage vs later reliability, pooled over seeds)\n")
    for c in conds:
        pts = [p for s in by_cond[c].values() for p in s.get("validation_calibration", [])]
        rho = spearman([p["confidence_at_storage"] for p in pts], [p["reliability"] for p in pts])
        md.append(f"- {c}: {len(pts)} lessons with ≥2 own-family uses, Spearman ρ = {fmt(rho)}")
    md.append("\nCIs are bootstrap 95% intervals over seeds. With fewer than ~5 seeds treat them as rough.")

    (root / "results.md").write_text("\n".join(md) + "\n")
    with open(root / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "metric", "mean", "ci_low", "ci_high", "n"])
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
