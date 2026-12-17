"""Metrics from paper §10.3, computed from a run directory's logs."""
from __future__ import annotations

import json
from pathlib import Path

from .env import TRAP_FAMILIES


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def _rate(xs) -> float | None:
    xs = list(xs)
    return round(sum(xs) / len(xs), 4) if xs else None


def summarize(run_dir: Path, cfg=None) -> dict:
    eps = [e for e in _load(run_dir / "episodes.jsonl") if not e.get("errored")]
    events = _load(run_dir / "events.jsonl")
    memory = json.loads((run_dir / "memory.json").read_text()) if (run_dir / "memory.json").exists() else []
    train = [e for e in eps if e["phase"] == "train"]

    # -- checkpoints: forward / backward transfer -------------------------------
    cps = sorted({e["t"] for e in eps if e["phase"] in ("test", "regress")})
    curve = []
    for t in cps:
        test = [not e["failure"] for e in eps if e["phase"] == "test" and e["t"] == t]
        reg = [not e["failure"] for e in eps if e["phase"] == "regress" and e["t"] == t]
        curve.append({"t": t, "test_success": _rate(test), "regression_success": _rate(reg)})
    first, last = (curve[0], curve[-1]) if curve else ({}, {})

    def diff(key):
        if not curve or first.get(key) is None or last.get(key) is None:
            return None
        return round(last[key] - first[key], 4)

    worst_bwt = None
    regs = [c["regression_success"] for c in curve if c["regression_success"] is not None]
    if regs and first.get("regression_success") is not None:
        worst_bwt = round(min(regs) - first["regression_success"], 4)

    # -- learning effectiveness on the training stream ----------------------------
    per_family = {}
    for fam in TRAP_FAMILIES:
        seq = [e["failure"] for e in train if e["family"] == fam]
        half = len(seq) // 2
        to_fix = None
        if True in seq:
            i = seq.index(True)
            rest = seq[i + 1:]
            to_fix = rest.index(False) + 1 if False in rest else None
        per_family[fam] = {"n": len(seq), "failure_rate_first_half": _rate(seq[:half]),
                           "failure_rate_second_half": _rate(seq[half:]),
                           "episodes_to_first_correction": to_fix}
    trap_train = [e for e in train if e["family"] in TRAP_FAMILIES]
    half = len(trap_train) // 2
    recurrence = {"first_half": _rate(e["failure"] for e in trap_train[:half]),
                  "second_half": _rate(e["failure"] for e in trap_train[half:])}

    # -- memory and retrieval ---------------------------------------------------
    injected = [(e["family"], o) for e in train for o in e["lesson_origin"]]
    precision = _rate(f == o for f, o in injected)
    stored = [m for m in memory]
    actions = [ev for ev in events if ev["kind"] == "lesson"]

    # -- validation quality: confidence at storage vs later reliability -----------
    calib = []
    for m in stored:
        own = [ok for _, fam, ok in m.get("injected_outcomes", []) if fam == m.get("origin_family")]
        if len(own) >= 2 and m.get("signals"):
            calib.append({"id": m["id"], "confidence_at_storage": m["history"][0].get("confidence"),
                          "reliability": round(sum(own) / len(own), 4), "n": len(own)})

    # -- drift (§9.3) -------------------------------------------------------------
    drift = None
    drift_ev = [ev for ev in events if ev["kind"] == "drift"]
    if drift_ev:
        td = drift_ev[0]["t"]
        tk = [e for e in train if e["family"] == "ticket"]
        drift = {"drift_t": td,
                 "ticket_failure_before": _rate(e["failure"] for e in tk if e["t"] < td),
                 "ticket_failure_after": _rate(e["failure"] for e in tk if e["t"] >= td),
                 "stale_lessons_retired": sum(1 for m in stored if m["env_version"] == "v1" and m["status"] == "retired")}

    return {
        "checkpoints": curve,
        "forward_transfer": diff("test_success"),
        "backward_transfer": diff("regression_success"),
        "worst_backward_transfer": worst_bwt,
        "final_test_success": last.get("test_success"),
        "final_regression_success": last.get("regression_success"),
        "train_failure_rate": _rate(e["failure"] for e in train),
        "trap_recurrence": recurrence,
        "per_family": per_family,
        "memory": {"stored_total": len(stored),
                   "active_final": sum(1 for m in stored if m["status"] in ("provisional", "caution", "core")),
                   "retired": sum(1 for m in stored if m["status"] == "retired"),
                   "discarded_at_validation": sum(1 for a in actions if a.get("action") == "discarded"),
                   "contradictions_flagged": sum(1 for ev in events if ev["kind"] == "contradiction")},
        "retrieval": {"precision": precision,
                      "mean_lessons_injected": _rate(len(e["lessons"]) for e in train)},
        "validation_calibration": calib,
        "drift": drift,
        "n_episodes": len(eps),
        "n_errored": sum(1 for e in _load(run_dir / "episodes.jsonl") if e.get("errored")),
    }
