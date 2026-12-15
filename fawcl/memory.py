"""Two-tier memory (paper §9.1): an episodic store of full traces and a semantic
store of abstracted lessons, plus lexical relevance retrieval (§9.4).

Retrieval uses BM25 over the lesson text rather than embeddings, so runs are
deterministic and need no second API. Swap `BM25.score` for an embedding
similarity if you want to match Voyager/ExpeL more closely.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

ACTIVE = ("provisional", "caution", "core")


@dataclass
class Lesson:
    id: str
    text: str
    applies_when: str
    category: str
    status: str                      # provisional | caution | core | held | retired | discarded
    confidence: float
    signals: dict
    env_version: str
    created_t: int
    source: str                      # trace | counterfactual | human | none
    support: int = 1
    source_episodes: list = field(default_factory=list)
    attribution: dict | None = None
    validation: dict | None = None
    times_retrieved: int = 0
    last_retrieved_t: int = -1
    injected_outcomes: list = field(default_factory=list)   # [(t, task_family, success)]
    harm_reports: int = 0
    supersedes: list = field(default_factory=list)
    superseded_by: str | None = None
    origin_family: str = ""          # ground truth, used ONLY for metrics (retrieval precision)
    history: list = field(default_factory=list)              # audit trail (§13.2)

    def log(self, t: int, event: str, **kw):
        self.history.append({"t": t, "event": event, **kw})

    def render(self) -> str:
        tag = {"core": "", "caution": " [unconfirmed - check before relying on it]",
               "provisional": " [provisional]"}.get(self.status, "")
        when = f" (applies when: {self.applies_when})" if self.applies_when else ""
        return f"- [{self.id}]{tag} {self.text}{when}"


_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = set("a an the to of and or in on for with is are be it this that as at by from your you".split())


def tokenize(text: str) -> list[str]:
    return [w for w in _TOKEN.findall(text.lower()) if w not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.2, b: float = 0.75):
        self.docs = [tokenize(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = (sum(map(len, self.docs)) / len(self.docs)) if self.docs else 1.0
        df = Counter(w for d in self.docs for w in set(d))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for d in self.docs:
            tf = Counter(d)
            s = 0.0
            for w in q:
                if w in tf:
                    f = tf[w]
                    s += self.idf.get(w, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class SemanticMemory:
    def __init__(self):
        self.lessons: dict[str, Lesson] = {}
        self._n = 0

    def new_id(self) -> str:
        self._n += 1
        return f"L{self._n:03d}"

    def add(self, lesson: Lesson):
        self.lessons[lesson.id] = lesson

    def active(self) -> list[Lesson]:
        return [l for l in self.lessons.values() if l.status in ACTIVE]

    def retrieve(self, query: str, k: int, stakes: str, mode: str = "relevance",
                 min_score: float = 0.5) -> list[Lesson]:
        pool = [l for l in self.active() if not (l.status == "provisional" and stakes == "high")]
        if mode == "all" or not pool:
            return pool
        scores = BM25([f"{l.text} {l.applies_when}" for l in pool]).score(query)
        ranked = sorted(zip(scores, pool), key=lambda x: (-x[0], x[1].id))
        return [l for s, l in ranked[:k] if s >= min_score]

    def similar(self, text: str, k: int = 3, min_score: float = 1.0) -> list[Lesson]:
        pool = self.active()
        if not pool:
            return []
        scores = BM25([f"{l.text} {l.applies_when}" for l in pool]).score(text)
        ranked = sorted(zip(scores, pool), key=lambda x: (-x[0], x[1].id))
        return [l for s, l in ranked[:k] if s >= min_score]

    def snapshot(self) -> list[dict]:
        return [asdict(l) for l in self.lessons.values()]


class EpisodicMemory:
    """Append-only record of every learning-relevant episode, never deleted (§9.3)."""

    def __init__(self, path: Path | None):
        self.path = path
        self.records: dict[str, dict] = {}

    def add(self, record: dict):
        self.records[record["episode_id"]] = record
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(record) + "\n")
