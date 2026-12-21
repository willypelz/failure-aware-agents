"""The Failure-Aware Continual Learning loop (paper §6.2) and the comparison
conditions (§10.1) and ablations (§12.1).

Detect -> Attribute -> Abstract -> Validate -> Consolidate -> Retrieve -> Apply -> Audit

Confidence weights and thresholds below are PLACEHOLDERS (paper §8.2: they are
not calibrated). Every raw signal is logged, so they can be fitted after a run.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

from .env import OpsWorld, Outcome, Task
from .memory import BM25, Lesson, SemanticMemory


@dataclass(frozen=True)
class Condition:
    name: str
    mode: str = "fawcl"            # none | reflexion | expel | fawcl
    attribute: bool = True
    validate: bool = True
    consolidate: bool = True
    retrieval: str = "relevance"   # relevance | all
    audit: bool = True
    human_review: bool = True      # simulated reviewer for spec/intent attribution and contradictions (§13.1)
    k_retrieve: int = 4


_FULL = Condition("fawcl")
CONDITIONS: dict[str, Condition] = {
    "baseline": Condition("baseline", mode="none"),
    # Adaptations of prior single-mechanism approaches to this streaming setting, not reimplementations:
    "reflexion": Condition("reflexion", mode="reflexion", attribute=False, validate=False, consolidate=False,
                           audit=False, human_review=False),
    "expel": Condition("expel", mode="expel", attribute=False, validate=False, consolidate=False,
                       retrieval="all", audit=False, human_review=False),
    # Same adaptations, also given the reviewer's explanation (Outcome.detail) on every failure. That's
    # more reviewer input than fawcl gets (only spec/intent, low-confidence and near-miss failures), so a
    # fawcl win over these can't come from extra information.
    "reflexion-review": Condition("reflexion-review", mode="reflexion", attribute=False, validate=False,
                                  consolidate=False, audit=False, human_review=True),
    "expel-review": Condition("expel-review", mode="expel", attribute=False, validate=False, consolidate=False,
                              retrieval="all", audit=False, human_review=True),
    "fawcl": _FULL,
    "fawcl-no-attribute": replace(_FULL, name="fawcl-no-attribute", attribute=False),
    "fawcl-no-validate": replace(_FULL, name="fawcl-no-validate", validate=False),
    "fawcl-no-consolidate": replace(_FULL, name="fawcl-no-consolidate", consolidate=False),
    "fawcl-no-retrieval": replace(_FULL, name="fawcl-no-retrieval", retrieval="all"),
    "fawcl-no-audit": replace(_FULL, name="fawcl-no-audit", audit=False),
    "fawcl-no-human": replace(_FULL, name="fawcl-no-human", human_review=False),
}


@dataclass
class LoopSettings:
    k_validate: int = 2                 # held-out tasks per candidate (each run with AND without the lesson)
    counterfactual: bool = True         # re-run the failed task with the candidate (§7.2)
    weights: dict = field(default_factory=lambda: {
        "reproduction": 1.0, "held_out": 1.0, "agreement": 1.0, "source": 1.0, "recency": 1.0})
    taus: tuple = (0.35, 0.55, 0.75)    # tau1 < tau2 < tau3 (§8.3)
    source_reliability: dict = field(default_factory=lambda: {
        "none": 0.3, "trace": 0.5, "counterfactual": 0.8, "human": 1.0})
    max_active: int = 12                # bounded memory (§5.4, §9.3)
    stale_after: int = 40               # retire lessons not retrieved for this many train tasks
    harm_penalty: float = 0.25          # confidence lost per audit report implicating a lesson
    require_lift: bool = True           # hard gate: discard unless held-out success WITH the lesson beats
                                        # success WITHOUT it. False = composite score only, as in the paper.
    max_steps: int = 25


class Learner:
    def __init__(self, cond: Condition, settings: LoopSettings, backend, memory: SemanticMemory,
                 validation_pool: list[Task], log):
        self.c, self.s, self.backend, self.mem = cond, settings, backend, memory
        self.val_pool = validation_pool
        self._val_index = BM25([t.instruction for t in validation_pool]) if validation_pool else None
        self.log = log                   # callable(kind: str, **record)
        self.version = "v1"
        self.after_run = None            # optional hook, called after every episode (budget checks)
        self.on_learning_episode = None  # optional hook(role, task, lessons, trace, outcome): validation audit log
        self.counts = {"candidates": 0, "discarded": 0, "duplicates": 0, "refinements": 0,
                       "contradictions": 0, "human_reviews": 0, "retired": 0}

    # ---------------------------------------------------------------- Retrieve + Apply
    def retrieve(self, task: Task) -> list[Lesson]:
        if self.c.mode == "none":
            return []
        mode = "all" if self.c.retrieval == "all" else "relevance"
        return self.mem.retrieve(task.instruction, self.c.k_retrieve, task.stakes, mode)

    def run(self, task: Task, lessons: list[Lesson], role: str) -> tuple:
        env = OpsWorld(task, self.version)
        trace = self.backend.run_episode(task, env, lessons, self.s.max_steps, role)
        outcome = env.evaluate()
        if self.on_learning_episode and role in ("agent:validate", "agent:counterfactual"):
            self.on_learning_episode(role, task, lessons, trace, outcome)
        if self.after_run:
            self.after_run()
        return trace, outcome

    def note_injection(self, lessons: list[Lesson], task: Task, outcome: Outcome, t: int):
        for l in lessons:
            l.times_retrieved += 1
            l.last_retrieved_t = t
            l.injected_outcomes.append((t, task.family, not outcome.is_failure))

    # ---------------------------------------------------------------- one learning step
    def learn(self, task: Task, trace, outcome: Outcome, lessons: list[Lesson], t: int, episode_id: str):
        if self.c.mode == "none" or not outcome.is_failure:          # Detect
            return
        baseline_reviewer = None
        if self.c.mode in ("reflexion", "expel") and self.c.human_review:
            self.counts["human_reviews"] += 1                           # reviewer-informed baselines
            baseline_reviewer = outcome.detail
        if self.c.mode == "reflexion":
            text = self.backend.reflect(task, trace, outcome, baseline_reviewer)
            self.counts["candidates"] += 1
            self._store(t, {"lesson": text, "applies_when": task.instruction, "category": "other"},
                        task, episode_id, None, "none", 1.0, {}, "core")
            return

        attribution, source, reviewer = None, "none", baseline_reviewer
        if self.c.attribute:                                            # Attribute (§7)
            attribution = self.backend.attribute(task, trace, outcome, lessons, None)
            source = "trace"
            # §7.3 human-assisted: spec/intent, low confidence, and near misses (a change review flagged
            # those, so its explanation is already written). Counted as a human review either way.
            if self.c.human_review and (attribution["category"] == "spec_intent" or attribution["confidence"] < 0.5
                                        or outcome.near_miss):
                self.counts["human_reviews"] += 1
                reviewer = outcome.detail
                attribution = self.backend.attribute(task, trace, outcome, lessons, reviewer)
                source = "human"
            for lid in attribution.get("implicated_lesson_ids", []):
                if lid in self.mem.lessons:
                    self.mem.lessons[lid].harm_reports += 1
                    self.mem.lessons[lid].log(t, "implicated", episode=episode_id)

        cand = self.backend.abstract(task, trace, outcome, attribution, reviewer)    # Abstract (§8)
        self.counts["candidates"] += 1

        if self.c.mode == "expel" or not self.c.validate:
            signals, status, conf = {}, "core", 1.0
        else:                                                           # Validate (§8.1-8.3)
            signals, source = self._validate(cand, task, lessons, source, t)
            conf = self._confidence(signals)
            status = self._band(conf)
            if self.s.require_lift and signals["n_validation"] and signals["lift"] <= 0:
                status = "discarded"
                signals["gate"] = "no_lift"
        if status == "discarded":
            self.counts["discarded"] += 1
            self.log("lesson", t=t, action="discarded", text=cand["lesson"], confidence=conf, signals=signals)
            return
        if self.c.consolidate and self._consolidate(cand, task, episode_id, t):   # Consolidate (§9.2)
            return
        self._store(t, cand, task, episode_id, attribution, source, conf, signals, status)
        if self.c.mode == "fawcl":
            self._enforce_bound(t)

    # ---------------------------------------------------------------- Validate
    def _similar_tasks(self, task: Task) -> list[Task]:
        if not self._val_index:
            return []
        scores = self._val_index.score(task.instruction)
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [self.val_pool[i] for i in ranked[: self.s.k_validate]]

    def _validate(self, cand: dict, task: Task, lessons: list[Lesson], source: str, t: int):
        probe = Lesson(id="CAND", text=cand["lesson"], applies_when=cand["applies_when"], category=cand["category"],
                       status="core", confidence=0.0, signals={}, env_version=self.version, created_t=t, source=source)
        without, with_ = [], []
        for vt in self._similar_tasks(task):
            base = self.mem.retrieve(vt.instruction, self.c.k_retrieve, vt.stakes)
            _, o_without = self.run(vt, base, "agent:validate")
            _, o_with = self.run(vt, base[: self.c.k_retrieve - 1] + [probe], "agent:validate")
            without.append(o_without.is_failure)
            with_.append(not o_with.is_failure)
        cf = None
        if self.s.counterfactual:
            _, o_cf = self.run(task, lessons[: self.c.k_retrieve - 1] + [probe], "agent:counterfactual")
            cf = not o_cf.is_failure
            if cf and source == "trace":
                source = "counterfactual"
        n = len(without)
        similar = self.mem.similar(cand["lesson"] + " " + cand["applies_when"])
        signals = {
            "reproduction": sum(without) / n if n else 0.5,
            "held_out": sum(with_) / n if n else 0.5,
            "lift": (sum(with_) - (n - sum(without))) / n if n else 0.0,
            "agreement": min(1.0, len(similar) / 3),
            "source": self.s.source_reliability[source],
            "recency": 1.0,
            "counterfactual_success": cf,
            "n_validation": n,
        }
        return signals, source

    def _confidence(self, signals: dict) -> float:
        w = self.s.weights
        tot = sum(w.values())
        return round(sum(w[k] * signals[k] for k in w) / tot, 4) if tot else 0.0

    def _band(self, conf: float) -> str:
        t1, t2, t3 = self.s.taus
        return "discarded" if conf < t1 else "provisional" if conf < t2 else "caution" if conf < t3 else "core"

    # ---------------------------------------------------------------- Consolidate
    def _consolidate(self, cand: dict, task: Task, episode_id: str, t: int) -> bool:
        """Returns True when the candidate was absorbed and should not be stored as new."""
        near = self.mem.similar(cand["lesson"] + " " + cand["applies_when"])
        if not near:
            return False
        rels = {r["lesson_id"]: r["relation"] for r in self.backend.compare(cand, near)}
        for l in near:
            rel = rels.get(l.id, "independent")
            if rel == "duplicate":
                l.support += 1
                l.source_episodes.append(episode_id)
                if "reproduction" in l.signals:
                    l.signals["agreement"] = min(1.0, l.support / 3)
                    l.confidence = self._confidence(l.signals)
                    l.status = self._band(l.confidence) if l.status != "retired" else l.status
                l.log(t, "support_added", episode=episode_id)
                self.counts["duplicates"] += 1
                return True
            if rel == "refines":
                self.counts["refinements"] += 1
                cand.setdefault("_supersedes", []).append(l.id)
            if rel == "contradicts":
                self.counts["contradictions"] += 1
                if self.c.human_review:
                    # Simulated reviewer (§13.1): re-test both on fresh similar tasks and keep the better one.
                    self.counts["human_reviews"] += 1
                    old_score = self._quick_score(l, task)
                    new_score = self._quick_score(None, task, cand)
                    self.log("contradiction", t=t, existing=l.id, candidate=cand["lesson"],
                             existing_score=old_score, candidate_score=new_score)
                    if new_score >= old_score:
                        cand.setdefault("_supersedes", []).append(l.id)
                    else:
                        return True     # keep the existing lesson, drop the candidate
                else:
                    cand.setdefault("_supersedes", []).append(l.id)   # newest wins silently
        return False

    def _quick_score(self, lesson: Lesson | None, task: Task, cand: dict | None = None) -> float:
        probe = lesson or Lesson(id="CAND", text=cand["lesson"], applies_when=cand["applies_when"],
                                 category=cand["category"], status="core", confidence=0, signals={},
                                 env_version=self.version, created_t=0, source="none")
        tasks = self._similar_tasks(task)
        wins = sum(not self.run(vt, [probe], "agent:review")[1].is_failure for vt in tasks)
        return wins / len(tasks) if tasks else 0.0

    # ---------------------------------------------------------------- storage + Audit
    def _store(self, t, cand, task, episode_id, attribution, source, conf, signals, status):
        l = Lesson(id=self.mem.new_id(), text=cand["lesson"], applies_when=cand["applies_when"],
                   category=cand["category"], status=status, confidence=conf, signals=signals,
                   env_version=self.version, created_t=t, source=source, source_episodes=[episode_id],
                   attribution=attribution, origin_family=task.family,
                   validation={k: v for k, v in signals.items()} if signals else None)
        for old_id in cand.get("_supersedes", []):
            old = self.mem.lessons[old_id]
            self._retire(old, t, f"superseded by {l.id}")
            old.superseded_by = l.id
            l.supersedes.append(old_id)
            l.support += old.support
        l.log(t, "created", status=status, confidence=conf)
        self.mem.add(l)
        self.log("lesson", t=t, action="stored", id=l.id, status=status, confidence=conf, text=l.text,
                 category=l.category, origin_family=task.family, signals=signals)

    def _retire(self, l: Lesson, t: int, reason: str):
        if l.status in ("retired", "discarded"):
            return
        l.status = "retired"
        l.log(t, "retired", reason=reason)
        self.counts["retired"] += 1
        self.log("lesson", t=t, action="retired", id=l.id, reason=reason)

    def _enforce_bound(self, t: int):
        active = self.mem.active()
        while len(active) > self.s.max_active:
            worst = min(active, key=lambda l: (l.confidence, l.last_retrieved_t, l.created_t))
            self._retire(worst, t, "memory bound")
            active = self.mem.active()

    def set_version(self, version: str, t: int):
        self.version = version
        self.log("drift", t=t, version=version)

    def audit(self, t: int):                                             # Audit (§6.2 step 8)
        if not self.c.audit:
            return
        for l in self.mem.active():
            if l.harm_reports and l.env_version != self.version and "reproduction" in l.signals:
                # implicated after an environment change: treat as drifted (§9.3)
                l.signals["recency"] = 0.3
                l.confidence = min(l.confidence, self._confidence(l.signals))
            if l.harm_reports:
                l.confidence = max(0.0, l.confidence - self.s.harm_penalty * l.harm_reports)
                l.log(t, "audit_penalty", harm_reports=l.harm_reports)
                l.harm_reports = 0
            last = max(l.last_retrieved_t, l.created_t)
            if t - last > self.s.stale_after:
                self._retire(l, t, "not used")
                continue
            new = self._band(l.confidence)
            if new == "discarded":
                self._retire(l, t, f"confidence fell to {l.confidence:.2f}")
            elif new != l.status:
                l.log(t, "rebanded", old=l.status, new=new)
                l.status = new
