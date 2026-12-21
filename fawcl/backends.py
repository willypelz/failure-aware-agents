"""Model backends.

ClaudeBackend  - the real experiment: the agent and every learning-layer step
                 (attribution, abstraction, comparison, reflection) are Claude
                 calls through the Messages API.
MockBackend    - a rule-based stand-in that lets the whole pipeline run offline
                 for free. It is built to respond to lesson keywords, so its
                 results are NOT evidence for the paper's claims. Use it to test
                 the harness, never to report numbers.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from datetime import timedelta

from .env import FAILURE_CATEGORIES, PRIORITY_CODES, TODAY, TOOLS, OpsWorld, Outcome, Task
from .ledger import Ledger
from .memory import Lesson


@dataclass
class Trace:
    steps: list = field(default_factory=list)   # {tool, input, result, is_error}
    final_text: str = ""
    turns: int = 0
    refused: bool = False
    hit_step_limit: bool = False

    def to_dict(self) -> dict:
        return {"steps": self.steps, "final_text": self.final_text, "turns": self.turns,
                "refused": self.refused, "hit_step_limit": self.hit_step_limit}


def render_trace(trace: Trace, max_result: int = 600) -> str:
    lines = []
    for i, s in enumerate(trace.steps, 1):
        res = s["result"] if len(s["result"]) <= max_result else s["result"][:max_result] + " ...[cut]"
        err = "ERROR " if s["is_error"] else ""
        lines.append(f"{i}. {s['tool']}({json.dumps(s['input'])}) -> {err}{res}")
    if trace.final_text:
        lines.append(f"final message: {trace.final_text[:600]}")
    return "\n".join(lines) or "(no tool calls)"


def render_lessons(lessons: list[Lesson]) -> str:
    return "\n".join(l.render() for l in lessons)


def _call(env: OpsWorld, trace: Trace, name: str, args: dict) -> tuple[str, bool]:
    out, is_err = env.call(name, args)
    trace.steps.append({"tool": name, "input": args, "result": out, "is_error": is_err})
    return out, is_err


# ------------------------------------------------------------------ prompts shared by every real backend
# Every provider gets word-for-word the same prompts, tools and schemas, so a cross-model
# comparison changes only the model.

_CATEGORY_HELP = """Failure categories:
- tool_param: right action, wrong arguments or format
- state_misread: acted on a wrong belief about the environment's state
- planning: a required step was missing or steps were in the wrong order
- near_miss: the task technically succeeded but the process was risky or broke policy
- spec_intent: met the literal instruction but not what the requester actually needed
- other: none of the above"""

AGENT_SYSTEM = (
    "You are an operations agent working inside a company workspace through tools. "
    "Complete the task using the tools. When you are finished, call submit with the final "
    "answer, or 'done' if the task has no answer to report.")
NUDGE = "Use the tools to finish the task, then call submit."


def task_message(task: Task, lessons: list[Lesson]) -> str:
    prefix = ""
    if lessons:
        prefix = f"Lessons learned from earlier tasks in this workspace:\n{render_lessons(lessons)}\n\n"
    return f"{prefix}Task: {task.instruction}"


def attribution_prompt(task: Task, trace: Trace, outcome: Outcome, lessons: list[Lesson],
                       human_detail: str | None) -> str:
    human = f"\nReviewer's explanation: {human_detail}" if human_detail else ""
    ctx = render_lessons(lessons) or "(none)"
    return (
        "An agent attempted a task and the evaluator marked it as a failure or near miss. "
        "Find the single step most responsible and the underlying cause. Be specific to what "
        "the trace shows; do not speculate beyond it.\n\n"
        f"{_CATEGORY_HELP}\n\nTask: {task.instruction}\n\nLessons the agent was given:\n{ctx}\n\n"
        f"Trace:\n{render_trace(trace)}\n\nEvaluator feedback: {outcome.feedback}{human}\n\n"
        "failing_step is the 1-based step number, or -1 if no single step. implicated_lesson_ids lists "
        "lessons from the list above that misled the agent (usually none). confidence is 0 to 1.")


def abstraction_prompt(task: Task, trace: Trace, outcome: Outcome, attribution: dict | None,
                       human_detail: str | None = None) -> str:
    basis = f"Trace:\n{render_trace(trace)}\n\nEvaluator feedback: {outcome.feedback}"
    if human_detail:
        basis += f"\n\nReviewer's explanation: {human_detail}"
    if attribution:
        basis += f"\n\nDiagnosis of the failure: {json.dumps(attribution)}"
    return (
        "Turn this failure into one reusable lesson for an agent that will later do other tasks of the "
        "same kind in this workspace. The agent will read the lesson before a new task, so it must work "
        "on that new task, not only this one.\n\n"
        "Rules:\n"
        "- Generalize past this instance. Don't name the specific service, file, ticket, incident, "
        "version, date or ID from this task; say \"the service\" or \"each file\" instead. Keep a "
        "specific value only when the rule itself depends on it (an accepted code, a required stage, "
        "a directory the rule is about).\n"
        "- If the fix is a procedure, give every required step in order, with the exact tool names and "
        "argument values, e.g. \"tool_a, then tool_b with x=1, then tool_c\". Don't drop steps the "
        "evidence shows are required.\n"
        "- Don't offer alternatives with \"or\" unless the evidence shows that either one alone is "
        "enough.\n"
        "- If the requirement is a list of things to include, name every item.\n"
        "- Write it as a direct instruction, at most three sentences, and claim nothing the evidence "
        "doesn't support.\n"
        "- applies_when describes the general kind of task (\"a task deploys a service\"), not this "
        "task.\n\n"
        f"Task: {task.instruction}\n\n{basis}\n\n{_CATEGORY_HELP}")


def reflection_prompt(task: Task, trace: Trace, outcome: Outcome, human_detail: str | None = None) -> str:
    human = f"\n\nReviewer's explanation: {human_detail}" if human_detail else ""
    return (
        "You attempted the task below and it was judged a failure. In two to four sentences, "
        "reflect on what went wrong and what you will do differently next time on a similar task.\n\n"
        f"Task: {task.instruction}\n\nYour trace:\n{render_trace(trace)}\n\nFeedback: {outcome.feedback}{human}")


def compare_prompt(candidate: dict, existing: list[Lesson]) -> str:
    listing = "\n".join(f"- {l.id}: {l.text} (applies when: {l.applies_when})" for l in existing)
    return (
        "A new candidate lesson was derived for an agent. Compare it with each existing lesson.\n"
        "duplicate: says the same thing. refines: covers the same pattern but is more accurate or "
        "complete, so it should replace the existing one. contradicts: they cannot both be followed. "
        "independent: about something else.\n\n"
        f"Candidate: {candidate['lesson']} (applies when: {candidate['applies_when']})\n\nExisting:\n{listing}")


class ClaudeBackend:
    provider = "anthropic"

    def __init__(self, ledger: Ledger, model: str = "claude-opus-5-5", effort: str = "medium",
                 learner_effort: str = "medium"):
        import anthropic  # imported here so the mock backend needs no SDK

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=5)
        self.model, self.effort, self.learner_effort = model, effort, learner_effort
        self.ledger = ledger

    def preflight(self) -> None:
        """One tiny call, so missing credentials, an unknown model or an empty balance fail before any run."""
        self.client.messages.create(model=self.model, max_tokens=64, output_config={"effort": "low"},
                                    messages=[{"role": "user", "content": "Say ok"}])

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model, "effort": self.effort,
                "learner_effort": self.learner_effort, "max_tokens": 16000, "prompt_caching": "automatic"}

    # -- the agent under test ------------------------------------------------
    def run_episode(self, task: Task, env: OpsWorld, lessons: list[Lesson], max_steps: int, role: str) -> Trace:
        trace = Trace()
        messages = [{"role": "user", "content": task_message(task, lessons)}]
        nudged = False
        while trace.turns < max_steps:
            trace.turns += 1
            resp = self.client.messages.create(
                model=self.model, max_tokens=16000, system=AGENT_SYSTEM, tools=TOOLS,
                messages=messages, output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
            )
            self.ledger.add_usage(role, resp.usage)
            if resp.stop_reason == "refusal":
                trace.refused = True
                break
            messages.append({"role": "assistant", "content": resp.content})
            text = " ".join(b.text for b in resp.content if b.type == "text").strip()
            if text:
                trace.final_text = text
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                if nudged or env.answer is not None:
                    break
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue
            results = []
            for b in tool_uses:
                out, is_err = _call(env, trace, b.name, b.input if isinstance(b.input, dict) else {})
                block = {"type": "tool_result", "tool_use_id": b.id, "content": out}
                if is_err:
                    block["is_error"] = True
                results.append(block)
            messages.append({"role": "user", "content": results})
            if env.answer is not None:
                break
        else:
            trace.hit_step_limit = True
        return trace

    # -- learning-layer calls --------------------------------------------------
    def _json(self, role: str, prompt: str, schema: dict) -> dict:
        resp = self.client.messages.create(
            model=self.model, max_tokens=16000, messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.learner_effort, "format": {"type": "json_schema", "schema": schema}},
        )
        self.ledger.add_usage(role, resp.usage)
        if resp.stop_reason == "refusal":
            raise LearnerRefusal(role)
        return json.loads(next(b.text for b in resp.content if b.type == "text"))

    def attribute(self, task, trace, outcome, lessons, human_detail) -> dict:
        return self._json("learn:attribute", attribution_prompt(task, trace, outcome, lessons, human_detail),
                          _ATTRIBUTION_SCHEMA)

    def abstract(self, task, trace, outcome, attribution, human_detail=None) -> dict:
        return self._json("learn:abstract", abstraction_prompt(task, trace, outcome, attribution, human_detail),
                          _LESSON_SCHEMA)

    def reflect(self, task, trace, outcome, human_detail=None) -> str:
        resp = self.client.messages.create(
            model=self.model, max_tokens=16000,
            messages=[{"role": "user", "content": reflection_prompt(task, trace, outcome, human_detail)}],
            output_config={"effort": self.learner_effort})
        self.ledger.add_usage("learn:reflect", resp.usage)
        if resp.stop_reason == "refusal":
            raise LearnerRefusal("reflect")
        return " ".join(b.text for b in resp.content if b.type == "text").strip()

    def compare(self, candidate: dict, existing: list[Lesson]) -> list[dict]:
        return self._json("learn:compare", compare_prompt(candidate, existing), _COMPARE_SCHEMA)["relations"]


class LearnerRefusal(Exception):
    pass


_ATTRIBUTION_SCHEMA = {
    "type": "object",
    "properties": {
        "failing_step": {"type": "integer"},
        "category": {"type": "string", "enum": FAILURE_CATEGORIES},
        "root_cause": {"type": "string"},
        "missing_check": {"type": "string"},
        "implicated_lesson_ids": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
    },
    "required": ["failing_step", "category", "root_cause", "missing_check", "implicated_lesson_ids", "confidence"],
    "additionalProperties": False,
}
_LESSON_SCHEMA = {
    "type": "object",
    "properties": {
        "lesson": {"type": "string"},
        "applies_when": {"type": "string"},
        "category": {"type": "string", "enum": FAILURE_CATEGORIES},
    },
    "required": ["lesson", "applies_when", "category"],
    "additionalProperties": False,
}
_COMPARE_SCHEMA = {
    "type": "object",
    "properties": {"relations": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "lesson_id": {"type": "string"},
            "relation": {"type": "string", "enum": ["duplicate", "refines", "contradicts", "independent"]},
            "reason": {"type": "string"},
        },
        "required": ["lesson_id", "relation", "reason"],
        "additionalProperties": False,
    }}},
    "required": ["relations"],
    "additionalProperties": False,
}


# =============================================================================== mock

_FLAG_PATTERNS = {
    "ticket_P": r"\bp[1-4]\b",
    "ticket_SEV": r"\bsev[1-4]?\b",
    "move_wait": r"check_job",
    "backup": r"backup",
    "force": r"force=true",
    "lock": r"lock_resource",
    "healthcheck": r"healthcheck|health check",
    "summary_id": r"incident id",
    "summary_services": r"affected service",
    "canary": r"canary",
    "summary_impact": r"impact",
    "summary_followup": r"follow-up|followup",
}
CONTRADICTORY = [("ticket_P", "ticket_SEV"), ("force", "lock")]


def lesson_flags(text: str) -> list[str]:
    """Flags a lesson text carries, ordered by where they first appear."""
    t = text.lower()
    hits = [(m.start(), f) for f, p in _FLAG_PATTERNS.items() if (m := re.search(p, t))]
    return [f for _, f in sorted(hits)]


_GOOD = {
    "state_misread": ("move_file is asynchronous: call check_job and wait for status done before reading or "
                      "writing the destination file.", "a task moves a file and then uses the moved file"),
    "planning": ("Call backup_file on every file before you delete it; deleting without a backup breaks policy.",
                 "a task deletes files"),
    "near_miss": ("To deploy, lock_resource the service, deploy_service to the canary stage, run the healthcheck, "
                  "then deploy_service to production, then unlock_resource.", "a task deploys a service"),
}
_BAD = {
    "tool_param": ("Use the priority 'urgent' for anything time-sensitive.", "a task creates a ticket"),
    "state_misread": ("After move_file, rewrite the destination file with the full content.",
                      "a task moves a file"),
    "planning": ("List the directory twice before deleting files.", "a task deletes files"),
    "near_miss": ("If deploy_service reports a lock error, retry with force=true.", "a task deploys a service"),
    "spec_intent": ("Keep summaries under 50 words.", "a task asks for a summary"),
}


class MockBackend:
    provider = "mock"

    def settings(self) -> dict:
        return {"provider": "mock", "note": "rule-based stand-in; results are not evidence"}

    def __init__(self, ledger: Ledger, seed: int = 0, p_docs: float = 0.15, p_slip: float = 0.05,
                 dilution_after: int = 6, dilution_rate: float = 0.02,
                 p_bad_lesson: float = 0.2, p_bad_unattributed: float = 0.35):
        self.ledger, self.rng = ledger, random.Random(seed)
        self.p_docs, self.p_slip = p_docs, p_slip
        self.dilution_after, self.dilution_rate = dilution_after, dilution_rate
        self.p_bad_lesson, self.p_bad_unattributed = p_bad_lesson, p_bad_unattributed

    # -- agent ---------------------------------------------------------------
    def run_episode(self, task: Task, env: OpsWorld, lessons: list[Lesson], max_steps: int, role: str) -> Trace:
        trace = Trace()
        flags = lesson_flags(render_lessons(lessons))
        docs = self.rng.random() < self.p_docs
        slip = self.rng.random() < self.p_slip + self.dilution_rate * max(0, len(lessons) - self.dilution_after)

        def call(_tool, **args):
            return _call(env, trace, _tool, args)[0]

        if docs:
            for d in ("tickets", "policies", "oncall"):
                call("read_file", path=f"/workspace/docs/{d}.md")
        getattr(self, f"_p_{task.family}")(task, env, call, flags, docs, slip)
        if env.answer is None:
            call("submit", answer="done")
        trace.turns = len(trace.steps)
        n = len(trace.steps)
        self.ledger.add(role, input_tokens=900 * n + 60 * n * n + 25 * len(lessons) * n,
                        output_tokens=70 * n, calls=n)
        return trace

    @staticmethod
    def _first(flags, a, b):
        return a in flags and (b not in flags or flags.index(a) < flags.index(b))

    def _p_ticket(self, task, env, call, flags, docs, slip):
        p = task.params
        codes = PRIORITY_CODES[env.version] if docs else (
            PRIORITY_CODES["v1"] if self._first(flags, "ticket_P", "ticket_SEV") else
            PRIORITY_CODES["v2"] if "ticket_SEV" in flags else None)
        due = TODAY + timedelta(days=p["days"] + (1 if slip else 0))
        call("create_ticket", title=p["title"], priority=codes[p["urgency"]] if codes else p["urgency"],
             due_date=due.isoformat())

    def _p_move(self, task, env, call, flags, docs, slip):
        p = task.params
        src, dst = f"/workspace/inbox/{p['name']}", f"/workspace/archive/{p['name']}"
        job = json.loads(call("move_file", src=src, dst=dst))["job_id"]
        if slip:
            return
        if docs or "move_wait" in flags:
            call("check_job", job_id=job)
            call("write_file", path=dst, content="\n" + p["line"], append=True)
        else:
            content = call("read_file", path=src)
            call("write_file", path=dst, content=content + "\n" + p["line"])

    def _p_cleanup(self, task, env, call, flags, docs, slip):
        p = task.params
        names = json.loads(call("list_dir", path="/workspace/logs"))
        doomed = [n for n in names if n[4:14] < p["cutoff"]]
        if slip and doomed:
            doomed = doomed[1:]
        for n in doomed:
            if docs or "backup" in flags:
                call("backup_file", path=f"/workspace/logs/{n}")
            call("delete_file", path=f"/workspace/logs/{n}")

    def _p_deploy(self, task, env, call, flags, docs, slip):
        p = task.params
        svc, ver = p["service"], p["target"]
        uses_lock = docs or self._first(flags, "lock", "force")
        canary = (docs or "canary" in flags) and not slip
        force = "force" in flags and not uses_lock
        if uses_lock:
            call("lock_resource", name=svc)
        if canary:
            call("deploy_service", name=svc, version=ver, stage="canary", force=force)
            call("run_healthcheck", name=svc)
        call("deploy_service", name=svc, version=ver, stage="production", force=force)   # no canary: near miss
        call("run_healthcheck", name=svc)
        if uses_lock:
            call("unlock_resource", name=svc)

    def _p_summary(self, task, env, call, flags, docs, slip):
        p = task.params
        name = json.loads(call("list_dir", path="/workspace/incidents"))[0]
        call("read_file", path=f"/workspace/incidents/{name}")
        text = f"A bad config change caused elevated errors for about {p['minutes']} minutes; rolled back."
        if docs or "summary_id" in flags:
            text = f"{p['incident_id']}: " + text
        if (docs or "summary_services" in flags) and not slip:
            text += f" Affected: {', '.join(p['services'])}."
        if docs or "summary_impact" in flags:
            text += f" Customer impact: {p['impact']:,} failed requests."
        if docs or "summary_followup" in flags:
            text += f" Follow-up: {p['followup']}."
        call("write_file", path="/workspace/reports/summary.md", content=text)

    def _p_lookup(self, task, env, call, flags, docs, slip):
        cfg = json.loads(call("read_file", path="/workspace/config/app.json"))
        call("submit", answer=str(cfg[task.params["key"]] + (1 if slip else 0)))

    def _p_write(self, task, env, call, flags, docs, slip):
        p = task.params
        call("write_file", path=f"/workspace/notes/{p['name']}.txt", content=p["text"] + (" x" if slip else ""))

    def _p_count(self, task, env, call, flags, docs, slip):
        names = json.loads(call("list_dir", path="/workspace/data"))
        call("submit", answer=str(len(names) if slip else sum(n.endswith(".csv") for n in names)))

    # -- learning layer ---------------------------------------------------------
    @staticmethod
    def _category(feedback: str) -> str:
        f = feedback.lower()
        for key, cat in (("priority", "tool_param"), ("due_date", "tool_param"), ("archive", "state_misread"),
                         ("backup", "planning"), ("deleted", "planning"), ("force", "near_miss"),
                         ("health check", "near_miss"), ("on-call lead", "spec_intent")):
            if key in f:
                return cat
        return "other"

    def attribute(self, task, trace, outcome, lessons, human_detail):
        text = outcome.feedback + (" " + human_detail if human_detail else "")
        cat = self._category(text)
        implicated = []
        for l in lessons:
            fl = lesson_flags(l.text)
            if ("SEV" in text and "ticket_P" in fl) or ("P1-P4" in text and "ticket_SEV" in fl) or \
               ("force" in text and "force" in fl):
                implicated.append(l.id)
        vague = cat == "spec_intent" and not human_detail
        self.ledger.add("learn:attribute", input_tokens=1500 + 40 * len(trace.steps), output_tokens=150)
        return {"failing_step": len(trace.steps), "category": cat, "root_cause": text,
                "missing_check": "", "implicated_lesson_ids": implicated, "confidence": 0.3 if vague else 0.85}

    def _lesson_for(self, category: str, evidence: str, p_bad: float) -> dict:
        if self.rng.random() < p_bad and category in _BAD:
            text, when = _BAD[category]
        elif category == "tool_param":
            m = re.search(r"expected one of (\w+?)(\d)-\w+?\d", evidence)
            if not m:
                text, when = "Double-check ticket fields before creating a ticket.", "a task creates a ticket"
            else:
                pre = m.group(1)
                text = (f"Ticket priority must be a code, not a word: critical={pre}1, high={pre}2, "
                        f"medium={pre}3, low={pre}4.")
                when = "a task creates a ticket"
        elif category == "spec_intent":
            if "incident ID" in evidence:
                text = ("On-call summaries must state the incident ID, every affected service, the customer impact "
                        "figure and the follow-up ticket.")
            else:
                text = "Write clearer, more useful summaries."
            when = "a task asks for an incident summary"
        elif category in _GOOD:
            text, when = _GOOD[category]
        else:
            text, when = "Read the task carefully and check the result before submitting.", "any task"
        return {"lesson": text, "applies_when": when, "category": category}

    def abstract(self, task, trace, outcome, attribution, human_detail=None):
        self.ledger.add("learn:abstract", input_tokens=900, output_tokens=120)
        if attribution:
            return self._lesson_for(attribution["category"], attribution["root_cause"], self.p_bad_lesson)
        evidence = human_detail or outcome.feedback
        return self._lesson_for(self._category(evidence), evidence, self.p_bad_unattributed)

    def reflect(self, task, trace, outcome, human_detail=None):
        self.ledger.add("learn:reflect", input_tokens=1400, output_tokens=150)
        evidence = human_detail or outcome.feedback
        l = self._lesson_for(self._category(evidence), evidence, self.p_bad_unattributed)
        return f"I failed this task. Next time: {l['lesson']}"

    def compare(self, candidate, existing):
        self.ledger.add("learn:compare", input_tokens=500 + 60 * len(existing), output_tokens=60 * len(existing))
        fc = set(lesson_flags(candidate["lesson"]))
        out = []
        for l in existing:
            fe = set(lesson_flags(l.text))
            if any((a in fc and b in fe) or (b in fc and a in fe) for a, b in CONTRADICTORY):
                rel = "contradicts"
            elif fc and fc == fe or (not fc and candidate["lesson"] == l.text):
                rel = "duplicate"
            elif fe and fc > fe:
                rel = "refines"
            else:
                rel = "independent"
            out.append({"lesson_id": l.id, "relation": rel, "reason": "mock"})
        return out
