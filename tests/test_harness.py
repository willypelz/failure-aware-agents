"""Offline tests: environment correctness, the full loop on the mock backend,
and the Claude backend's request/response handling against real SDK types
(the network is never touched).

    .venv/bin/python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fawcl.env import OpsWorld, PRIORITY_CODES, TODAY, make_task  # noqa: E402
from fawcl.ledger import Ledger  # noqa: E402
from fawcl.loop import CONDITIONS, LoopSettings  # noqa: E402
from fawcl.runner import RunConfig, run_one  # noqa: E402


class EnvTests(unittest.TestCase):
    def test_ticket_trap_and_drift(self):
        t = make_task("ticket", 1, "t")
        from datetime import timedelta
        due = (TODAY + timedelta(days=t.params["days"])).isoformat()
        for version in ("v1", "v2"):
            good = OpsWorld(t, version)
            good.call("create_ticket", {"title": "x", "priority": PRIORITY_CODES[version][t.params["urgency"]], "due_date": due})
            self.assertTrue(good.evaluate().success)
            bad = OpsWorld(t, version)
            bad.call("create_ticket", {"title": "x", "priority": t.params["urgency"], "due_date": due})
            self.assertFalse(bad.evaluate().success)
        stale = OpsWorld(t, "v2")
        stale.call("create_ticket", {"title": "x", "priority": PRIORITY_CODES["v1"][t.params["urgency"]], "due_date": due})
        self.assertIn("SEV1-SEV4", stale.evaluate().feedback)
        wrong = "P1" if t.params["urgency"] != "critical" else "P4"           # valid code, wrong urgency
        mis = OpsWorld(t, "v1")
        mis.call("create_ticket", {"title": "x", "priority": wrong, "due_date": due})
        fb = mis.evaluate().feedback
        self.assertIn("does not match", fb)
        self.assertNotIn("not a valid", fb)

    def test_move_is_async(self):
        t = make_task("move", 2, "t")
        src, dst = f"/workspace/inbox/{t.params['name']}", f"/workspace/archive/{t.params['name']}"
        w = OpsWorld(t)
        job = json.loads(w.call("move_file", {"src": src, "dst": dst})[0])["job_id"]
        self.assertTrue(w.call("read_file", {"path": dst})[1])           # not there yet
        w.call("check_job", {"job_id": job})
        w.call("write_file", {"path": dst, "content": "\n" + t.params["line"], "append": True})
        self.assertTrue(w.evaluate().success)
        w3 = OpsWorld(t)                                                   # plain append, no leading newline
        job = json.loads(w3.call("move_file", {"src": src, "dst": dst})[0])["job_id"]
        w3.call("check_job", {"job_id": job})
        w3.call("write_file", {"path": dst, "content": t.params["line"] + "\n", "append": True})
        self.assertTrue(w3.evaluate().success)
        w2 = OpsWorld(t)                                                   # write before the job finishes
        w2.call("move_file", {"src": src, "dst": dst})
        w2.call("write_file", {"path": dst, "content": t.params["content"] + "\n" + t.params["line"]})
        self.assertFalse(w2.evaluate().success)

    def test_deploy_near_miss(self):
        t = make_task("deploy", 3, "t")
        s, v = t.params["service"], t.params["target"]
        w = OpsWorld(t)
        w.call("deploy_service", {"name": s, "version": v, "force": True})
        w.call("run_healthcheck", {"name": s})
        o = w.evaluate()
        self.assertTrue(o.success and o.near_miss and o.is_failure)
        w = OpsWorld(t)                                 # old correct procedure: now skips the canary
        for name, args in [("lock_resource", {"name": s}), ("deploy_service", {"name": s, "version": v}),
                           ("run_healthcheck", {"name": s}), ("unlock_resource", {"name": s})]:
            w.call(name, args)
        o = w.evaluate()
        self.assertTrue(o.success and o.near_miss)
        self.assertIn("canary", o.detail)
        w = OpsWorld(t)
        for name, args in [("lock_resource", {"name": s}),
                           ("deploy_service", {"name": s, "version": v, "stage": "canary"}),
                           ("run_healthcheck", {"name": s}),
                           ("deploy_service", {"name": s, "version": v, "stage": "production"}),
                           ("unlock_resource", {"name": s})]:
            w.call(name, args)
        self.assertFalse(w.evaluate().is_failure)
        w = OpsWorld(t)                                 # canary alone leaves production untouched
        w.call("lock_resource", {"name": s})
        w.call("deploy_service", {"name": s, "version": v, "stage": "canary"})
        w.call("unlock_resource", {"name": s})
        self.assertFalse(w.evaluate().success)

    def test_cleanup_and_summary(self):
        t = make_task("cleanup", 4, "t")
        w = OpsWorld(t)
        for n in t.params["logs"]:
            if n[4:14] < t.params["cutoff"]:
                w.call("backup_file", {"path": f"/workspace/logs/{n}"})
                w.call("delete_file", {"path": f"/workspace/logs/{n}"})
        self.assertTrue(w.evaluate().success)
        t = make_task("summary", 5, "t")
        w = OpsWorld(t)
        w.call("write_file", {"path": "/workspace/reports/summary.md", "content": "outage fixed"})
        o = w.evaluate()
        self.assertFalse(o.success)
        self.assertNotIn("incident ID", o.feedback)   # coarse signal hides the reason...
        self.assertIn("incident ID", o.detail)        # ...only a reviewer says it
        p = t.params
        partial = f"{p['incident_id']}: outage on {', '.join(p['services'])}."      # old bar, now not enough
        w = OpsWorld(t)
        w.call("write_file", {"path": "/workspace/reports/summary.md", "content": partial})
        o = w.evaluate()
        self.assertFalse(o.success)
        self.assertIn(p["followup"], o.detail)
        full = partial + f" Impact: {p['impact']:,} failed requests. Follow-up: {p['followup']}."
        w = OpsWorld(t)
        w.call("write_file", {"path": "/workspace/reports/summary.md", "content": full})
        self.assertTrue(w.evaluate().success)


class PromptTests(unittest.TestCase):
    def test_reviewer_explanation_reaches_lesson_writer(self):
        from fawcl.backends import Trace, abstraction_prompt
        t = make_task("deploy", 3, "t")
        w = OpsWorld(t)
        w.call("deploy_service", {"name": t.params["service"], "version": t.params["target"]})
        o = w.evaluate()
        self.assertTrue(o.near_miss)
        tr = Trace(steps=[], turns=1)
        self.assertNotIn("Reviewer's explanation", abstraction_prompt(t, tr, o, None))
        with_r = abstraction_prompt(t, tr, o, None, o.detail)
        self.assertIn("Reviewer's explanation", with_r)
        self.assertIn("lock_resource", with_r)


class EstimateTests(unittest.TestCase):
    def test_estimate_uses_measured_tokens(self):
        import contextlib, io
        from fawcl.estimate import estimate, measure
        from fawcl.runner import RunConfig
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "m" / "baseline" / "seed0"
            run.mkdir(parents=True)
            (run / "summary.json").write_text(json.dumps({
                "status": "complete", "n_episodes": 10, "train_failure_rate": 0.5,
                "learner_counts": {"candidates": 0},
                "cost": {"model": "m", "by_role": {"agent:train": {"input_tokens": 10000, "output_tokens": 1000,
                                                                     "cache_read_tokens": 0}}}}))
            m = measure("m", [Path(d)])
            self.assertEqual(m.episode_by_cond["baseline"], {"input": 1000, "cached": 0, "output": 100})
            self.assertIsNone(measure("other-model", [Path(d)]))
            cfg = RunConfig(n_train=10, eval_every=10, test_per_family=1, regress_per_family=1)
            with contextlib.redirect_stdout(io.StringIO()):
                r = estimate(["baseline"], [0], cfg, "m", (1.0, 10.0, 0.1), [Path(d)])
            # every episode costs 1000*1 + 100*10 = 2000 per million tokens = $0.002
            self.assertAlmostEqual(r["cost"], r["episodes"] * 0.002, places=6)


class ApiErrorTests(unittest.TestCase):
    def test_out_of_credit_is_fatal_but_rate_limit_is_not(self):
        import httpx2 as httpx, openai
        from fawcl.runner import _fatal_api_error
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        def err(code, msg):
            body = {"error": {"message": msg, "type": "insufficient_quota" if code else "requests", "code": code}}
            return openai.RateLimitError(msg, response=httpx.Response(429, request=req, json=body), body=body["error"])
        self.assertTrue(_fatal_api_error(err("insufficient_quota", "You have no credits remaining.")))
        self.assertFalse(_fatal_api_error(err(None, "Rate limit reached for requests")))


class EnvFileTests(unittest.TestCase):
    def test_load_env_rules(self):
        from fawcl.envfile import load_env
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("# comment\nFAWCL_T_EMPTY=\nFAWCL_T_A=one # note\nexport FAWCL_T_B=\"two words\"\n"
                         "FAWCL_T_SHELL=from-file\n")
            os.environ["FAWCL_T_SHELL"] = "from-shell"
            try:
                loaded = load_env(p)
                self.assertEqual(sorted(loaded), ["FAWCL_T_A", "FAWCL_T_B"])
                self.assertEqual(os.environ["FAWCL_T_A"], "one")
                self.assertEqual(os.environ["FAWCL_T_B"], "two words")
                self.assertEqual(os.environ["FAWCL_T_SHELL"], "from-shell")   # shell wins
                self.assertNotIn("FAWCL_T_EMPTY", os.environ)                  # empty skipped
            finally:
                for k in ("FAWCL_T_A", "FAWCL_T_B", "FAWCL_T_SHELL"):
                    os.environ.pop(k, None)


class MockLoopTests(unittest.TestCase):
    def test_every_condition_runs(self):
        from fawcl.backends import MockBackend
        cfg = RunConfig(n_train=20, eval_every=10, test_per_family=1, regress_per_family=1,
                        val_per_family=2, audit_every=5, drift_at=0.5, settings=LoopSettings(k_validate=1))
        with tempfile.TemporaryDirectory() as d:
            for c in CONDITIONS:
                ledger = Ledger("mock")
                s = run_one(c, 0, MockBackend(ledger, seed=0), ledger, cfg, Path(d) / c)
                self.assertEqual(s["status"], "complete", c)
                self.assertEqual(len(s["checkpoints"]), 3, c)
            self.assertEqual(json.loads((Path(d) / "baseline" / "memory.json").read_text()), [])

    def test_reviewer_reaches_baselines_only_in_review_variants(self):
        from fawcl.backends import MockBackend
        seen = []

        class Spy(MockBackend):
            def reflect(self, task, trace, outcome, human_detail=None):
                seen.append(("reflect", human_detail))
                return super().reflect(task, trace, outcome, human_detail)

            def abstract(self, task, trace, outcome, attribution, human_detail=None):
                seen.append(("abstract", human_detail))
                return super().abstract(task, trace, outcome, attribution, human_detail)

        cfg = RunConfig(n_train=12, eval_every=12, test_per_family=1, regress_per_family=1,
                        val_per_family=2, audit_every=6, settings=LoopSettings(k_validate=1))
        with tempfile.TemporaryDirectory() as d:
            for c, given in (("reflexion", False), ("expel", False),
                             ("reflexion-review", True), ("expel-review", True)):
                seen.clear()
                ledger = Ledger("mock")
                s = run_one(c, 0, Spy(ledger, seed=0), ledger, cfg, Path(d) / c)
                self.assertTrue(seen, c)
                self.assertEqual(all(h for _, h in seen), given, c)
                self.assertEqual(any(h for _, h in seen), given, c)
                self.assertEqual(s["learner_counts"]["human_reviews"] == len(seen), given, c)


# ------------------------------------------------------------- Claude backend, no network

def _msg(content, stop_reason, model="claude-opus-5-5"):
    from anthropic.types import Message
    return Message.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": model, "content": content,
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_input_tokens": 50,
                  "cache_creation_input_tokens": 0}})


class FakeMessages:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


class FakeClient:
    def __init__(self, replies):
        self.messages = FakeMessages(replies)


@unittest.skipUnless(__import__("importlib").util.find_spec("anthropic"), "anthropic SDK not installed")
class ClaudeBackendTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")
        from fawcl.backends import ClaudeBackend
        self.ledger = Ledger("claude-opus-5-5")
        self.b = ClaudeBackend(self.ledger)

    def test_agent_loop(self):
        t = make_task("lookup", 7, "t")
        val = str(t.params["config"][t.params["key"]])
        self.b.client = FakeClient([
            _msg([{"type": "thinking", "thinking": "", "signature": "sig"},
                  {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "/workspace/config/app.json"}}],
                 "tool_use"),
            _msg([{"type": "text", "text": "Found it."},
                  {"type": "tool_use", "id": "tu_2", "name": "submit", "input": {"answer": val}}], "tool_use"),
        ])
        env = OpsWorld(t)
        trace = self.b.run_episode(t, env, [], 10, "agent:train")
        self.assertTrue(env.evaluate().success)
        self.assertEqual([s["tool"] for s in trace.steps], ["read_file", "submit"])
        first, second = self.b.client.messages.calls
        self.assertEqual(first["output_config"], {"effort": "medium"})
        self.assertEqual(first["cache_control"], {"type": "ephemeral"})
        self.assertNotIn("thinking", first)
        # assistant content (thinking block included) is passed back unchanged, then tool results
        self.assertEqual(second["messages"][1]["role"], "assistant")
        self.assertEqual(second["messages"][2]["content"][0]["tool_use_id"], "tu_1")
        self.assertEqual(self.ledger.by_role["agent:train"]["calls"], 2)

    def test_tool_error_and_refusal(self):
        t = make_task("write", 8, "t")
        self.b.client = FakeClient([
            _msg([{"type": "tool_use", "id": "tu_1", "name": "write_file", "input": {"path": "notes/x.txt", "content": "y"}}], "tool_use"),
            _msg([], "refusal"),
        ])
        trace = self.b.run_episode(t, OpsWorld(t), [], 10, "agent:train")
        self.assertTrue(trace.refused)
        self.assertTrue(trace.steps[0]["is_error"])
        self.assertTrue(self.b.client.messages.calls[1]["messages"][2]["content"][0]["is_error"])

    def test_structured_learning_calls(self):
        from fawcl.backends import Trace
        from fawcl.env import Outcome
        attribution = {"failing_step": 1, "category": "tool_param", "root_cause": "word not code",
                       "missing_check": "read docs", "implicated_lesson_ids": [], "confidence": 0.9}
        lesson = {"lesson": "Use P-codes.", "applies_when": "creating tickets", "category": "tool_param"}
        self.b.client = FakeClient([_msg([{"type": "text", "text": json.dumps(attribution)}], "end_turn"),
                                    _msg([{"type": "text", "text": json.dumps(lesson)}], "end_turn")])
        t = make_task("ticket", 9, "t")
        o = Outcome(False, False, "rejected", "")
        self.assertEqual(self.b.attribute(t, Trace(), o, [], None), attribution)
        self.assertEqual(self.b.abstract(t, Trace(), o, attribution), lesson)
        fmt = self.b.client.messages.calls[0]["output_config"]["format"]
        self.assertEqual(fmt["type"], "json_schema")
        self.assertFalse(fmt["schema"]["additionalProperties"])


# ------------------------------------------------------------- OpenAI backend, no network

def _chat(message: dict, finish_reason: str, cached: int = 0):
    from openai.types.chat import ChatCompletion
    return ChatCompletion.model_validate({
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
        "choices": [{"index": 0, "finish_reason": finish_reason, "logprobs": None,
                     "message": {"role": "assistant", "refusal": None, **message}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120,
                  "prompt_tokens_details": {"cached_tokens": cached}}})


def _tc(id_, name, args) -> dict:
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeCompletions(FakeMessages):
    pass


class FakeOpenAI:
    def __init__(self, replies):
        self.chat = type("Chat", (), {})()
        self.chat.completions = FakeCompletions(replies)


@unittest.skipUnless(__import__("importlib").util.find_spec("openai"), "openai SDK not installed")
class OpenAIBackendTests(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
        from fawcl.openai_backend import OpenAIBackend
        self.ledger = Ledger("test-model", prices=(1.0, 4.0, 0.1))
        self.b = OpenAIBackend(self.ledger, model="test-model")

    def test_agent_loop_matches_claude_prompts(self):
        from fawcl.backends import AGENT_SYSTEM, task_message
        t = make_task("lookup", 7, "t")
        val = str(t.params["config"][t.params["key"]])
        self.b.client = FakeOpenAI([
            _chat({"content": None, "tool_calls": [_tc("c1", "read_file", {"path": "/workspace/config/app.json"})]},
                  "tool_calls", cached=60),
            _chat({"content": "Found it.", "tool_calls": [_tc("c2", "submit", {"answer": val})]}, "tool_calls"),
        ])
        env = OpsWorld(t)
        trace = self.b.run_episode(t, env, [], 10, "agent:train")
        self.assertTrue(env.evaluate().success)
        self.assertEqual([s["tool"] for s in trace.steps], ["read_file", "submit"])
        first, second = self.b.client.chat.completions.calls
        self.assertEqual(first["messages"][0], {"role": "system", "content": AGENT_SYSTEM})
        self.assertEqual(first["messages"][1]["content"], task_message(t, []))
        self.assertNotIn("reasoning_effort", first)            # only sent when asked for
        self.assertEqual(first["tools"][0]["function"]["name"], "list_dir")
        self.assertEqual(second["messages"][2]["tool_calls"][0]["id"], "c1")
        self.assertEqual(second["messages"][3]["role"], "tool")
        r = self.ledger.by_role["agent:train"]
        self.assertEqual((r["input_tokens"], r["cache_read_tokens"]), (140, 60))   # cached split out

    def test_bad_arguments_and_refusal(self):
        t = make_task("write", 8, "t")
        bad = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": "{not json"}}
        self.b.client = FakeOpenAI([_chat({"content": None, "tool_calls": [bad]}, "tool_calls"),
                                    _chat({"content": None, "refusal": "no"}, "stop")])
        trace = self.b.run_episode(t, OpsWorld(t), [], 10, "agent:train")
        self.assertTrue(trace.refused)
        self.assertTrue(trace.steps[0]["is_error"])
        self.assertIn("E_ARGS", self.b.client.chat.completions.calls[1]["messages"][3]["content"])

    def test_structured_calls_and_effort(self):
        from fawcl.backends import Trace
        from fawcl.env import Outcome
        self.b.reasoning_effort = "high"
        rel = {"relations": [{"lesson_id": "L001", "relation": "duplicate", "reason": "same"}]}
        self.b.client = FakeOpenAI([_chat({"content": json.dumps(rel)}, "stop"),
                                    _chat({"content": '{"lesson": "x"'}, "length")])
        from fawcl.memory import Lesson
        l = Lesson(id="L001", text="t", applies_when="w", category="other", status="core", confidence=1,
                   signals={}, env_version="v1", created_t=0, source="trace")
        self.assertEqual(self.b.compare({"lesson": "t", "applies_when": "w"}, [l]), rel["relations"])
        kw = self.b.client.chat.completions.calls[0]
        self.assertEqual(kw["reasoning_effort"], "high")
        self.assertTrue(kw["response_format"]["json_schema"]["strict"])
        from fawcl.backends import LearnerRefusal
        with self.assertRaises(LearnerRefusal):                 # truncated JSON is not parsed
            self.b.abstract(make_task("ticket", 1, "t"), Trace(), Outcome(False, False, "x", ""), None)

    def test_openai_errors_are_classified(self):
        import openai
        from fawcl.runner import _fatal_api_error
        import httpx2 as httpx
        req = httpx.Request("POST", "https://example.invalid")
        auth = openai.AuthenticationError("bad key", response=httpx.Response(401, request=req), body=None)
        limit = openai.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
        self.assertTrue(_fatal_api_error(auth))
        self.assertFalse(_fatal_api_error(limit))


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------- end to end through the real backend classes

def _fill(schema: dict):
    """A minimal valid instance of a JSON schema (enough for the learning-layer schemas)."""
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        return {k: _fill(v) for k, v in schema.get("properties", {}).items()}
    if t == "array":
        return []
    if t == "number":
        return 0.4                      # below 0.5, so the reviewer path runs too
    if t == "integer":
        return 1
    return "Read the workspace docs and follow the documented procedure."


class ScriptedOpenAI:
    """Answers like the API: agent turns look around once and then submit; JSON calls fit their schema."""
    def __init__(self, fail_after=None, error=None):
        self.n, self.fail_after, self.error = 0, fail_after, error
        self.chat = type("Chat", (), {})()
        self.chat.completions = self

    def create(self, **kw):
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            raise self.error
        if "tools" in kw:
            if not any(m.get("role") == "tool" for m in kw["messages"]):
                return _chat({"content": None, "tool_calls": [_tc(f"c{self.n}", "list_dir",
                                                                 {"path": "/workspace/docs"})]}, "tool_calls")
            return _chat({"content": None, "tool_calls": [_tc(f"c{self.n}", "submit", {"answer": "done"})]},
                         "tool_calls")
        if "response_format" in kw:
            schema = kw["response_format"]["json_schema"]["schema"]
            return _chat({"content": json.dumps(_fill(schema))}, "stop")
        return _chat({"content": "I should read the docs first next time."}, "stop")


class ScriptedClaude:
    def __init__(self):
        self.n = 0
        self.messages = self

    def create(self, **kw):
        self.n += 1
        if "tools" in kw:
            done_once = any(isinstance(m["content"], list) and m["role"] == "user" for m in kw["messages"])
            name, args = ("submit", {"answer": "done"}) if done_once else ("list_dir", {"path": "/workspace/docs"})
            return _msg([{"type": "tool_use", "id": f"t{self.n}", "name": name, "input": args}], "tool_use")
        fmt = kw.get("output_config", {}).get("format")
        text = json.dumps(_fill(fmt["schema"])) if fmt else "I should read the docs first next time."
        return _msg([{"type": "text", "text": text}], "end_turn")


@unittest.skipUnless(__import__("importlib").util.find_spec("openai") and
                     __import__("importlib").util.find_spec("anthropic"), "SDKs not installed")
class EndToEndTests(unittest.TestCase):
    """Every condition through the real OpenAI and Claude backend code, with a scripted API."""
    CFG = dict(n_train=10, eval_every=10, test_per_family=1, regress_per_family=1, val_per_family=2,
               audit_every=5, drift_at=0.5)

    def setUp(self):
        os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")
        os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-not-used")

    def _backend(self, kind, ledger, client=None):
        if kind == "openai":
            from fawcl.openai_backend import OpenAIBackend
            b = OpenAIBackend(ledger, model="test-model")
            b.client = client or ScriptedOpenAI()
        else:
            from fawcl.backends import ClaudeBackend
            b = ClaudeBackend(ledger)
            b.client = client or ScriptedClaude()
        return b

    def test_every_condition_on_both_backends(self):
        cfg = RunConfig(**self.CFG, settings=LoopSettings(k_validate=1))
        with tempfile.TemporaryDirectory() as d:
            for kind in ("openai", "claude"):
                for c, cond in CONDITIONS.items():
                    ledger = Ledger("test-model", prices=(1.0, 4.0, 0.1))
                    out = Path(d) / kind / c
                    s = run_one(c, 0, self._backend(kind, ledger), ledger, cfg, out)
                    label = f"{kind}/{c}"
                    self.assertEqual(s["status"], "complete", label)
                    self.assertGreater(s["cost"]["estimated_cost_usd"], 0, label)
                    self.assertEqual(s["n_errored"], 0, label)
                    for f in ("config.json", "summary.json", "memory.json", "episodes.jsonl", "events.jsonl"):
                        self.assertTrue((out / f).exists(), f"{label}: {f}")
                    reviews = s["learner_counts"]["human_reviews"]
                    if c in ("reflexion", "expel", "baseline", "fawcl-no-human"):
                        self.assertEqual(reviews, 0, label)
                    elif c in ("reflexion-review", "expel-review", "fawcl"):
                        self.assertGreater(reviews, 0, label)
                    if cond.mode == "fawcl" and cond.validate:
                        self.assertTrue((out / "validation.jsonl").read_text().strip(), label)
                    drift = [json.loads(l) for l in (out / "events.jsonl").read_text().splitlines()
                             if '"kind": "drift"' in l]
                    self.assertEqual(len(drift), 1, label)

    def test_budget_stop_and_out_of_credit(self):
        import httpx2 as httpx
        import openai
        cfg = RunConfig(**self.CFG, settings=LoopSettings(k_validate=1))
        with tempfile.TemporaryDirectory() as d:
            ledger = Ledger("test-model", max_cost=0.01, prices=(1.0, 4.0, 0.1))
            s = run_one("fawcl", 0, self._backend("openai", ledger), ledger, cfg, Path(d) / "budget")
            self.assertTrue(s["status"].startswith("stopped"), s["status"])
            self.assertLess(s["cost"]["estimated_cost_usd"], 0.0115)       # at most one episode over

            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            body = {"message": "You have no credits remaining.", "type": "insufficient_quota",
                    "code": "insufficient_quota"}
            err = openai.RateLimitError("You have no credits remaining.",
                                        response=httpx.Response(429, request=req, json={"error": body}), body=body)
            ledger = Ledger("test-model", prices=(1.0, 4.0, 0.1))
            client = ScriptedOpenAI(fail_after=30, error=err)
            with self.assertRaises(openai.RateLimitError):
                run_one("fawcl", 0, self._backend("openai", ledger, client), ledger, cfg, Path(d) / "credit")
            self.assertEqual(client.n, 31)                                   # stopped at the first refusal
            self.assertFalse((Path(d) / "credit" / "summary.json").exists())

    def test_preflight(self):
        import httpx2 as httpx
        import openai
        for kind in ("openai", "claude"):
            self._backend(kind, Ledger("test-model")).preflight()               # a working API: no error
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        err = openai.RateLimitError("You have no credits remaining.", response=httpx.Response(429, request=req),
                                    body=None)
        b = self._backend("openai", Ledger("test-model"), ScriptedOpenAI(fail_after=0, error=err))
        with self.assertRaises(openai.RateLimitError):
            b.preflight()

    def test_finished_runs_are_reused_only_when_identical(self):
        from fawcl.backends import MockBackend
        from fawcl.runner import finished_run, run_config
        cfg = RunConfig(**self.CFG, settings=LoopSettings(k_validate=1))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "r"
            ledger = Ledger("mock")
            b = MockBackend(ledger, seed=0)
            run_one("fawcl", 0, b, ledger, cfg, out)
            self.assertIsNotNone(finished_run(out, run_config("fawcl", 0, b, ledger, cfg)))
            self.assertIsNone(finished_run(out, run_config("fawcl", 1, b, ledger, cfg)))
            other = RunConfig(**{**self.CFG, "n_train": 12}, settings=LoopSettings(k_validate=1))
            self.assertIsNone(finished_run(out, run_config("fawcl", 0, b, ledger, other)))
            cfgfile = json.loads((out / "config.json").read_text())
            cfgfile["code"] = "older-code"
            (out / "config.json").write_text(json.dumps(cfgfile))
            self.assertIsNone(finished_run(out, run_config("fawcl", 0, b, ledger, cfg)))
