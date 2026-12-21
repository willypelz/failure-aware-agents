"""OpenAI backend: the same agent and learning layer through OpenAI's Chat
Completions API (official `openai` Python SDK).

It uses word-for-word the same system prompt, task message, tools, learning
prompts and JSON schemas as ClaudeBackend, so a cross-provider run changes only
the model. What cannot be matched exactly is recorded by `settings()` and saved
in each run's config.json:
  * reasoning depth: `reasoning_effort` (only sent when you set it; models
    without reasoning reject it) vs Claude's `output_config.effort`
  * structured output: `response_format` json_schema with strict=True
  * prompt caching: automatic on OpenAI, `cache_control` on Claude
  * tool errors: OpenAI tool messages have no is_error flag, so the error text
    itself ("E_PATH: ...", "ENOENT: ...") is the signal
"""
from __future__ import annotations

import json

from .backends import (AGENT_SYSTEM, NUDGE, LearnerRefusal, Trace, _ATTRIBUTION_SCHEMA, _COMPARE_SCHEMA,
                       _LESSON_SCHEMA, _call, abstraction_prompt, attribution_prompt, compare_prompt,
                       reflection_prompt, task_message)
from .env import TOOLS, OpsWorld, Task
from .ledger import Ledger
from .memory import Lesson

OPENAI_TOOLS = [{"type": "function",
                 "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
                for t in TOOLS]


class OpenAIBackend:
    provider = "openai"

    def __init__(self, ledger: Ledger, model: str, reasoning_effort: str | None = None,
                 max_completion_tokens: int = 16000):
        import openai  # imported here so other backends need no OpenAI SDK

        self.openai = openai
        self.client = openai.OpenAI(max_retries=5)   # reads OPENAI_API_KEY
        self.model, self.reasoning_effort = model, reasoning_effort
        self.max_completion_tokens = max_completion_tokens
        self.ledger = ledger

    def preflight(self) -> None:
        """One tiny call, so a missing key, unknown model or empty balance fails before any run starts."""
        self.client.chat.completions.create(model=self.model, max_completion_tokens=5,
                                            messages=[{"role": "user", "content": "Say ok"}])

    def settings(self) -> dict:
        return {"provider": self.provider, "model": self.model, "reasoning_effort": self.reasoning_effort,
                "max_completion_tokens": self.max_completion_tokens, "prompt_caching": "automatic (provider)",
                "api": "chat.completions"}

    def _create(self, **kw):
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return self.client.chat.completions.create(model=self.model, max_completion_tokens=self.max_completion_tokens, **kw)

    def _usage(self, role: str, usage) -> None:
        if usage is None:
            self.ledger.add(role)
            return
        details = getattr(usage, "prompt_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        # OpenAI's prompt_tokens includes cached tokens; the ledger counts uncached input separately.
        self.ledger.add(role, input_tokens=(usage.prompt_tokens or 0) - cached,
                        output_tokens=usage.completion_tokens or 0, cache_read=cached)

    # -- the agent under test ------------------------------------------------
    def run_episode(self, task: Task, env: OpsWorld, lessons: list[Lesson], max_steps: int, role: str) -> Trace:
        trace = Trace()
        messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM},
                                {"role": "user", "content": task_message(task, lessons)}]
        nudged = False
        while trace.turns < max_steps:
            trace.turns += 1
            resp = self._create(messages=messages, tools=OPENAI_TOOLS)
            self._usage(role, resp.usage)
            choice = resp.choices[0]
            msg = choice.message
            if msg.refusal or choice.finish_reason == "content_filter":
                trace.refused = True
                break
            calls = [tc for tc in (msg.tool_calls or []) if tc.type == "function"]
            assistant: dict = {"role": "assistant", "content": msg.content}
            if calls:
                assistant["tool_calls"] = [{"id": tc.id, "type": "function",
                                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                           for tc in calls]
            messages.append(assistant)
            if msg.content and msg.content.strip():
                trace.final_text = msg.content.strip()
            if not calls:
                if nudged or env.answer is not None:
                    break
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                continue
            for tc in calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = None
                if isinstance(args, dict):
                    out, _ = _call(env, trace, tc.function.name, args)
                else:
                    out = "E_ARGS: tool arguments were not a valid JSON object"
                    trace.steps.append({"tool": tc.function.name, "input": {"_raw": tc.function.arguments},
                                        "result": out, "is_error": True})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})
            if env.answer is not None:
                break
        else:
            trace.hit_step_limit = True
        return trace

    # -- learning-layer calls --------------------------------------------------
    def _json(self, role: str, name: str, prompt: str, schema: dict) -> dict:
        resp = self._create(messages=[{"role": "user", "content": prompt}],
                            response_format={"type": "json_schema",
                                             "json_schema": {"name": name, "schema": schema, "strict": True}})
        self._usage(role, resp.usage)
        choice = resp.choices[0]
        if choice.message.refusal or choice.finish_reason == "content_filter":
            raise LearnerRefusal(role)
        if choice.finish_reason == "length" or not choice.message.content:
            raise LearnerRefusal(f"{role}: output truncated")
        return json.loads(choice.message.content)

    def attribute(self, task, trace, outcome, lessons, human_detail) -> dict:
        return self._json("learn:attribute", "attribution",
                          attribution_prompt(task, trace, outcome, lessons, human_detail), _ATTRIBUTION_SCHEMA)

    def abstract(self, task, trace, outcome, attribution, human_detail=None) -> dict:
        return self._json("learn:abstract", "lesson",
                          abstraction_prompt(task, trace, outcome, attribution, human_detail), _LESSON_SCHEMA)

    def reflect(self, task, trace, outcome, human_detail=None) -> str:
        resp = self._create(messages=[{"role": "user",
                                       "content": reflection_prompt(task, trace, outcome, human_detail)}])
        self._usage("learn:reflect", resp.usage)
        msg = resp.choices[0].message
        if msg.refusal:
            raise LearnerRefusal("reflect")
        return (msg.content or "").strip()

    def compare(self, candidate: dict, existing: list[Lesson]) -> list[dict]:
        return self._json("learn:compare", "comparison", compare_prompt(candidate, existing),
                          _COMPARE_SCHEMA)["relations"]
