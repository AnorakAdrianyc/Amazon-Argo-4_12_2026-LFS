"""Unit and ASGI tests for the proxy. No Ollama and no Ergo process required."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

os.environ["PROXY_STATE_DIR"] = tempfile.mkdtemp(prefix="grok-proxy-state-")
os.environ["PROXY_HOST"] = "127.0.0.1"
os.environ["ERGO_API_BASE"] = "http://ergo.invalid/v1"
os.environ["ERGO_API_KEY"] = "test-key"
os.environ["ERGO_MODEL_ID"] = "global.amazon.ergo-1.0"
os.environ["LOCAL_MODEL_ID"] = "spark-x2.5-4b-q4"
os.environ["LOCAL_NUM_CTX"] = "16384"
os.environ["LOCAL_KV_CACHE_TYPE"] = "q8_0"
os.environ["FORCE_ERGO"] = "false"
os.environ["COST_BUDGET_USD"] = ""
os.environ["ERGO_OFFPEAK_QUEUE"] = "false"
os.environ["ROUTING_SCORE_THRESHOLD"] = "0.45"
os.environ["TOOLCALL_MAX_REPAIR_ATTEMPTS"] = "2"
os.environ["TOOLCALL_ESCALATE_ON_FAIL"] = "true"
os.environ["LOG_LEVEL"] = "WARNING"

from fastapi.testclient import TestClient  # noqa: E402

import proxy_server  # noqa: E402
from cache_guard import PrefixGuard, prefix_sha256  # noqa: E402
from compression import compress_tool_message, head_tail, verify_summary  # noqa: E402
from config import estimate_kv_cache_bytes, estimate_vram, select_profile  # noqa: E402
from fallback import (  # noqa: E402
    ContextOverflow,
    CostTracker,
    UpstreamFailure,
    is_offpeak,
    per_iteration_costs,
)
from history import compact_history, extract_structured  # noqa: E402
from routing import RoutingState, score_request  # noqa: E402
from toolcall import (  # noqa: E402
    normalize_and_validate,
    resolve_local_tool_turn,
    synthesize_sse,
)

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "parameters": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string"},
                "count": {"type": "integer"},
            },
        },
    },
}
LIST_TOOL = {
    "type": "function",
    "function": {
        "name": "list_dir",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
    },
}


class ToolCallTests(unittest.IsolatedAsyncioTestCase):
    def test_repairs_fence_trailing_comma_camel_case_and_coercion(self) -> None:
        message = {
            "role": "assistant",
            "content": (
                "Sure, I will read it.\n```json\n"
                '{"name": "ReadFile", "arguments": {"path": "src/app.py", "count": "2",}}\n'
                "```"
            ),
        }
        result = normalize_and_validate(message, [READ_TOOL], "auto", allow_repair=True)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.result, "repaired")
        call = result.message["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "read_file")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"count": 2, "path": "src/app.py"})

    def test_legacy_function_call_and_parallel_indexes(self) -> None:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": {"path": "a.py"}}},
                {"id": "b", "type": "function", "function": {"name": "list_dir", "arguments": {"path": "src"}}},
            ],
        }
        result = normalize_and_validate(message, [READ_TOOL, LIST_TOOL], None, allow_repair=True)
        self.assertTrue(result.ok, result.errors)
        lines = synthesize_sse(result.message, "grok-proxy")
        blob = "".join(lines)
        self.assertIn('"finish_reason":"tool_calls"', blob)
        self.assertIn('"index":0', blob)
        self.assertIn('"index":1', blob)
        self.assertTrue(blob.endswith("data: [DONE]\n\n"))

    def test_unknown_name_rejected(self) -> None:
        message = {"role": "assistant", "content": '{"name": "drop_table", "arguments": {}}'}
        result = normalize_and_validate(message, [READ_TOOL], None, allow_repair=True)
        self.assertFalse(result.ok)
        self.assertTrue(any("unknown tool" in err for err in result.errors))

    def test_tool_choice_table(self) -> None:
        call = {"role": "assistant", "content": '{"name": "read_file", "arguments": {"path": "a.py"}}'}
        none = normalize_and_validate(call, [READ_TOOL], "none", allow_repair=True)
        self.assertTrue(none.ok)
        self.assertNotIn("tool_calls", none.message)
        required = normalize_and_validate(
            {"role": "assistant", "content": "just text"}, [READ_TOOL], "required", allow_repair=True
        )
        self.assertFalse(required.ok)
        forced = normalize_and_validate(
            call,
            [READ_TOOL, LIST_TOOL],
            {"type": "function", "function": {"name": "list_dir"}},
            allow_repair=True,
        )
        self.assertFalse(forced.ok)
        self.assertTrue(any("allows only" in err for err in forced.errors))

    def test_nested_schema_and_single_quotes(self) -> None:
        tool = {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "required": ["path", "edits"],
                    "properties": {
                        "path": {"type": "string"},
                        "edits": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "required": ["line"],
                                "properties": {"line": {"type": "integer"}, "mode": {"type": "string", "enum": ["replace"]}},
                            },
                        },
                    },
                },
            },
        }
        raw = "{'name': 'write_file', 'arguments': {'path': 'a.py', 'edits': [{'line': '4', 'mode': 'replace'}]}}"
        result = normalize_and_validate({"role": "assistant", "content": raw}, [tool], None, allow_repair=True)
        self.assertTrue(result.ok, result.errors)
        args = json.loads(result.message["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["edits"][0]["line"], 4)

    def test_double_encoded_arguments(self) -> None:
        message = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps('{"path": "a.py"}')},
                }
            ],
        }
        result = normalize_and_validate(message, [READ_TOOL], None, allow_repair=True)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.result, "repaired")

    async def test_corrective_retry_then_escalate(self) -> None:
        calls: list[float] = []

        async def complete(messages, temperature):
            calls.append(temperature)
            return {"role": "assistant", "content": "still not a tool call"}

        bad = {"role": "assistant", "content": "nope"}
        retried = await resolve_local_tool_turn(
            bad, [READ_TOOL], "required", [{"role": "user", "content": "read a.py"}], complete, 2, True
        )
        self.assertEqual(retried.result, "escalated")
        self.assertEqual(calls, [0.0])
        failed = await resolve_local_tool_turn(
            bad, [READ_TOOL], "required", [{"role": "user", "content": "read a.py"}], complete, 2, False
        )
        self.assertEqual(failed.result, "failed")


class CompressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejects_vague_summary_and_uses_head_tail(self) -> None:
        original = "Error: boom in src/app.py\n" + ("x" * 1600) + "\nexit code 2\n"
        self.assertGreater(len(original), 1500)

        async def complete(_messages, _temperature):
            return "the command finished"

        updated, event = await compress_tool_message(
            {"role": "tool", "content": original}, complete
        )
        self.assertIsNotNone(event)
        assert event is not None
        self.assertEqual(event.method, "head_tail")
        self.assertFalse(event.accepted)
        self.assertIn("[truncated]", updated["content"])
        self.assertTrue(updated["content"].startswith("Error: boom"))
        self.assertLess(event.ratio, 1.0)

    async def test_accepts_summary_that_keeps_the_error(self) -> None:
        original = "Traceback (most recent call last):\n  File \"src/app.py\"\nError: boom\n" + ("log line\n" * 200)

        async def complete(_messages, _temperature):
            return "Error: boom in src/app.py"

        self.assertTrue(verify_summary(original, "Error: boom in src/app.py"))
        updated, event = await compress_tool_message({"role": "tool", "content": original}, complete)
        assert event is not None
        self.assertTrue(event.accepted)
        self.assertEqual(updated["content"], "Error: boom in src/app.py")
        self.assertLess(len(head_tail(original)), len(original))


class HistoryTests(unittest.TestCase):
    def test_structured_middle(self) -> None:
        messages: list[dict] = [{"role": "system", "content": "You are careful."}]
        messages.append({"role": "user", "content": "Fix the build."})
        for i in range(4):
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "function": {
                                "name": "bash",
                                "arguments": json.dumps({"cmd": f"pytest tests/test_{i}.py"}),
                            }
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "content": f"Error: failed tests/test_{i}.py exit code 1\n" + ("noise line\n" * 80),
                }
            )
        messages.append({"role": "user", "content": "try again"})
        compacted, saved = compact_history(messages, 16384)
        blob = "\n".join(m.get("content") or "" for m in compacted)
        self.assertIn("actions_taken", blob)
        self.assertIn("errors_encountered", blob)
        self.assertIn("decisions_made", blob)
        self.assertIn("current_state", blob)
        self.assertGreater(saved, 0)
        block_text = next(m["content"] for m in compacted if "actions_taken" in (m.get("content") or ""))
        block = json.loads(block_text.split("\n", 1)[1])
        self.assertTrue(block["actions_taken"])
        self.assertTrue(block["errors_encountered"])
        self.assertIn("file", block["current_state"])

    def test_long_context_does_not_summarize(self) -> None:
        messages = [{"role": "system", "content": "sys"}]
        messages += [{"role": "user", "content": f"turn {i}"} for i in range(10)]
        compacted, _saved = compact_history(messages, 131072)
        joined = "\n".join(m.get("content") or "" for m in compacted)
        self.assertNotIn("actions_taken", joined)
        self.assertTrue(any((m.get("content") or "").startswith("role:") for m in compacted))

    def test_extract_is_not_prose_only(self) -> None:
        block = extract_structured(
            [
                {
                    "role": "assistant",
                    "content": "Decided to keep the local model.",
                    "tool_calls": [{"function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"}}],
                }
            ]
        )
        self.assertEqual(block["actions_taken"][0]["tool"], "read_file")
        self.assertIn("Decided", block["decisions_made"][0])


class RoutingTests(unittest.TestCase):
    def test_votes(self) -> None:
        simple, _votes = score_request(
            [{"role": "user", "content": "git status"}], None, 40
        )
        self.assertLess(simple, 0.45)
        hard, votes = score_request(
            [{"role": "user", "content": "Refactor the architecture across a multi-file migrate."}],
            None,
            100,
        )
        self.assertGreaterEqual(hard, 0.45)
        self.assertEqual(votes["keywords"], 1.0)
        error_score, votes = score_request(
            [{"role": "tool", "content": "Traceback (most recent call last):\nError: boom"}],
            None,
            300,
        )
        self.assertGreaterEqual(error_score, 0.45)
        self.assertEqual(votes["error_signature"], 1.0)

    def test_adaptive_threshold_persists(self) -> None:
        path = Path(tempfile.mkdtemp()) / "routing_state.json"
        state = RoutingState(path, 0.45)
        messages = [{"role": "user", "content": "same goal please"}]
        for _ in range(50):
            state.observe(messages, "local", escalated=False)
        self.assertLess(state.threshold, 0.45)
        reloaded = RoutingState(path, 0.45)
        self.assertEqual(reloaded.threshold, state.threshold)
        reloaded.reset()
        self.assertEqual(reloaded.threshold, 0.45)


class CacheTests(unittest.TestCase):
    def test_key_order_does_not_change_hash(self) -> None:
        messages = [{"role": "system", "content": "stable"}]
        tools_a = [{"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}}, {"type": "function", "function": {"name": "a", "parameters": {"type": "object", "properties": {"n": {"type": "number", "default": 1.0}}}}}]
        tools_b = [{"function": {"parameters": {"properties": {"n": {"default": 1.0000001, "type": "number"}}, "type": "object"}, "name": "a"}, "type": "function"}, {"function": {"name": "b", "parameters": {"type": "object"}}, "type": "function"}]
        self.assertEqual(prefix_sha256(messages, tools_a)[0], prefix_sha256(messages, tools_b)[0])

    def test_drift_diff(self) -> None:
        path = Path(tempfile.mkdtemp()) / "prefix.json"
        guard = PrefixGuard(path)
        first, drifted, _diff = guard.observe([{"role": "system", "content": "one"}], None)
        self.assertFalse(drifted)
        _second, drifted, diff = guard.observe([{"role": "system", "content": "two"}], None)
        self.assertTrue(drifted)
        self.assertIn("one", diff)
        self.assertNotEqual(first, _second)


class FallbackTests(unittest.TestCase):
    def test_worked_example_matches_the_readme_story(self) -> None:
        costs = per_iteration_costs()
        self.assertAlmostEqual(costs["a_no_cache"], 0.049, places=6)
        self.assertAlmostEqual(costs["b_prefix_cache"], 0.0102, places=6)
        self.assertAlmostEqual(costs["c_cache_compress_local"], 0.0028, places=6)
        self.assertGreater(costs["saved_c_pct"], costs["saved_b_pct"])
        self.assertAlmostEqual(costs["cache_write_once"], 0.05, places=6)

    def test_budget_forces_local_flag(self) -> None:
        path = Path(tempfile.mkdtemp()) / "cost.json"
        tracker = CostTracker(path, 0.01)
        self.assertFalse(tracker.exhausted)
        tracker.add(0.02)
        self.assertTrue(tracker.exhausted)
        again = CostTracker(path, 0.01)
        self.assertTrue(again.exhausted)

    def test_offpeak_window(self) -> None:
        from datetime import datetime, timezone

        self.assertTrue(is_offpeak(datetime(2026, 12, 4, 18, 0, tzinfo=timezone.utc)))
        self.assertFalse(is_offpeak(datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)))
        self.assertTrue(is_offpeak(datetime(2026, 12, 4, 0, 15, tzinfo=timezone.utc)))


class VramTests(unittest.TestCase):
    def test_spark_formula(self) -> None:
        profile = select_profile("spark-x2.5-4b-q4")
        kv = estimate_kv_cache_bytes(profile.num_layers, 16384, "q8_0", profile.num_kv_heads, profile.head_dim)
        f16 = estimate_kv_cache_bytes(profile.num_layers, 16384, "f16", profile.num_kv_heads, profile.head_dim)
        self.assertEqual(kv * 2, f16)
        estimate = estimate_vram(proxy_server.CFG)
        self.assertLess(estimate.total_gb, 4.0)
        self.assertEqual(profile.display, "Spark-X2.5-4B")
        self.assertEqual(profile.quant, "Q4_K_M")


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        proxy_server.ROUTING.reset()
        proxy_server.COSTS.saved_usd = 0.0
        proxy_server.COSTS.budget_usd = None
        proxy_server.COSTS._save()
        self.client_cm = TestClient(proxy_server.app)
        self.client = self.client_cm.__enter__()

    def tearDown(self) -> None:
        self.client_cm.__exit__(None, None, None)

    def test_health_models_metrics(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("vram_estimate_gb", body)
        models = self.client.get("/v1/models").json()
        ids = [row["id"] for row in models["data"]]
        self.assertIn("grok-proxy", ids)
        self.assertIn("spark-x2.5-4b-q4", ids)
        self.assertIn("global.amazon.ergo-1.0", ids)
        metrics = self.client.get("/metrics")
        self.assertEqual(metrics.status_code, 200)
        text = metrics.text
        for name in (
            "proxy_requests_total",
            "proxy_tokens_saved_total",
            "proxy_cache_prefix_hash",
            "proxy_local_routing_failure_total",
            "proxy_toolcall_repair_total",
        ):
            self.assertIn(name, text)

    def test_local_tool_call_is_buffered_and_repaired(self) -> None:
        async def fake_ollama(_client, _messages, tools, _tool_choice, _temperature, _timeout):
            if not tools:
                return {"role": "assistant", "content": "unused"}
            return {
                "role": "assistant",
                "content": '```json\n{"name": "read_file", "arguments": {"path": "src/app.py",}}\n```',
            }

        proxy_server._ollama_complete = fake_ollama  # type: ignore[method-assign]
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "grok-proxy",
                "stream": True,
                "messages": [{"role": "user", "content": "format src/app.py with black"}],
                "tools": [READ_TOOL],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-proxy-route"], "local")
        self.assertIn("text/event-stream", response.headers["content-type"])
        self.assertIn('"finish_reason":"tool_calls"', response.text)
        self.assertIn("read_file", response.text)
        self.assertNotIn("```", response.text)
        self.assertIn('proxy_toolcall_repair_total{result="repaired"}', self.client.get("/metrics").text)

    def test_escalation_counts_metric(self) -> None:
        async def fake_ollama(_client, _messages, tools, _tool_choice, _temperature, _timeout):
            return {"role": "assistant", "content": "I will not call a tool"}

        async def fake_ergo(_client, _body):
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_ergo",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": "{\"path\": \"a.py\"}"},
                                }
                            ],
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 20,
                    "prompt_cache_hit_tokens": 80,
                    "prompt_cache_miss_tokens": 20,
                },
            }

        proxy_server._ollama_complete = fake_ollama  # type: ignore[method-assign]
        proxy_server._call_ergo_with_retry = fake_ergo  # type: ignore[method-assign]
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "grok-proxy",
                "messages": [{"role": "user", "content": "read a.py"}],
                "tools": [READ_TOOL],
                "tool_choice": "required",
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-proxy-route"], "fallback")
        metrics = self.client.get("/metrics").text
        self.assertIn('proxy_toolcall_repair_total{result="escalated"}', metrics)
        self.assertIn('proxy_requests_total{route="fallback"}', metrics)

    def test_context_overflow_local(self) -> None:
        response = self.client.post(
            "/v1/chat/completions",
            headers={"X-Proxy-Force-Local": "true"},
            json={"model": "grok-proxy", "messages": [{"role": "user", "content": "x" * 80000}]},
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"], "context_overflow_local")
        self.assertEqual(response.headers.get("retry-after"), "5")

    def test_ergo_timeout_falls_back_local(self) -> None:
        async def fake_ergo(_client, _body):
            raise UpstreamFailure("ergo", "timeout after 30s")

        async def fake_ollama(_client, _messages, _tools, _tool_choice, _temperature, _timeout):
            return {"role": "assistant", "content": "local pong"}

        proxy_server._call_ergo_with_retry = fake_ergo  # type: ignore[method-assign]
        proxy_server._ollama_complete = fake_ollama  # type: ignore[method-assign]
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "grok-proxy",
                "messages": [{"role": "user", "content": "Please refactor the architecture of the multi-file migrate."}],
            },
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["x-proxy-route"], "fallback")
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "local pong")

    def test_prefix_logged_header(self) -> None:
        async def fake_ollama(_client, _messages, _tools, _tool_choice, _temperature, _timeout):
            return {"role": "assistant", "content": "ok"}

        proxy_server._ollama_complete = fake_ollama  # type: ignore[method-assign]
        first = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "grok-proxy",
                "messages": [{"role": "system", "content": "same"}, {"role": "user", "content": "hi"}],
            },
        )
        second = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "grok-proxy",
                "messages": [{"role": "system", "content": "same"}, {"role": "user", "content": "hi again"}],
            },
        )
        self.assertEqual(first.headers["x-proxy-prefix-sha256"], second.headers["x-proxy-prefix-sha256"])


if __name__ == "__main__":
    unittest.main()
