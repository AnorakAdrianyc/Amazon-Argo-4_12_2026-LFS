"""Normalize, validate, repair, and re-emit local tool calls.

Every local completion that was produced while tools were declared passes
through :func:`resolve_local_tool_turn` before the client sees it. A local
turn with a non-empty tools list is executed with ``stream=false`` by the
server; :func:`synthesize_sse` then builds the OpenAI SSE the client asked
for, so a partial or invalid tool call is never forwarded.
"""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

log = logging.getLogger("grok_proxy.toolcall")

CompleteFn = Callable[[list[dict[str, Any]], float], Awaitable[dict[str, Any]]]

_FENCE_RE = re.compile(r"```(?:json|JSON|javascript)?\s*([\s\S]*?)```", re.MULTILINE)


@dataclass
class ToolTurnResult:
    ok: bool
    result: str
    message: dict[str, Any]
    errors: list[str] = field(default_factory=list)
    repaired: bool = False
    escalated: bool = False

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return list(self.message.get("tool_calls") or [])


def _new_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def content_text(message: dict[str, Any] | None) -> str:
    if not message:
        return ""
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "\n".join(parts)
    return str(content)


def strip_noise(text: str) -> str:
    """Drop a BOM, markdown fences, and leading or trailing prose around JSON."""

    cleaned = text.lstrip("\ufeff").strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        cleaned = match.group(1).strip()
    else:
        cleaned = cleaned.strip("`").strip()
    obj = cleaned.find("{")
    arr = cleaned.find("[")
    starts = [i for i in (obj, arr) if i >= 0]
    if not starts:
        return cleaned
    start = min(starts)
    end_obj = cleaned.rfind("}")
    end_arr = cleaned.rfind("]")
    end = max(end_obj, end_arr)
    if end > start:
        return cleaned[start : end + 1].strip()
    return cleaned[start:].strip()


def strip_trailing_commas(src: str) -> str:
    out: list[str] = []
    in_str = False
    esc = False
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and src[j] in " \t\r\n":
                j += 1
            if j < n and src[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def close_unbalanced(src: str) -> str:
    out: list[str] = []
    stack: list[str] = []
    in_str = False
    esc = False
    pairs = {"{": "}", "[": "]"}
    closers = {"}": "{", "]": "["}
    for ch in src:
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch in pairs:
            stack.append(ch)
            out.append(ch)
            continue
        if ch in closers:
            if stack and stack[-1] == closers[ch]:
                stack.pop()
                out.append(ch)
            continue
        out.append(ch)
    for opener in reversed(stack):
        out.append(pairs[opener])
    return "".join(out)


def singles_to_doubles(src: str) -> str:
    """Convert a single-quoted JSON-like blob to double quotes.

    Only used after ``json.loads`` has already failed.
    """

    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                out.append(src[i])
                if src[i] == "\\":
                    i += 1
                    if i < n:
                        out.append(src[i])
                elif src[i] == '"':
                    i += 1
                    break
                i += 1
            continue
        if ch == "'":
            out.append('"')
            i += 1
            while i < n:
                c = src[i]
                if c == "\\":
                    out.append(c)
                    i += 1
                    if i < n:
                        out.append(src[i])
                        i += 1
                    continue
                if c == "'":
                    out.append('"')
                    i += 1
                    break
                if c == '"':
                    out.append('\\"')
                    i += 1
                    continue
                out.append(c)
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_json_lenient(src: str, allow_repair: bool) -> tuple[Any | None, str | None, bool]:
    """Return ``(value, error, repaired)``.

    Repair order, each applied only when the previous parse failed:
    trailing commas, unbalanced brackets, then single-to-double quotes.
    """

    text = src.strip()
    if not text:
        return None, "empty JSON", False
    try:
        return json.loads(text), None, False
    except json.JSONDecodeError as exc:
        first_error = str(exc)
    if not allow_repair:
        return None, first_error, False
    repaired = close_unbalanced(strip_trailing_commas(text))
    try:
        return json.loads(repaired), None, True
    except json.JSONDecodeError:
        pass
    quoted = close_unbalanced(strip_trailing_commas(singles_to_doubles(repaired)))
    try:
        return json.loads(quoted), None, True
    except json.JSONDecodeError as exc:
        return None, str(exc), False


def unwrap_encoded(value: Any, allow_repair: bool) -> tuple[Any, bool]:
    """Unwrap a JSON value that was stringified once or twice."""

    repaired = False
    current = value
    for _ in range(2):
        if not isinstance(current, str):
            break
        parsed, err, _did = parse_json_lenient(current, allow_repair)
        if err is not None or parsed is None:
            break
        repaired = True
        current = parsed
    return current, repaired


def tool_name_of(tool: dict[str, Any]) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    if isinstance(tool.get("name"), str):
        return tool["name"]
    return ""


def tool_schema_of(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function") if isinstance(tool, dict) else None
    if isinstance(fn, dict) and isinstance(fn.get("parameters"), dict):
        return fn["parameters"]
    if isinstance(tool, dict) and isinstance(tool.get("parameters"), dict):
        return tool["parameters"]
    return {}


def normalize_tool_key(name: str) -> str:
    spaced = re.sub(r"[\s\-]+", "_", name.strip())
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", spaced)
    snake = re.sub(r"__+", "_", snake)
    return snake.lower()


def declared_names(tools: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for tool in tools or []:
        name = tool_name_of(tool)
        if name and name not in names:
            names.append(name)
    return names


def resolve_tool_name(name: str, tools: list[dict[str, Any]] | None) -> str | None:
    names = declared_names(tools)
    if name in names:
        return name
    folded = {existing.lower(): existing for existing in names}
    if name.lower() in folded:
        return folded[name.lower()]
    normalized = {normalize_tool_key(existing): existing for existing in names}
    key = normalize_tool_key(name)
    if key in normalized:
        return normalized[key]
    return None


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def coerce_types(value: Any, schema: dict[str, Any] | None) -> Any:
    if not isinstance(schema, dict):
        return value
    expected = schema.get("type")
    types = expected if isinstance(expected, list) else ([expected] if isinstance(expected, str) else [])
    if isinstance(value, str):
        stripped = value.strip()
        wants_number = "number" in types or "integer" in types
        if wants_number and re.fullmatch(r"-?\d+(?:\.\d+)?", stripped or ""):
            if "integer" in types and "number" not in types:
                if "." in stripped:
                    number = float(stripped)
                    if not number.is_integer():
                        return value
                    return int(number)
                return int(stripped)
            return float(stripped) if "." in stripped else int(stripped)
        if "boolean" in types and stripped.lower() in {"true", "false"}:
            return stripped.lower() == "true"
        if ("object" in types or "array" in types) and stripped[:1] in "{[":
            parsed, err, _did = parse_json_lenient(stripped, allow_repair=True)
            if err is None:
                return coerce_types(parsed, schema)
    if isinstance(value, dict) and ("object" in types or not types):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        return {
            key: coerce_types(item, props.get(key) if isinstance(props, dict) else None)
            for key, item in value.items()
        }
    if isinstance(value, list) and ("array" in types or not types):
        item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        return [coerce_types(item, item_schema) for item in value]
    return value


def _jsonschema_errors(value: Any, schema: dict[str, Any]) -> list[str]:
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.exceptions import SchemaError
    except ImportError:
        return []
    try:
        validator = Draft202012Validator(schema)
    except SchemaError:
        return []
    found: list[str] = []
    try:
        for err in validator.iter_errors(value):
            loc = "$." + ".".join(str(part) for part in err.path) if err.path else "$"
            found.append(f"{loc}: {err.message}")
    except SchemaError:
        return []
    return found


def validate_schema(value: Any, schema: dict[str, Any] | None, path: str = "$") -> list[str]:
    """Recursive required / type / enum / object / array check.

    jsonschema is a second pass for constraints this walker does not cover
    (``minLength``, numeric bounds). The walker remains the source of the
    short errors sent back to the local model.
    """

    if not schema:
        return []
    errors: list[str] = []
    expected = schema.get("type")
    types = expected if isinstance(expected, list) else ([expected] if isinstance(expected, str) else [])
    if types and not any(_type_ok(value, item) for item in types):
        errors.append(f"{path}: expected {expected}, got {type(value).__name__}")
        return errors
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']!r}")
    if isinstance(value, dict) and (not types or "object" in types):
        required = schema.get("required") if isinstance(schema.get("required"), list) else []
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for key in required:
            if key not in value:
                errors.append(f"{path}.{key}: required property missing")
        for key, sub in props.items():
            if key in value and isinstance(sub, dict):
                errors.extend(validate_schema(value[key], sub, f"{path}.{key}"))
    if isinstance(value, list) and (not types or "array" in types):
        item_schema = schema.get("items") if isinstance(schema.get("items"), dict) else None
        if item_schema:
            for index, item in enumerate(value):
                errors.extend(validate_schema(item, item_schema, f"{path}[{index}]"))
    if not errors:
        for extra in _jsonschema_errors(value, schema):
            if extra not in errors:
                errors.append(extra)
    return errors


def schema_for_name(name: str, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
    for tool in tools or []:
        if tool_name_of(tool) == name:
            return tool_schema_of(tool)
    return {}


def _arguments_from_raw(raw: Any, schema: dict[str, Any], allow_repair: bool) -> tuple[Any, str | None, bool]:
    repaired = False
    value = raw
    if isinstance(value, str):
        parsed, err, did = parse_json_lenient(value, allow_repair)
        if err is not None:
            return None, f"arguments are not valid JSON: {err}", False
        repaired = did
        value = parsed
    value, unwrapped = unwrap_encoded(value, allow_repair)
    repaired = repaired or unwrapped
    if allow_repair:
        coerced = coerce_types(value, schema)
        if coerced != value:
            repaired = True
        value = coerced
    if isinstance(value, str):
        return None, "arguments were a string and did not unwrap to an object", repaired
    return value, None, repaired


def _iter_raw_calls(message: dict[str, Any], allow_repair: bool) -> tuple[list[dict[str, Any]], bool]:
    calls: list[dict[str, Any]] = []
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for item in tool_calls:
            if isinstance(item, dict):
                calls.append(item)
    legacy = message.get("function_call")
    if isinstance(legacy, dict):
        calls.append({"id": legacy.get("id"), "type": "function", "function": legacy})
    if calls:
        return calls, False
    text = strip_noise(content_text(message))
    if not text:
        return [], False
    parsed, err, did = parse_json_lenient(text, allow_repair=allow_repair)
    if err is not None or parsed is None:
        return [], False
    return _calls_from_parsed_content(parsed), bool(did)


def _calls_from_parsed_content(parsed: Any) -> list[dict[str, Any]]:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if not isinstance(parsed, dict):
        return []
    if isinstance(parsed.get("tool_calls"), list):
        return [item for item in parsed["tool_calls"] if isinstance(item, dict)]
    if isinstance(parsed.get("function_call"), dict):
        return [{"function": parsed["function_call"]}]
    if "name" in parsed or "function" in parsed:
        return [parsed]
    return []


def _call_name_and_args(raw: dict[str, Any]) -> tuple[str, Any, str | None]:
    fn = raw.get("function") if isinstance(raw.get("function"), dict) else None
    name = ""
    arguments: Any = {}
    call_id = raw.get("id") if isinstance(raw.get("id"), str) else None
    if fn:
        name = fn.get("name") if isinstance(fn.get("name"), str) else ""
        arguments = fn.get("arguments")
    else:
        name = raw.get("name") if isinstance(raw.get("name"), str) else ""
        arguments = raw.get("arguments")
    if arguments is None:
        arguments = {}
    return name, arguments, call_id


def specific_tool_choice(tool_choice: Any) -> str | None:
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return fn["name"]
        if isinstance(tool_choice.get("name"), str):
            return tool_choice["name"]
    return None


def _prose_around_payload(text: str) -> str:
    """Text that is not the JSON tool payload, so fences are not echoed."""

    cleaned = text.lstrip("\ufeff").strip()
    match = _FENCE_RE.search(cleaned)
    if match:
        before = cleaned[: match.start()].strip()
        after = cleaned[match.end() :].strip()
        return "\n".join(part for part in (before, after) if part).strip()
    stripped = strip_noise(cleaned)
    if stripped and stripped in cleaned:
        return cleaned.replace(stripped, "", 1).strip()
    return ""


def normalize_and_validate(
    message: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    allow_repair: bool,
) -> ToolTurnResult:
    text = content_text(message)
    raw_calls, content_repaired = _iter_raw_calls(message, allow_repair)
    choice = tool_choice if isinstance(tool_choice, str) else None
    forced = specific_tool_choice(tool_choice)
    errors: list[str] = []
    repaired = content_repaired
    built: list[dict[str, Any]] = []

    if choice == "none" or tool_choice == "none":
        return ToolTurnResult(
            ok=True,
            result="repaired" if raw_calls else "ok",
            message={"role": "assistant", "content": text or ""},
            repaired=bool(raw_calls),
        )

    for index, raw in enumerate(raw_calls):
        name, arguments, call_id = _call_name_and_args(raw)
        if not name:
            errors.append(f"tool_calls[{index}]: missing function name")
            continue
        resolved = resolve_tool_name(name, tools)
        if resolved is None:
            errors.append(
                f"tool_calls[{index}]: unknown tool {name!r}; declared={declared_names(tools)}"
            )
            continue
        if resolved != name:
            repaired = True
        if forced and resolved != forced:
            allowed = resolve_tool_name(forced, tools) or forced
            if resolved != allowed:
                errors.append(
                    f"tool_calls[{index}]: tool_choice allows only {allowed!r}, got {resolved!r}"
                )
                continue
        schema = schema_for_name(resolved, tools)
        parsed_args, arg_err, arg_repaired = _arguments_from_raw(arguments, schema, allow_repair)
        repaired = repaired or arg_repaired
        if arg_err:
            errors.append(f"tool_calls[{index}] ({resolved}): {arg_err}")
            continue
        schema_errors = validate_schema(parsed_args, schema, path=resolved)
        if schema_errors:
            errors.extend(f"tool_calls[{index}]: {item}" for item in schema_errors)
            continue
        if not isinstance(parsed_args, (dict, list)):
            errors.append(
                f"tool_calls[{index}] ({resolved}): arguments must be a JSON object or array"
            )
            continue
        built.append(
            {
                "id": call_id or _new_id(),
                "type": "function",
                "function": {
                    "name": resolved,
                    "arguments": json.dumps(
                        parsed_args, ensure_ascii=False, separators=(",", ":"), sort_keys=True
                    ),
                },
            }
        )

    required = choice == "required" or tool_choice == "required"
    if required and not built:
        if not errors:
            errors.append("tool_choice is required but the model returned no tool call")
        return ToolTurnResult(
            ok=False,
            result="failed",
            message={"role": "assistant", "content": text or None},
            errors=errors,
        )

    if errors:
        return ToolTurnResult(
            ok=False,
            result="failed",
            message={"role": "assistant", "content": text or None},
            errors=errors,
            repaired=repaired,
        )

    assistant: dict[str, Any] = {"role": "assistant", "content": text or None}
    if built:
        native = bool(message.get("tool_calls") or message.get("function_call"))
        if not native:
            prose = _prose_around_payload(text)
            assistant["content"] = prose or None
        assistant["tool_calls"] = built
    elif not assistant["content"]:
        assistant["content"] = text or ""
    return ToolTurnResult(
        ok=True,
        result="repaired" if repaired else "ok",
        message=assistant,
        repaired=repaired,
    )


def corrective_system_message(
    invalid_message: dict[str, Any],
    errors: list[str],
    tools: list[dict[str, Any]] | None,
) -> str:
    schema_blob = [
        {"name": tool_name_of(tool), "parameters": tool_schema_of(tool)} for tool in tools or []
    ]
    invalid = {
        "content": content_text(invalid_message),
        "tool_calls": invalid_message.get("tool_calls"),
        "function_call": invalid_message.get("function_call"),
    }
    return (
        "Your previous tool call was invalid and was rejected before it reached the user.\n"
        "Invalid tool call:\n"
        f"{json.dumps(invalid, ensure_ascii=False, default=str)}\n\n"
        "Validation error:\n"
        + "\n".join(f"- {item}" for item in errors)
        + "\n\nTool schema:\n"
        + json.dumps(schema_blob, ensure_ascii=False, sort_keys=True)
        + "\n\nReply with ONLY a JSON object of this shape and nothing else:\n"
        '{"tool_calls":[{"name":"<declared tool name>","arguments":{}}]}\n'
        "No markdown fences. No prose. Arguments must satisfy the schema. "
        "Use only declared tool names."
    )


async def resolve_local_tool_turn(
    raw_message: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    tool_choice: Any,
    base_messages: list[dict[str, Any]],
    complete_fn: CompleteFn | None,
    max_repair_attempts: int,
    escalate_on_fail: bool,
) -> ToolTurnResult:
    """Validate one local completion.

    ``max_repair_attempts`` of 0 only normalizes. 1 allows syntactic repair.
    2 or more also performs the single temperature-0 corrective retry.
    """

    allow_repair = max_repair_attempts >= 1
    parsed = normalize_and_validate(raw_message, tools, tool_choice, allow_repair=allow_repair)
    if parsed.ok:
        parsed.result = "repaired" if parsed.repaired else "ok"
        return parsed

    if max_repair_attempts >= 2 and complete_fn is not None:
        corrective = corrective_system_message(raw_message, parsed.errors, tools)
        retry_messages = list(base_messages) + [{"role": "system", "content": corrective}]
        log.info("tool call invalid; corrective local retry (temperature 0)")
        try:
            retried = await complete_fn(retry_messages, 0.0)
        except Exception as exc:  # noqa: BLE001 — caller decides escalation
            log.warning("corrective local retry failed: %s", exc)
            retried = None
        if isinstance(retried, dict):
            second = normalize_and_validate(retried, tools, tool_choice, allow_repair=True)
            if second.ok:
                second.result = "retried"
                second.repaired = True
                return second
            parsed = second

    parsed.ok = False
    if escalate_on_fail:
        parsed.result = "escalated"
        parsed.escalated = True
    else:
        parsed.result = "failed"
    return parsed


def openai_completion(
    message: dict[str, Any],
    model: str,
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    return {
        "id": "chatcmpl-" + uuid.uuid4().hex[:24],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage
        or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def synthesize_sse(
    message: dict[str, Any], model: str, usage: dict[str, int] | None = None
) -> list[str]:
    """OpenAI-style SSE chunks from an already validated message."""

    completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    def chunk(delta: dict[str, Any], finish: str | None, include_usage: bool = False) -> str:
        body: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if include_usage and usage:
            body["usage"] = usage
        return "data: " + json.dumps(body, ensure_ascii=False, separators=(",", ":")) + "\n\n"

    lines = [chunk({"role": "assistant"}, None)]
    content = message.get("content")
    if isinstance(content, str) and content:
        lines.append(chunk({"content": content}, None))
    for index, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        arguments = fn.get("arguments")
        if not isinstance(arguments, str):
            arguments = json.dumps(
                arguments or {}, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )
        lines.append(
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": call.get("id") or _new_id(),
                            "type": "function",
                            "function": {"name": fn.get("name") or "", "arguments": arguments},
                        }
                    ]
                },
                None,
            )
        )
    finish = "tool_calls" if message.get("tool_calls") else "stop"
    lines.append(chunk({}, finish, include_usage=True))
    lines.append("data: [DONE]\n\n")
    return lines
