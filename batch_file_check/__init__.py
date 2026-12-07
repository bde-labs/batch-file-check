"""Offline batch input validation and result reconciliation."""
import json
import re
from typing import Any, Iterator, TypedDict


class Finding(TypedDict):
    file: str
    location: str
    check_id: str
    severity: str
    message: str


Summary = dict[str, int]


def is_exact_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and value.strip() != ""


def count_embedding_inputs(value: Any) -> int:
    if isinstance(value, str):
        return 1
    if isinstance(value, list):
        if value and all(is_exact_int(item) for item in value):
            return 1
        return len(value)
    return 0


def _check_json_depth(text: str, max_depth: int = 128) -> None:
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON nesting too deep")
        elif ch in "}]":
            depth -= 1


def parse_strict_json(text: str) -> Any:
    def constant(value: str) -> None:
        raise ValueError("invalid constant: " + value)

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate key: " + key)
            result[key] = value
        return result
    _check_json_depth(text)
    try:
        return json.loads(text, parse_constant=constant, object_pairs_hook=pairs)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc


def split_jsonl_lines(text: str) -> list[str]:
    if text.endswith("\n"):
        text = text[:-1]
    return [line[:-1] if line.endswith("\r") else line for line in text.split("\n")]


def finding(file: str, location: str | int, check_id: str, message: str, severity: str = "error") -> Finding:
    return {"file": file, "location": str(location), "check_id": check_id,
            "severity": severity, "message": message}


def byte_size(size: int | None, label: str, decimal: int, binary: int) -> list[Finding]:
    if size is None or size <= decimal:
        return []
    severity = "error" if size > binary else "warning"
    return [finding(label, "file", "file-size", "File exceeds the batch size limit", severity)]


def check_openai_byte_size(byte_size: int | None, file_label: str) -> list[Finding]:
    return byte_size_check(byte_size, file_label, 200_000_000, 209_715_200)


def check_anthropic_byte_size(byte_size: int | None, file_label: str) -> list[Finding]:
    return byte_size_check(byte_size, file_label, 256_000_000, 268_435_456)


byte_size_check = byte_size
ENDPOINTS = {"/v1/responses", "/v1/chat/completions", "/v1/embeddings", "/v1/completions", "/v1/moderations", "/v1/images/generations", "/v1/images/edits"}
DEFAULT_MODERATION_MODEL = "omni-moderation-latest"
DEFAULT_IMAGE_EDIT_MODEL = "gpt-image-2.6-sunburst"
# Endpoints whose API reference documents a default for an omitted body.model.
# /v1/images/generations is not here: its reference says to specify a model.
DEFAULT_MODELS = {
    "/v1/moderations": DEFAULT_MODERATION_MODEL,
    "/v1/images/edits": DEFAULT_IMAGE_EDIT_MODEL,
}
UNSUPPORTED_BATCH_MODERATION_MODELS = {"omni-moderation-csam-latest"}
ID_PATTERN = re.compile(r"[a-zA-Z0-9_-]{1,64}", re.ASCII)


def is_valid_anthropic_custom_id(value: Any) -> bool:
    return isinstance(value, str) and ID_PATTERN.fullmatch(value) is not None


def jsonl_objects(text: str, label: str, findings: list[Finding]) -> Iterator[tuple[int, dict[str, Any]]]:
    for line_no, line in enumerate(split_jsonl_lines(text), 1):
        if not line.strip():
            findings.append(finding(label, line_no, "blank-line", "Blank line"))
            continue
        try:
            obj = parse_strict_json(line)
        except ValueError:
            findings.append(finding(label, line_no, "json-parse", "Invalid JSON"))
            continue
        if not isinstance(obj, dict):
            findings.append(finding(label, line_no, "line-shape", "Line must be an object"))
            continue
        yield line_no, obj


def check_openai_input_text(text: str, file_label: str, byte_size: int | None = None) -> list[Finding]:
    findings = check_openai_byte_size(byte_size, file_label)
    seen = {}
    first_url = first_model = None
    embeddings = 0
    lines = split_jsonl_lines(text)
    for line, obj in jsonl_objects(text, file_label, findings):
        def add(code: str, message: str, severity: str = "error") -> None:
            findings.append(finding(file_label, line, code, message, severity))
        if set(obj) != {"custom_id", "method", "url", "body"}:
            add("line-shape", "Line must contain exactly custom_id, method, url, and body")
        if "custom_id" in obj:
            cid = obj["custom_id"]
            if not is_non_empty_str(cid):
                add("custom-id", "custom_id must be a non-empty string")
            elif cid in seen:
                add("duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at line {seen[cid]})")
            else:
                seen[cid] = line
        if "method" in obj and (not isinstance(obj["method"], str) or obj["method"] != "POST"):
            add("method", f"method must be 'POST', got {obj['method']!r}")
        url = obj.get("url")
        if "url" in obj:
            if not isinstance(url, str) or url not in ENDPOINTS:
                add("url", "url must be a supported batch endpoint")
            elif first_url is None:
                first_url = url
            elif url != first_url:
                add("mixed-url", f"url {url!r} does not match file endpoint {first_url!r}")
        if "body" in obj:
            body = obj["body"]
            if not isinstance(body, dict):
                add("body-shape", "body must be an object")
                continue
            if isinstance(url, str) and url in DEFAULT_MODELS and "model" not in body:
                model = DEFAULT_MODELS[url]
            else:
                model = body.get("model")
            if not is_non_empty_str(model):
                add("model", "body.model must be a non-empty string")
            else:
                if url == "/v1/moderations" and model in UNSUPPORTED_BATCH_MODERATION_MODELS:
                    add("unsupported-model", f"Model {model!r} is not supported in moderation batches")
                if first_model is None:
                    first_model = model
                elif model != first_model:
                    add("mixed-model", f"body.model {model!r} does not match file model {first_model!r}")
            if url == "/v1/moderations":
                value = body.get("input")
                if not ((isinstance(value, str) and value != "") or (isinstance(value, list) and value)):
                    add("moderation-input", "body.input must be a non-empty string or list")
                if body.get("stream") is True:
                    add("stream-unsupported", "Streaming is not supported for moderation batches")
            elif body.get("stream") is True:
                add("stream-warning", "Streaming may not be supported in a batch", "warning")
            if url == "/v1/embeddings":
                embeddings += count_embedding_inputs(body.get("input"))
    if sum(bool(line.strip()) for line in lines) > 50_000:
        findings.append(finding(file_label, "file", "request-count", "More than 50000 requests"))
    if embeddings > 50_000:
        findings.append(finding(file_label, "file", "embedding-input-count", "More than 50000 embedding inputs"))
    return findings


def anthropic_items(data: Any, label: str, findings: list[Finding]) -> list[Any]:
    if not isinstance(data, dict):
        findings.append(finding(label, "file", "root-shape", "Root must contain only requests"))
        return []
    if set(data) != {"requests"}:
        findings.append(finding(label, "file", "root-shape", "Root must contain only requests"))
    requests = data.get("requests")
    if not isinstance(requests, list) or not requests:
        if set(data) == {"requests"} or "requests" in data:
            findings.append(finding(label, "file", "root-shape", "requests must be a non-empty list"))
        return []
    return requests


def check_anthropic_input_data(data: Any, file_label: str, byte_size: int | None = None) -> list[Finding]:
    findings = check_anthropic_byte_size(byte_size, file_label)
    requests = anthropic_items(data, file_label, findings)
    if len(requests) > 100_000:
        findings.append(finding(file_label, "file", "request-count", "More than 100000 requests"))
    seen = {}
    for idx, item in enumerate(requests):
        def add(code: str, message: str) -> None:
            findings.append(finding(file_label, idx, code, message))
        if not isinstance(item, dict):
            add("item-shape", "Request must be an object")
            continue
        if set(item) != {"custom_id", "params"}:
            add("item-shape", "Request must contain exactly custom_id and params")
        if "custom_id" in item:
            cid = item["custom_id"]
            if not is_valid_anthropic_custom_id(cid):
                add("custom-id", f"custom_id {cid!r} must match ^[a-zA-Z0-9_-]{{1,64}}$ (ASCII)")
            if isinstance(cid, str):
                if cid in seen:
                    add("duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at index {seen[cid]})")
                else:
                    seen[cid] = idx
        if "params" not in item:
            continue
        params = item["params"]
        if not isinstance(params, dict):
            add("params-shape", "params must be an object")
            continue
        if not is_non_empty_str(params.get("model")):
            add("model", "params.model must be a non-empty string")
        tokens = params.get("max_tokens")
        if not is_exact_int(tokens) or tokens < 0:
            add("max-tokens", "params.max_tokens must be a non-negative integer")
        elif tokens == 0:
            add("max-tokens-zero", "params.max_tokens=0 is not allowed: cache pre-warming is not supported in a batch")
        if not isinstance(params.get("messages"), list) or not params["messages"]:
            add("messages", "params.messages must be a non-empty list")
        if params.get("stream") is True:
            add("refused-param", "params.stream=true is not supported in a batch")
        for key in ("speed", "fallbacks"):
            if key in params:
                add("refused-param", f"params.{key} is not supported in a batch")
    return findings


def check_anthropic_input_text(text: str, file_label: str, byte_size: int | None = None) -> list[Finding]:
    try:
        data = parse_strict_json(text)
    except ValueError:
        return check_anthropic_byte_size(byte_size, file_label) + [finding(file_label, "file", "json-parse", "Invalid JSON")]
    return check_anthropic_input_data(data, file_label, byte_size)


def input_ids_jsonl(text: str, label: str, findings: list[Finding]) -> dict[str, int]:
    ids = {}
    for line, obj in jsonl_objects(text, label, findings):
        cid = obj.get("custom_id")
        if not is_non_empty_str(cid):
            findings.append(finding(label, line, "custom-id", "custom_id must be a non-empty string"))
        elif cid in ids:
            findings.append(finding(label, line, "duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at line {ids[cid]})"))
        else:
            ids[cid] = line
    return ids


def input_ids_anthropic(text: str, label: str, findings: list[Finding]) -> dict[str, int]:
    try:
        data = parse_strict_json(text)
    except ValueError:
        findings.append(finding(label, "file", "json-parse", "Invalid JSON"))
        return {}
    ids = {}
    seen = {}
    for idx, item in enumerate(anthropic_items(data, label, findings)):
        if not isinstance(item, dict):
            findings.append(finding(label, idx, "item-shape", "Request must be an object"))
            continue
        if set(item) != {"custom_id", "params"}:
            findings.append(finding(label, idx, "item-shape", "Request must contain exactly custom_id and params"))
        if "custom_id" not in item:
            continue
        cid = item["custom_id"]
        if not is_valid_anthropic_custom_id(cid):
            findings.append(finding(label, idx, "custom-id", f"custom_id {cid!r} must match ^[a-zA-Z0-9_-]{{1,64}}$ (ASCII)"))
        if isinstance(cid, str):
            if cid in seen:
                findings.append(finding(label, idx, "duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at index {seen[cid]})"))
            else:
                seen[cid] = idx
                if is_valid_anthropic_custom_id(cid):
                    ids[cid] = idx
    return ids


def reconcile_openai(input_text: str, input_label: str, result_files: list[tuple[str, str]]) -> tuple[list[Finding], Summary]:
    findings: list[Finding] = []
    ids = input_ids_jsonl(input_text, input_label, findings)
    seen = {}
    summary = dict(input=len(ids), ok=0, expired=0, other_failed=0, missing=0)
    for label, text in result_files:
        for line, obj in jsonl_objects(text, label, findings):
            cid = obj.get("custom_id")
            if not is_non_empty_str(cid):
                findings.append(finding(label, line, "custom-id", "custom_id must be a non-empty string"))
                continue
            unknown = cid not in ids
            duplicate = cid in seen
            if unknown:
                findings.append(finding(label, line, "unknown-custom-id", f"custom_id {cid!r} is not present in {input_label}"))
            if duplicate:
                findings.append(finding(label, line, "duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at {seen[cid][0]}:{seen[cid][1]})"))
            else:
                seen[cid] = (label, line)
            if unknown or duplicate:
                continue
            err = obj.get("error")
            response = obj.get("response")
            if err is not None:
                if isinstance(err, dict) and err.get("code") == "batch_expired":
                    summary["expired"] += 1
                    findings.append(finding(label, line, "result-expired", f"custom_id {cid!r} expired (batch_expired)", "warning"))
                else:
                    summary["other_failed"] += 1
                    findings.append(finding(label, line, "result-failed", f"custom_id {cid!r} failed", "warning"))
            elif isinstance(response, dict) and is_exact_int(response.get("status_code")):
                status = response["status_code"]
                if status == 200:
                    summary["ok"] += 1
                else:
                    summary["other_failed"] += 1
                    findings.append(finding(label, line, "result-failed", f"custom_id {cid!r} failed with status_code {status}", "warning"))
            else:
                summary["other_failed"] += 1
                findings.append(finding(label, line, "result-shape", f"custom_id {cid!r} has no valid response status_code"))
    for cid, line in ids.items():
        if cid not in seen:
            summary["missing"] += 1
            findings.append(finding(input_label, line, "missing-result", f"Missing result for custom_id {cid!r}"))
    return findings, summary


def reconcile_anthropic(input_text: str, input_label: str, result_text: str, result_label: str) -> tuple[list[Finding], Summary]:
    findings: list[Finding] = []
    ids = input_ids_anthropic(input_text, input_label, findings)
    seen = {}
    summary = dict(succeeded=0, errored=0, canceled=0, expired=0, missing=0)
    allowed = {"succeeded", "errored", "canceled", "expired"}
    for line, obj in jsonl_objects(result_text, result_label, findings):
        cid = obj.get("custom_id")
        valid_id = is_non_empty_str(cid)
        if not valid_id:
            findings.append(finding(result_label, line, "custom-id", "custom_id must be a non-empty string"))
        result = obj.get("result")
        kind = result.get("type") if isinstance(result, dict) else None
        valid_type = isinstance(kind, str) and kind in allowed
        if not valid_type:
            findings.append(finding(result_label, line, "result-type", f"result.type must be one of succeeded, errored, canceled, expired; got {kind!r}"))
        if not valid_id:
            continue
        unknown = cid not in ids
        duplicate = cid in seen
        if unknown:
            findings.append(finding(result_label, line, "unknown-custom-id", f"custom_id {cid!r} is not present in {input_label}"))
        if duplicate:
            findings.append(finding(result_label, line, "duplicate-custom-id", f"Duplicate custom_id {cid!r} (first seen at line {seen[cid]})"))
        else:
            seen[cid] = line
        if unknown or duplicate or not valid_type:
            continue
        summary[kind] += 1
        if kind == "errored":
            outer = result.get("error")
            inner = outer.get("error") if isinstance(outer, dict) else None
            error_type = inner.get("type") if isinstance(inner, dict) else None
            detail = f" ({error_type})" if is_non_empty_str(error_type) else ""
            if error_type == "invalid_request_error":
                detail += " validation"
            findings.append(finding(result_label, line, "result-errored", f"custom_id {cid!r} errored{detail}", "warning"))
        elif kind in ("canceled", "expired"):
            findings.append(finding(result_label, line, "result-" + kind, f"custom_id {cid!r} {kind}", "warning"))
    for cid, idx in ids.items():
        if cid not in seen:
            summary["missing"] += 1
            findings.append(finding(input_label, idx, "missing-result", f"Missing result for custom_id {cid!r}"))
    return findings, summary
