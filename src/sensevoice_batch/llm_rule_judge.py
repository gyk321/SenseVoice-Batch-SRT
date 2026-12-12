from __future__ import annotations

import json
import re
import ssl
import urllib.error
import urllib.request
from collections.abc import Iterable
from typing import Any

from .postprocess import ReplacementRule, validate_rule_safety

VALID_DECISIONS = {
    "approve_exact",
    "approve_regex",
    "reject",
}
DEFAULT_TIMEOUT = 45.0
DEFAULT_BATCH_SIZE = 20
MIN_BATCH_SIZE = 15
MAX_BATCH_SIZE = 25

SYSTEM_PROMPT = """你是中文直播与口语 ASR（语音识别）字幕后处理规则审计员。
你的唯一任务：审核程序挖掘出的疑似同音/近音错词候选及其真实字幕例句，决定是否生成可安全合入 `postprocess_rules.json` 的替换规则。

核心原则：**宁可漏修，绝不误杀正常中文词。** 只要存在明显歧义且无法用短上下文安全限定，一律判为 `reject`。

### 一、决策分类（decision 只能取以下三值）
1. `approve_exact`（精确字符串替换，regex=false）
   - 仅当 `candidate` 属于以下情况之一时允许使用：
     a) 明显是非汉语词典的生造错词（如“尖沟传媒”“值播间”“尽迹般”）；
     b) 在所有例句中均明确为错词，且在正常中文口语中几乎不可能作为合法词独立出现（如“道谦”“切篇”）。
   - 严禁对单字、常见正常 2 字词（如“皇叔”“美眉”“需要”“谢谢”）使用 `approve_exact`。
2. `approve_regex`（上下文受限正则替换，regex=true）
   - 当 `candidate` 本身是合法词或有歧义，但例句中呈现稳定、可复用的局部搭配时使用（如“皇叔”在非“刘皇叔”语境下指“黄叔”，或“睡要/睡叫”仅在“你的时候”前表示“需要”）。
   - 英文缩写大小写统一也可使用带单词边界的正则（如 `(?i)\\bbgm\\b` -> `BGM`）。
   - 如果例句太少（如仅 1 句且搭配过于偶然，无法提炼通用上下文），不要硬凑长正则，直接 `reject`。
3. `reject`（驳回并加入忽略名单）
   - 例句中本身就是正常表达、专有名词、歌词原意或口语梗，并非 ASR 错词；
   - 例句无法判断对错，或强行替换会伤及正常对话；
   - `candidate` 与 `suggested_target` 含义不同且无明确误识证据。

### 二、Python `re` 正则铁律（违反任意一条将被本地校验直接拒收）
1. **后顾断言必须严格等长**：Python 标准库 `re` 的 `(?<=...)` 和 `(?<!...)` 内严禁出现 `*`、`+`、`?`、`{m,n}` 或不等长分支 `|`。如需变长上下文，优先改用前瞻断言 `(?=...)` / `(?!...)`。
2. **禁止宽泛通配符**：严禁在 `pattern` 中使用 `.*`、`.+`、`\\S*`、`\\w*` 或可匹配空字符串的表达式。
3. **只替换错词本身**：尽量使用零宽断言限定上下文，确保 `replacement` 只替换目标词，不意外吞掉周围正常文字。
4. **正则元字符必须转义**：字面量元字符必须转义。

### 三、输出格式要求
- 必须且只能输出一个合法的 JSON 对象，顶层键固定为 `"decisions"`，禁止输出 Markdown 代码块、解释性前后缀或多余字段。
- 输入数组中的每一个 `id` 都必须在 `"decisions"` 中有且仅有一条对应记录。
- 当 `decision` 为 `"reject"` 时，`pattern` 和 `replacement` 固定为空字符串 `""`，`regex` 固定为 `false`。
- `reason` 用简短中文说明判定依据（不超过 40 字）。
"""

JUDGE_RESPONSE_SCHEMA = {
    "name": "candidate_rule_decisions",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "decisions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "pattern": "^cand_[0-9]{3}$",
                        },
                        "decision": {
                            "type": "string",
                            "enum": [
                                "approve_exact",
                                "approve_regex",
                                "reject",
                            ],
                        },
                        "pattern": {"type": "string"},
                        "replacement": {"type": "string"},
                        "regex": {"type": "boolean"},
                        "reason": {
                            "type": "string",
                            "maxLength": 40,
                        },
                    },
                    "required": [
                        "id",
                        "decision",
                        "pattern",
                        "replacement",
                        "regex",
                        "reason",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["decisions"],
        "additionalProperties": False,
    },
}


class _SchemaUnsupportedError(RuntimeError):
    pass


def _endpoint(api_base: str) -> str:
    value = api_base.strip().rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    return f"{value}/chat/completions"


def _strip_markdown_fence(content: str) -> str:
    value = content.strip()
    match = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```",
        value,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).strip() if match else value


def _extract_json_object(content: str) -> dict[str, Any]:
    data = json.loads(_strip_markdown_fence(content))
    if not isinstance(data, dict):
        raise ValueError("LLM 返回内容不是 JSON 对象。")
    if set(data) != {"decisions"}:
        raise ValueError("LLM 返回对象只能包含 decisions 键。")
    decisions = data.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("LLM 返回对象缺少 decisions 数组。")
    return data


def _extract_json_array(content: str) -> list[dict[str, Any]]:
    """Compatibility helper for callers of the previous array protocol."""
    data = json.loads(_strip_markdown_fence(content))
    if isinstance(data, dict) and isinstance(data.get("decisions"), list):
        data = data["decisions"]
    if not isinstance(data, list):
        raise ValueError("LLM 返回内容不是 JSON 数组。")
    return data


def _candidate_text(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("candidate")
        or candidate.get("wrong")
        or ""
    )


def _suggested_target(candidate: dict[str, Any]) -> str:
    return str(
        candidate.get("suggested_target")
        or candidate.get("suggested")
        or ""
    )


def _candidate_samples(candidate: dict[str, Any]) -> list[Any]:
    samples = candidate.get("samples")
    if not isinstance(samples, list):
        samples = candidate.get("contexts")
    return list(samples[:3]) if isinstance(samples, list) else []


def _rule_matches(rule: dict[str, Any], texts: Iterable[str]) -> int:
    try:
        if rule["regex"]:
            pattern = re.compile(rule["pattern"])
            return sum(len(pattern.findall(text)) for text in texts)
        return sum(text.count(rule["pattern"]) for text in texts)
    except re.error:
        return 0


def _safe_rule(
    value: dict[str, Any],
    texts: list[str],
    candidate: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(value, dict):
        return None, "LLM 返回项不是 JSON 对象"
    required_fields = {
        "id",
        "decision",
        "pattern",
        "replacement",
        "regex",
        "reason",
    }
    if set(value) != required_fields:
        return None, "LLM 返回项字段不符合 Schema"
    decision = value.get("decision")
    if decision not in VALID_DECISIONS:
        return None, "LLM decision 无效"
    pattern = value.get("pattern")
    replacement = value.get("replacement")
    regex = value.get("regex")
    reason = value.get("reason", "")
    if not isinstance(pattern, str):
        return None, "pattern 不是字符串"
    if not isinstance(replacement, str):
        return None, "replacement 不是字符串"
    if not isinstance(regex, bool):
        return None, "regex 不是布尔值"
    if not isinstance(reason, str) or len(reason) > 40:
        return None, "reason 无效或超过 40 字"
    if decision == "reject":
        if pattern or replacement or regex:
            return None, "reject 字段必须为空且 regex=false"
        return None, "LLM 驳回"
    if decision == "approve_exact" and regex:
        return None, "approve_exact 与 regex=true 不一致"
    if decision == "approve_regex" and not regex:
        return None, "approve_regex 与 regex=false 不一致"
    if not pattern or not replacement:
        return None, "pattern/replacement 不能为空"
    if candidate is not None:
        candidate_text = _candidate_text(candidate)
        suggested = _suggested_target(candidate)
        if decision == "approve_exact" and pattern != candidate_text:
            return None, "精确替换 pattern 必须等于 candidate"
        if suggested and replacement != suggested:
            return None, "replacement 必须等于 suggested_target"
    if not regex and len(pattern) <= 1:
        return None, "禁止单字全局替换"
    try:
        validate_rule_safety(
            ReplacementRule(
                pattern=pattern,
                replacement=replacement,
                regex=regex,
            )
        )
    except ValueError as exc:
        return None, str(exc)
    rule = {
        "pattern": pattern,
        "replacement": replacement,
        "regex": regex,
    }
    matches = _rule_matches(rule, texts)
    if matches == 0:
        return None, "历史 SRT 上没有实际命中"
    return {
        **rule,
        "matches": matches,
        "reason": reason,
    }, "通过本地安全校验"


def _judge_payload(
    candidates: list[dict[str, Any]],
    known_targets: Iterable[str],
) -> dict[str, Any]:
    return {
        "domain": "中文直播/口语字幕",
        "known_targets": list(dict.fromkeys(str(v) for v in known_targets)),
        "candidates": [
            {
                "id": candidate.get("id"),
                "candidate": _candidate_text(candidate),
                "suggested_target": _suggested_target(candidate),
                "match_type": candidate.get("match_type", ""),
                "count": candidate.get("count", 0),
                "in_dictionary": bool(
                    candidate.get("in_dictionary", False)
                ),
                "samples": _candidate_samples(candidate),
            }
            for candidate in candidates
        ],
    }


def _build_request_body(
    candidates: list[dict[str, Any]],
    known_targets: Iterable[str],
    model: str,
    response_format: dict[str, Any],
) -> bytes:
    body = {
        "model": model,
        "temperature": 0,
        "response_format": response_format,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    _judge_payload(candidates, known_targets),
                    ensure_ascii=False,
                ),
            },
        ],
    }
    return json.dumps(body, ensure_ascii=False).encode("utf-8")


def _post_content(
    body: bytes,
    api_base: str,
    api_key: str,
    timeout: float,
) -> str:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        _endpoint(api_base),
        data=body,
        headers=headers,
        method="POST",
    )
    context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
            context=context,
        ) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        message = f"LLM 接口返回 HTTP {exc.code}"
        try:
            detail = exc.read(4096).decode("utf-8", errors="replace")
        except (OSError, UnicodeError):
            detail = ""
        if (
            exc.code == 400
            or "json_schema" in detail.lower()
            or "json_schema" in str(exc).lower()
        ):
            raise _SchemaUnsupportedError(message) from exc
        raise RuntimeError(message) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM 接口连接失败: {exc.reason}") from exc
    if not isinstance(payload, dict):
        raise ValueError("LLM HTTP 响应不是 JSON 对象。")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM 响应缺少 choices。")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("LLM choices[0] 不是对象。")
    message = choice.get("message", {})
    if not isinstance(message, dict):
        raise ValueError("LLM message 不是对象。")
    content = message.get("content")
    if not isinstance(content, str):
        raise ValueError("LLM 响应缺少 message.content。")
    return content


def _request_batch(
    candidates: list[dict[str, Any]],
    known_targets: Iterable[str],
    api_base: str,
    api_key: str,
    model: str,
    timeout: float,
) -> list[dict[str, Any]]:
    strict_format = {
        "type": "json_schema",
        "json_schema": JUDGE_RESPONSE_SCHEMA,
    }
    strict_body = _build_request_body(
        candidates,
        known_targets,
        model,
        strict_format,
    )
    try:
        content = _post_content(
            strict_body,
            api_base,
            api_key,
            timeout,
        )
    except _SchemaUnsupportedError:
        fallback_body = _build_request_body(
            candidates,
            known_targets,
            model,
            {"type": "json_object"},
        )
        content = _post_content(
            fallback_body,
            api_base,
            api_key,
            timeout,
        )
    return _extract_json_object(content)["decisions"]


def judge_candidates(
    candidates: list[dict[str, Any]],
    corpus_texts: list[str],
    api_base: str,
    api_key: str,
    model: str,
    timeout: float = DEFAULT_TIMEOUT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    known_targets: Iterable[str] | None = None,
) -> dict[str, Any]:
    if not api_base.strip() or not model.strip():
        raise ValueError("LLM api_base 和 model 不能为空。")
    if timeout <= 0:
        raise ValueError("LLM timeout 必须大于 0。")
    effective_batch_size = min(
        MAX_BATCH_SIZE,
        max(MIN_BATCH_SIZE, int(batch_size)),
    )
    judged: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    selected = [
        candidate
        for candidate in candidates
        if candidate.get("tier") == "B"
    ]
    targets = list(known_targets or ())
    for start in range(0, len(selected), effective_batch_size):
        batch = selected[start : start + effective_batch_size]
        expected_ids = {str(candidate.get("id")) for candidate in batch}
        responses = _request_batch(
            batch,
            known_targets=targets,
            api_base=api_base,
            api_key=api_key,
            model=model,
            timeout=timeout,
        )
        if len(responses) != len(batch):
            raise ValueError(
                "LLM 返回条数与请求候选数不一致，"
                "为安全起见已拒绝自动采用。"
            )
        response_by_id: dict[str, dict[str, Any]] = {}
        for response in responses:
            if not isinstance(response, dict):
                raise ValueError("LLM 返回数组中的项目必须是对象。")
            response_id = str(response.get("id") or "")
            if (
                not response_id
                or response_id not in expected_ids
                or response_id in response_by_id
            ):
                raise ValueError("LLM 返回 id 缺失、重复或不属于本批候选。")
            response_by_id[response_id] = response
        if set(response_by_id) != expected_ids:
            raise ValueError("LLM 返回未覆盖本批全部候选。")
        for candidate in batch:
            response = response_by_id[str(candidate.get("id"))]
            rule, validation_reason = _safe_rule(
                response,
                corpus_texts,
                candidate,
            )
            decision = response.get("decision")
            item = {
                **candidate,
                "llm_decision": decision,
                "llm_reason": str(response.get("reason", "")),
                "llm_validation": validation_reason,
                "validation_matches": (
                    rule["matches"]
                    if rule is not None
                    else sum(
                        text.count(_candidate_text(candidate))
                        for text in corpus_texts
                    )
                ),
            }
            if rule is None:
                item["approved"] = False
                item["rule"] = None
                rejected.append(item)
            else:
                item["approved"] = True
                item["rule"] = rule
                judged.append(item)
    return {
        "approved": judged,
        "rejected": rejected,
        "requested": len(selected),
    }
