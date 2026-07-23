"""Conversation self-assessment — evaluate quality, detect blockers, inject guidance.

Port of the nanobot-mg ``assess_me`` pattern for Hermes Agent. Two triggers:

1. **Finish-Stop Assess**: before the agent finalizes a turn (no tool_calls,
   ``finish_reason="stop"``), run an LLM-as-judge evaluation. If the output
   has quality issues, inject a follow-up message and ``continue`` the loop.

2. **Periodic Assess**: every N LLM responses (configurable via
   ``assess_interval``), run an evaluation to check if the agent has gone
   off-track or encountered difficulties, and inject analysis to enable
   self-correction.

Prompt format (single user message with embedded JSON):
  ``{instruction}\n\n以下是对话 messages，请你按要求检查：\n\n```json\n{messages_json}\n```\n\n只输出 JSON，不要输出其他任何内容。``
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from agent.auxiliary_client import call_llm, extract_content_or_reasoning

logger = logging.getLogger(__name__)

# The ``name`` field value that identifies assess-related messages.
_ASSESS_MARKER = "assess_prompt"

# Finish-stop assessment prompt — checks the latest assistant response.
_FINISH_STOP_PROMPT = """\
评估以上对话中最新一条 assistant 回复的质量。

检查项：
1. 结果正确性与真实性：答案中引用的数据/事实是否与对话中工具返回的结果一致？有无编造数据？
2. 用户需求与约束完备性：是否正面回答了用户的问题？有没有遗漏核心提问点？
3. 结论完备性与鲁棒性：结论内部各部分是否自洽？证据是否支撑每个论点？
4. 交互与交付质量：结论表述是否清晰？语言是否流畅？
5. 任务完成度：用户的请求 assistant 是否实际完成了？（只分析没产出 → 未完成；说"现在补做"但没调工具 → 未完成）

输出格式（只输出 JSON（格式见下方示例），不要输出其他任何内容）：
```json
{"status": "on_track"|"needs_correction"|"off_track", "issues": [], "suggestions": [], "blocker": null, "next_action": null}
```"""

# Periodic mid-loop assessment prompt — checks trajectory and direction.
_PERIODIC_PROMPT = """\
检查当前 agent 的推理轨迹，判断是否需要介入引导。

检查项：
1. 目标一致性：当前步骤的推理是否始终指向最终任务的核心目标？是否在跑题？
2. 逻辑连贯性：当前步骤的结论是否能由前一步骤合乎逻辑地推导出来？
3. 数据与事实准确性：推理中引用的数据/事实是否真实？
4. 约束条件满足度：推理的每一步是否都在系统给定的参数、范围或格式限制内？
5. 重复与阻塞：是否在同一问题上反复循环？同一工具是否反复失败？

需要注入引导的情况：
- 当前方向偏离用户任务核心目标
- 推理存在逻辑跳跃或凭空推断
- 同一类工具反复失败超过 2 轮
- 说"我现在..."但没有实际调用工具
- 推理在某个分支上反复循环没有推进

输出格式（只输出 JSON（格式见下方示例），不要输出其他任何内容）：
```json
{"status": "on_track"|"needs_correction"|"off_track", "issues": [], "suggestions": [], "blocker": null, "next_action": null}
```"""

# Prefix for the assessment injection back into the conversation.
_INJECT_PREFIX = "上下文评估发现以下问题，请修正："
_INJECT_SUGGESTION_PREFIX = "建议："


def _build_assess_messages(messages: list[dict], scenario: str = "finish_stop") -> list[dict]:
    """Build a single user message with assessment instructions + embedded JSON.

    This avoids system-role shenanigans and eliminates tool-call contamination
    because the conversation is presented as data (JSON in a code block), not
    as message objects the model might imitate.
    """
    prompt = _FINISH_STOP_PROMPT if scenario == "finish_stop" else _PERIODIC_PROMPT
    messages_json = json.dumps(messages, ensure_ascii=False, indent=2)

    content = (
        f"{prompt}\n\n"
        f"以下是对话 messages，请你按要求检查：\n\n"
        f"```json\n{messages_json}\n```\n\n"
        f"只输出 JSON（格式见上方示例），不要输出其他任何内容。"
    )

    return [{"role": "user", "content": content, "name": _ASSESS_MARKER}]


def assess_conversation(
    messages: list[dict],
    *,
    task: str = "assess_me",
    scenario: str = "finish_stop",
    max_tokens: int = 2048,
    temperature: float = 0.0,
) -> dict | None:
    """Assess current conversation state by calling an LLM judge.

    *scenario* selects which prompt set to use:
    - ``"finish_stop"``: final output quality check before responding to user
    - ``"periodic"``: mid-loop state check for direction/blockers

    Returns a parsed dict with ``status``, ``issues``, ``suggestions``,
    ``blocker``, and ``next_action`` keys, or ``None`` on failure.
    """
    logger.info("assess_me: starting assessment scenario=%s (%d messages)", scenario, len(messages))
    assess_messages = _build_assess_messages(messages, scenario=scenario)

    _text: str | None = None
    for attempt in (1, 2):
        try:
            response = call_llm(
                task=task,
                messages=assess_messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            _text = (extract_content_or_reasoning(response) or "").strip()
        except Exception:
            logger.warning("assess_me LLM call failed on attempt %d", attempt)
            continue

        if not _text:
            logger.warning("assess_me LLM returned empty content on attempt %d", attempt)
            continue

        parsed = _extract_json(_text)
        if parsed is not None:
            logger.info(
                "assess_me: done — status=%s issues=%d",
                parsed.get("status", "?"),
                len(parsed.get("issues", [])),
            )
            return parsed

        # Retry with a stricter prompt
        logger.warning(
            "assess_me response not JSON (attempt %d, preview=%s), retrying",
            attempt,
            _text[:120],
        )
        assess_messages.append({
            "role": "user",
            "content": "只输出 JSON（格式见上方示例），不要输出任何其他内容。示例：\n```json\n{\"status\":\"on_track\",\"issues\":[],\"suggestions\":[],\"blocker\":null,\"next_action\":null}\n```",
        })

    logger.warning("assess_me non-JSON after retry: %s…", (_text or "")[:120])
    return None


def _extract_json(text: str) -> dict | None:
    """Extract a JSON object from *text*, stripping markdown fences if present."""
    s = text.strip()
    # Strip leading and trailing markdown code fences.
    # Handles: ```json ... ```, ``` ... ```, or bare JSON.
    s = re.sub(r"^```\w*\n?", "", s)
    s = re.sub(r"\n?```\s*$", "", s)
    s = s.strip()

    decoder = json.JSONDecoder()

    def _try_decode(string: str) -> dict | None:
        """Decode *string* as JSON; handle escaped-JSON string case."""
        try:
            obj, _ = decoder.raw_decode(string)
        except json.JSONDecodeError:
            return None
        if isinstance(obj, dict):
            return obj
        # Model sometimes outputs JSON as a string literal,
        # e.g. "{\"status\": \"on_track\"}". Try one more pass.
        if isinstance(obj, str) and obj.startswith(("{", "[")):
            try:
                inner, _ = decoder.raw_decode(obj)
                if isinstance(inner, dict):
                    return inner
            except json.JSONDecodeError:
                pass
        return None

    # Fast path: fence-stripped text starts with {.
    result = _try_decode(s)
    if result is not None:
        return result

    # Slow path: find first { (handles text before JSON).
    idx = 0
    while True:
        idx = s.find("{", idx)
        if idx < 0:
            return None
        result = _try_decode(s[idx:])
        if result is not None:
            return result
        idx += 1
def build_assessment_message(
    text: str,
    *,
    issues: list[str] | None = None,
    suggestions: list[str] | None = None,
) -> dict[str, Any]:
    """Build a user-role assessment-injection message for the conversation.

    Returns a dict with ``role=user`` and ``name=assess_prompt`` so the
    injection can be stripped later by :func:`strip_assess_scaffolding`.
    """
    parts: list[str] = []
    if issues:
        parts.append(_INJECT_PREFIX)
        parts.extend(f"- {i}" for i in issues)
        parts.append("")
    if suggestions:
        parts.append(_INJECT_SUGGESTION_PREFIX)
        parts.extend(f"- {s}" for s in suggestions)
        parts.append("")
    if text:
        parts.append(text)

    content = "\n".join(parts).strip()
    if not content:
        content = "请检查上一步的输出是否有问题。"

    return {"role": "user", "content": content, "name": _ASSESS_MARKER}


def is_assessment_message(msg: dict) -> bool:
    """True if *msg* is an assess injection (user-role with ``name=assess_prompt``)."""
    return (
        msg.get("role") == "user"
        and msg.get("name") == _ASSESS_MARKER
        and isinstance(msg.get("content"), str)
        and msg["content"] != ""
    )


def is_assess_synthetic(msg: dict) -> bool:
    """True if *msg* is a synthetic assistant message from assess injection."""
    return bool(msg.get("_assess_synthetic"))


def strip_assess_scaffolding(messages: list[dict]) -> None:
    """Remove all assess-related messages in-place."""
    messages[:] = [
        m for m in messages
        if not is_assessment_message(m) and not is_assess_synthetic(m)
    ]


__all__ = [
    "assess_conversation",
    "build_assessment_message",
    "is_assessment_message",
    "is_assess_synthetic",
    "strip_assess_scaffolding",
]
