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
2. 幻觉检测：结论中是否包含未经工具验证的数据/事实/数字/引用？
   - LLM 编造的工具返回数据
   - LLM 自行补充的上下文信息（如文件名、代码行号、错误信息等未在对话中出现的内容）
   - 未经验证的引用、链接、数据点
   - 假设用户环境/配置但未确认的信息
3. 假设验证：推理过程中做出的所有假设是否都有工具返回的事实依据？
   - 假设某个文件存在/不存在 → 必须有 read_file/search_files 工具验证
   - 假设某个操作会产生特定结果 → 必须有对应的工具调用记录
   - 假设用户意图/偏好/环境 → 必须通过工具或用户确认
4. 用户需求与约束完备性：是否正面回答了用户的问题？有没有遗漏核心提问点？
5. 结论完备性与鲁棒性：结论内部各部分是否自洽？证据是否支撑每个论点？
6. 交互与交付质量：结论表述是否清晰？语言是否流畅？
7. 任务完成度：用户的请求 assistant 是否实际完成了？（只分析没产出 → 未完成；说"现在补做"但没调工具 → 未完成）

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
3. 幻觉检测：推理中是否包含未经工具验证的数据/事实/数字/引用？
   - LLM 编造的工具返回数据
   - LLM 自行补充的上下文信息（如文件名、代码行号、错误信息等未在对话中出现的内容）
   - 未经验证的引用、链接、数据点
4. 假设验证：推理过程中的所有假设是否都有工具返回的事实依据？
   - 假设某个文件存在 → 必须有 read_file/search_files 工具验证
   - 假设某个 API 返回特定值 → 必须有对应工具调用记录
   - 假设某个代码逻辑正确 → 必须有验证步骤
   - 假设用户意图/偏好 → 必须通过工具或用户确认
5. 约束条件满足度：推理的每一步是否都在系统给定的参数、范围或格式限制内？
6. 重复与阻塞：是否在同一问题上反复循环？同一工具是否反复失败？

需要注入引导的情况：
- 当前方向偏离用户任务核心目标
- 推理存在逻辑跳跃或凭空推断
- 同一类工具反复失败超过 2 轮
- 说"我现在..."但没有实际调用工具
- 推理在某个分支上反复循环没有推进
- 推理中存在幻觉（编造的数据/事实/假设未验证）
- LLM 在推理中做出了假设但没有工具调用来验证这些假设

输出格式（只输出 JSON（格式见下方示例），不要输出其他任何内容）：
```json
{"status": "on_track"|"needs_correction"|"off_track", "issues": [], "suggestions": [], "blocker": null, "next_action": null}
```"""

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


# Maximum messages to send to the assess LLM (≈ 20 iterations of
# assistant+tool messages, enough to capture a full reasoning trajectory).
_MAX_ASSESS_TURNS = 60


def assess_conversation(
    messages: list[dict],
    *,
    task: str = "assess_me",
    scenario: str = "finish_stop",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    max_messages: int = _MAX_ASSESS_TURNS,
) -> dict | None:
    """Assess current conversation state by calling an LLM judge.

    *scenario* selects which prompt set to use:
    - ``"finish_stop"``: final output quality check before responding to user
    - ``"periodic"``: mid-loop state check for direction/blockers

    Only the last *max_messages* turns are sent to the judge to avoid
    token limits — assessment only needs the recent trajectory + final output.

    Returns a parsed dict with ``status``, ``issues``, ``suggestions``,
    ``blocker``, and ``next_action`` keys, or ``None`` on failure.
    """
    # Truncate to last N turns: assessment only needs recent context.
    # Keep system message if present (it's always first).
    if len(messages) > max_messages:
        system_msgs = [m for m in messages if m.get("role") == "system"]
        recent = messages[-max_messages:]
        # Avoid duplicating a system message if it's already in recent.
        if system_msgs and (
            not recent or recent[0].get("role") != "system"
        ):
            messages_to_assess = system_msgs + recent
        else:
            messages_to_assess = recent
    else:
        messages_to_assess = messages

    logger.info(
        "assess_me: starting assessment scenario=%s (%d/%d messages)",
        scenario, len(messages_to_assess), len(messages),
    )
    assess_messages = _build_assess_messages(messages_to_assess, scenario=scenario)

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

        # Retry with a stricter prompt — replace the last message (don't append)
        # so the retry sends a clean, minimal instruction without accumulated context.
        logger.warning(
            "assess_me response not JSON (attempt %d, preview=%s), retrying",
            attempt,
            _text[:120],
        )
        assess_messages[-1] = {
            "role": "user",
            "content": "只输出 JSON（格式见上方示例），不要输出任何其他内容。示例：\n```json\n{\"status\":\"on_track\",\"issues\":[],\"suggestions\":[],\"blocker\":null,\"next_action\":null}\n```",
        }

    logger.warning("assess_me non-JSON after retry: %s…", (_text or "")[:120])
    return None


def _extract_json(text: str) -> dict | None:
    """Extract a JSON dict from *text*, which may have surrounding explanation text.

    Handles four cases:
    1. Bare JSON: text starts with '{'
    2. Markdown-fenced JSON: ```json ... ``` or just ``` ... ```
    3. JSON after explanation text: model writes "分析：" before the JSON
    4. Escaped JSON string literal: "{\"status\":\"...\"}"

    Uses json.JSONDecoder.raw_decode which stops at the first valid JSON
    object it encounters, correctly handling nested structures.
    """
    s = text.strip()

    # Strip leading markdown fences (```json ... or ``` ...).
    fence_stripped = 0
    if s.startswith("```"):
        fl_idx = s.find("\n")
        if fl_idx >= 0:
            s = s[fl_idx + 1:]
            fence_stripped = 1

    # Strip trailing markdown fences.
    if s.rstrip().endswith("```"):
        s = s[: s.rstrip().rfind("```")]

    # Try the whole stripped string first.
    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(s)
        if isinstance(obj, dict):
            return obj
        # Got a non-dict at position 0 — skip ahead and keep trying.
    except json.JSONDecodeError:
        end_idx = 0

    # Find the first '{' and use raw_decode's position tracking to determine
    # the exact JSON extent. Bound strictly by len(s) — never search past EOF.
    pos = s.find("{", end_idx)
    while pos >= 0 and pos < len(s):
        try:
            obj, consumed = decoder.raw_decode(s[pos:])
        except json.JSONDecodeError:
            pos = s.find("{", pos + 1)
            continue

        if isinstance(obj, dict):
            return obj
        # Consumed non-dict (e.g. a JSON string or array), move past it.
        pos += consumed
        pos = s.find("{", pos)

    # Fallback: handle escaped JSON string literal "{\"status\":\"on_track\"}".
    pos = s.find('"')
    while pos >= 0 and pos < len(s):
        try:
            obj, consumed = decoder.raw_decode(s[pos:])
        except json.JSONDecodeError:
            pos = s.find('"', pos + 1)
            continue
        if isinstance(obj, str) and obj.startswith("{"):
            try:
                inner, _ = decoder.raw_decode(obj)
                if isinstance(inner, dict):
                    return inner
            except json.JSONDecodeError:
                pass
        pos += consumed
        pos = s.find('"', pos)

    return None


def build_finish_stop_assessment_message(
    status: str,
    *,
    issues: list[str] | None = None,
    suggestions: list[str] | None = None,
    blocker: str | None = None,
    next_action: str | None = None,
    scenario: str = "finish_stop",
) -> dict[str, Any]:
    """Build an assessment message for inject into the agent conversation.

    This message is injected when the agent tries to stop (finish_stop scenario)
    or on periodic trajectory checks (periodic scenario). The message explicitly
    tells the LLM that this is not user input and does not require a response -
    it is auxiliary information for self-correction.

    Args:
        status: The assessment status ('on_track', 'needs_correction', 'off_track')
        issues: List of identified quality issues
        suggestions: List of suggested corrections
        blocker: Any blocking issues that prevent task completion
        next_action: Recommended next action to take
        scenario: Which assessment triggered this ('finish_stop' or 'periodic')

    Returns:
        A dict with ``role=user`` and ``name=assess_prompt`` for injection.
    """
    parts: list[str] = []

    # Explicitly state this is auxiliary information, not user input.
    # This must be the first thing the LLM sees so it knows NOT to respond.
    if scenario == "periodic":
        parts.append(
            "[System Note: This is internal periodic assessment feedback. "
            "This is NOT user input — do not respond to this message directly. "
            "Use it to self-correct your trajectory and continue executing the task.]"
        )
    else:
        parts.append(
            "[System Note: This is internal assessment feedback. "
            "This is NOT user input — do not respond to this message directly. "
            "Use it to self-correct and continue the task.]"
        )
    parts.append("")

    # Customize wording based on scenario
    if scenario == "periodic":
        response_label = "trajectory"
    else:
        response_label = "response"

    if status == "on_track":
        # Should not happen in this flow, but handle it
        parts.append(f"Assessment: The {response_label} is on track.")
    elif status == "needs_correction":
        parts.append(f"Assessment: The {response_label} needs correction.")
        if issues:
            parts.append("")
            parts.append("Issues found:")
            for issue in issues:
                parts.append(f"- {issue}")
        if suggestions:
            parts.append("")
            parts.append("Suggestions for correction:")
            for suggestion in suggestions:
                parts.append(f"- {suggestion}")
    elif status == "off_track":
        parts.append(f"Assessment: The {response_label} is off track.")
        if blocker:
            parts.append("")
            parts.append(f"Blocker: {blocker}")
        if issues:
            parts.append("")
            parts.append("Issues:")
            for issue in issues:
                parts.append(f"- {issue}")
        if next_action:
            parts.append("")
            parts.append(f"Recommended next action: {next_action}")
        elif suggestions:
            parts.append("")
            parts.append("Suggestions:")
            for suggestion in suggestions:
                parts.append(f"- {suggestion}")

    content = "\n".join(parts).strip()
    return {"role": "user", "content": content, "name": _ASSESS_MARKER, "_assess_feedback": True}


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
    "build_finish_stop_assessment_message",
    "is_assessment_message",
    "is_assess_synthetic",
    "strip_assess_scaffolding",
]
