"""Tests for agent/assess_me.py — self-assessment module."""

from __future__ import annotations

import json
from unittest.mock import patch

from agent.assess_me import (
    _extract_json,
    assess_conversation,
    build_assessment_message,
    is_assessment_message,
    is_assess_synthetic,
    strip_assess_scaffolding,
)


class TestBuildAssessmentMessage:
    def test_creates_user_role_message(self):
        msg = build_assessment_message("The agent seems off-track.")
        assert msg["role"] == "user"
        assert isinstance(msg["content"], str)

    def test_includes_assess_marker(self):
        msg = build_assessment_message("Analysis content here")
        assert msg.get("name") == "assess_prompt"

    def test_includes_issues_when_provided(self):
        msg = build_assessment_message(
            "Fix needed.",
            issues=["Missing tool call", "Incomplete output"],
        )
        assert "Missing tool call" in msg["content"]
        assert "Incomplete output" in msg["content"]

    def test_includes_suggestions_when_provided(self):
        msg = build_assessment_message("", suggestions=["Retry with --verbose"])
        assert "Retry with --verbose" in msg["content"]

    def test_fallback_text_when_all_empty(self):
        msg = build_assessment_message("")
        assert msg["content"] == "请检查上一步的输出是否有问题。"


class TestIsAssessmentMessage:
    def test_detects_assessment_message(self):
        msg = build_assessment_message("test content")
        assert is_assessment_message(msg) is True

    def test_rejects_non_assessment_message(self):
        msg = {"role": "user", "content": "Hello"}
        assert is_assessment_message(msg) is False

    def test_rejects_wrong_name(self):
        msg = {"role": "user", "content": "[assess]", "name": "other"}
        assert is_assessment_message(msg) is False

    def test_rejects_non_string_content(self):
        msg = {"role": "user", "content": ["not a string"], "name": "assess_prompt"}
        assert is_assessment_message(msg) is False

    def test_rejects_empty_content(self):
        msg = {"role": "user", "content": "", "name": "assess_prompt"}
        assert is_assessment_message(msg) is False


class TestIsAssessSynthetic:
    def test_detects_synthetic_flag(self):
        msg = {"role": "assistant", "content": "", "_assess_synthetic": True}
        assert is_assess_synthetic(msg) is True

    def test_false_for_normal_message(self):
        msg = {"role": "assistant", "content": "Hello"}
        assert is_assess_synthetic(msg) is False


class TestStripAssessScaffolding:
    def test_removes_assessment_messages(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "user", "content": "assess feedback", "name": "assess_prompt"},
            {"role": "user", "content": "World"},
        ]
        strip_assess_scaffolding(msgs)
        assert len(msgs) == 2
        assert msgs[0]["content"] == "Hello"
        assert msgs[1]["content"] == "World"

    def test_removes_synthetic_assistant_messages(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "", "_assess_synthetic": True},
            {"role": "user", "content": "World"},
        ]
        strip_assess_scaffolding(msgs)
        assert len(msgs) == 2

    def test_removes_both_types(self):
        msgs = [
            {"role": "user", "content": "normal"},
            {"role": "user", "content": "assess", "name": "assess_prompt"},
            {"role": "assistant", "content": "", "_assess_synthetic": True},
            {"role": "user", "content": "keep me"},
        ]
        strip_assess_scaffolding(msgs)
        assert len(msgs) == 2
        assert msgs[0]["content"] == "normal"
        assert msgs[1]["content"] == "keep me"

    def test_no_change_when_nothing_to_strip(self):
        msgs = [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
        ]
        original = list(msgs)
        strip_assess_scaffolding(msgs)
        assert msgs == original


class TestExtractJson:
    def test_plain_json(self):
        result = _extract_json('{"status": "on_track", "issues": []}')
        assert result == {"status": "on_track", "issues": []}

    def test_json_with_think_tags(self):
        result = _extract_json('<think>Let me analyze...</think>{"status": "needs_correction"}')
        assert result == {"status": "needs_correction"}

    def test_json_with_code_fence(self):
        result = _extract_json('```json\n{"status": "off_track"}\n```')
        assert result == {"status": "off_track"}

    def test_json_with_trailing_text(self):
        result = _extract_json('{"status": "on_track"}\nSome trailing explanation.')
        assert result == {"status": "on_track"}

    def test_no_json_returns_none(self):
        result = _extract_json("Just plain text with no JSON.")
        assert result is None

    def test_nested_json(self):
        result = _extract_json(
            '{"status": "needs_correction", "issues": ["Missing data"], "suggestions": ["Check logs"]}'
        )
        assert result == {"status": "needs_correction", "issues": ["Missing data"], "suggestions": ["Check logs"]}

    def test_non_dict_json_returns_none(self):
        result = _extract_json('["not", "a", "dict"]')
        assert result is None


class TestAssessConversation:
    def test_returns_none_on_llm_failure(self):
        with patch("agent.assess_me.call_llm", side_effect=RuntimeError("API down")):
            result = assess_conversation([{"role": "user", "content": "Hello"}])
            assert result is None

    def test_returns_none_on_empty_response(self):
        with patch("agent.assess_me.call_llm") as mock_call:
            mock_call.return_value = _make_fake_response("")
            result = assess_conversation([{"role": "user", "content": "Hello"}])
            assert result is None

    def test_returns_parsed_json_on_valid_response(self):
        with patch("agent.assess_me.call_llm") as mock_call:
            valid_json = json.dumps({
                "status": "on_track",
                "issues": [],
                "suggestions": [],
                "blocker": None,
                "next_action": None,
            })
            mock_call.return_value = _make_fake_response(valid_json)
            result = assess_conversation([{"role": "user", "content": "Hello"}])
            assert result is not None
            assert result["status"] == "on_track"
            assert result["issues"] == []

    def test_returns_needs_correction(self):
        with patch("agent.assess_me.call_llm") as mock_call:
            valid_json = json.dumps({
                "status": "needs_correction",
                "issues": ["Agent stopped without completing the task"],
                "suggestions": ["Continue analysis"],
                "blocker": None,
                "next_action": "Run the remaining analysis steps",
            })
            mock_call.return_value = _make_fake_response(valid_json)
            result = assess_conversation([{"role": "user", "content": "Hello"}])
            assert result is not None
            assert result["status"] == "needs_correction"

    def test_retries_on_non_json(self):
        with patch("agent.assess_me.call_llm") as mock_call:
            non_json = "I think the agent is doing well."
            valid_json = json.dumps({
                "status": "on_track",
                "issues": [],
                "suggestions": [],
                "blocker": None,
                "next_action": None,
            })
            mock_call.side_effect = [
                _make_fake_response(non_json),
                _make_fake_response(valid_json),
            ]
            result = assess_conversation([{"role": "user", "content": "Hello"}])
            assert result is not None
            assert result["status"] == "on_track"
            assert mock_call.call_count == 2

    def test_single_user_message_with_json(self):
        """The assess call should send a single user message with embedded JSON."""
        with patch("agent.assess_me.call_llm") as mock_call:
            valid_json = json.dumps({
                "status": "on_track",
                "issues": [],
                "suggestions": [],
                "blocker": None,
                "next_action": None,
            })
            mock_call.return_value = _make_fake_response(valid_json)
            assess_conversation([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}])
            sent = mock_call.call_args[1]["messages"]
            # Should be exactly 1 message
            assert len(sent) == 1
            assert sent[0]["role"] == "user"
            assert sent[0]["name"] == "assess_prompt"
            # Content should contain embedded JSON
            assert "```json" in sent[0]["content"]
            assert '"Hi"' in sent[0]["content"]
            assert '"Hello"' in sent[0]["content"]

def _make_fake_response(text: str):
    from unittest.mock import MagicMock
    resp = MagicMock()
    choice = MagicMock()
    choice.message.content = text
    choice.message.reasoning = None
    choice.message.reasoning_content = None
    choice.message.reasoning_details = None
    resp.choices = [choice]
    return resp
