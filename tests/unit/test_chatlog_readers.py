"""Unit tests for chat-export parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nexus.chatlog.readers import Conversation, read_conversations


class TestClaudeFormat:
    def test_single_conversation(self, tmp_path: Path) -> None:
        payload = {
            "uuid": "claude-abc",
            "name": "Migration planning",
            "created_at": "2026-07-01T10:00:00Z",
            "chat_messages": [
                {"sender": "human", "text": "Should we run zero-downtime?"},
                {"sender": "assistant", "text": "Yes — use dual writes for a week."},
            ],
        }
        p = tmp_path / "chat.json"
        p.write_text(json.dumps(payload))
        convs = list(read_conversations(p))
        assert len(convs) == 1
        conv = convs[0]
        assert conv.source == "claude"
        assert conv.external_id == "claude-abc"
        assert conv.title == "Migration planning"
        assert conv.created_at is not None
        assert len(conv.messages) == 2
        assert conv.messages[0].role == "user"
        assert "dual writes" in conv.joined_text

    def test_content_list_of_parts(self, tmp_path: Path) -> None:
        payload = {
            "uuid": "claude-def",
            "name": "Multi-part",
            "chat_messages": [
                {
                    "sender": "assistant",
                    "content": [
                        {"text": "First paragraph."},
                        {"text": "Second paragraph."},
                    ],
                }
            ],
        }
        p = tmp_path / "multi.json"
        p.write_text(json.dumps(payload))
        conv = list(read_conversations(p))[0]
        assert "First paragraph" in conv.joined_text
        assert "Second paragraph" in conv.joined_text

    def test_bulk_array_export(self, tmp_path: Path) -> None:
        payload = [
            {
                "uuid": f"c-{i}",
                "name": f"Chat {i}",
                "chat_messages": [{"sender": "human", "text": f"hello {i}"}],
            }
            for i in range(3)
        ]
        p = tmp_path / "bulk.json"
        p.write_text(json.dumps(payload))
        convs = list(read_conversations(p))
        assert len(convs) == 3
        assert {c.external_id for c in convs} == {"c-0", "c-1", "c-2"}


class TestChatGPTFormat:
    def test_mapping_traversal(self, tmp_path: Path) -> None:
        payload = {
            "id": "chatgpt-1",
            "title": "Discussing hobbies",
            "create_time": 1751376000.0,
            "mapping": {
                "node-1": {
                    "message": {
                        "author": {"role": "user"},
                        "create_time": 1751376000.0,
                        "content": {"parts": ["Do you enjoy hiking?"]},
                    }
                },
                "node-2": {
                    "message": {
                        "author": {"role": "assistant"},
                        "create_time": 1751376060.0,
                        "content": {"parts": ["Absolutely — quiet trails, no crowds."]},
                    }
                },
                # A system message that should be filtered out.
                "node-sys": {
                    "message": {
                        "author": {"role": "system"},
                        "content": {"parts": ["You are a helpful assistant."]},
                    }
                },
            },
        }
        p = tmp_path / "chatgpt.json"
        p.write_text(json.dumps(payload))
        conv = list(read_conversations(p))[0]
        assert conv.source == "chatgpt"
        assert conv.title == "Discussing hobbies"
        roles = [m.role for m in conv.messages]
        assert roles == ["user", "assistant"]
        assert "quiet trails" in conv.joined_text


class TestNdjson:
    def test_one_conversation_per_line(self, tmp_path: Path) -> None:
        lines = [
            json.dumps({
                "uuid": f"line-{i}",
                "name": f"Line chat {i}",
                "chat_messages": [{"sender": "human", "text": f"body {i}"}],
            })
            for i in range(2)
        ]
        p = tmp_path / "stream.ndjson"
        p.write_text("\n".join(lines))
        convs = list(read_conversations(p))
        assert len(convs) == 2

    def test_bad_line_is_skipped(self, tmp_path: Path) -> None:
        lines = [
            json.dumps({
                "uuid": "ok",
                "name": "OK chat",
                "chat_messages": [{"sender": "human", "text": "hi"}],
            }),
            "not-json-at-all",
        ]
        p = tmp_path / "mixed.ndjson"
        p.write_text("\n".join(lines))
        convs = list(read_conversations(p))
        assert len(convs) == 1
        assert convs[0].external_id == "ok"


class TestRobustness:
    def test_empty_file_yields_nothing(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.json"
        p.write_text("")
        assert list(read_conversations(p)) == []

    def test_unknown_shape_skipped(self, tmp_path: Path) -> None:
        p = tmp_path / "weird.json"
        p.write_text(json.dumps({"totally": "unrelated"}))
        assert list(read_conversations(p)) == []

    def test_missing_messages_skipped(self, tmp_path: Path) -> None:
        p = tmp_path / "meta_only.json"
        p.write_text(json.dumps({"uuid": "x", "name": "no messages"}))
        assert list(read_conversations(p)) == []
