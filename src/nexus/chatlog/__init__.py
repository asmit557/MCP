"""Cross-conversation recall — index Claude/ChatGPT chat exports into RAG.

Public API::

    from nexus.chatlog import ChatLogService, ChatLogError, ImportReport

Users export their chats from the provider UI (Claude Desktop → three-dot
menu → Export; ChatGPT → Settings → Data controls → Export data) and
drop the JSONs into the import folder — Nexus indexes what's new on
demand or on a cron.
"""

from __future__ import annotations

from nexus.chatlog.service import (
    CHATLOG_COLLECTION,
    ChatLogError,
    ChatLogService,
    ImportReport,
)

__all__ = [
    "CHATLOG_COLLECTION",
    "ChatLogError",
    "ChatLogService",
    "ImportReport",
]
