"""Subsystems overview + per-subsystem detail pages (M6 dashboard v2).

Every M3-M5 subsystem gets a headline card on ``/subsystems`` with 2-3
key counters and a link to a per-subsystem read-only detail page.
Detail pages are just the most useful table for that subsystem — RAG
collections, firewall rules + recent events, personas, KG entities.

Design choices
--------------

* **Read-only.**  Nothing here mutates state.  Users who need to
  add/delete/apply run MCP tools (``persona_create``,
  ``firewall_add_rule``, etc.) or the CLI.
* **Cheap SQL only.**  Each route runs a bounded query set (typically
  1-3 aggregate + 1 list-limited).  No async fan-out, no LLM calls.
* **Gracefully disabled.**  If a subsystem attribute is ``None`` the
  card / page renders an explanatory note rather than 500-ing.
* **Wired incrementally.**  Adding a new subsystem = one row in
  ``_SUBSYSTEM_CARDS`` + a template.  See :func:`_collect_cards`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from nexus import __version__

if TYPE_CHECKING:
    from nexus.server import NexusApp


def register(app: FastAPI) -> None:
    """Attach ``/subsystems`` and the per-subsystem detail routes."""

    @app.get("/subsystems", response_class=HTMLResponse)
    async def subsystems_index(request: Request) -> HTMLResponse:
        nexus: NexusApp = request.app.state.nexus
        templates = request.app.state.templates
        cards = await _collect_cards(nexus)
        return templates.TemplateResponse(
            request=request,
            name="subsystems.html",
            context={
                "version": __version__,
                "cards": cards,
                "total": len(cards),
                "wired": sum(1 for c in cards if c["wired"]),
            },
        )

    @app.get("/subsystems/rag", response_class=HTMLResponse)
    async def rag_detail(request: Request) -> HTMLResponse:
        nexus: NexusApp = request.app.state.nexus
        templates = request.app.state.templates
        if nexus.rag is None:
            return _disabled_page(templates, request, "RAG", "rag")
        try:
            collections = await nexus.rag.list_collections()
        except Exception:  # noqa: BLE001
            collections = []
        return templates.TemplateResponse(
            request=request,
            name="subsystem_rag.html",
            context={
                "version": __version__,
                "collections": collections,
                "total_documents": sum(c.document_count for c in collections),
                "total_chunks": sum(c.chunk_count for c in collections),
            },
        )

    @app.get("/subsystems/firewall", response_class=HTMLResponse)
    async def firewall_detail(request: Request) -> HTMLResponse:
        nexus: NexusApp = request.app.state.nexus
        templates = request.app.state.templates
        if nexus.firewall is None:
            return _disabled_page(templates, request, "Firewall", "firewall")
        rules = await nexus.firewall.list_rules()
        events = await nexus.firewall.list_events(limit=25)
        stats = await nexus.firewall.stats()
        return templates.TemplateResponse(
            request=request,
            name="subsystem_firewall.html",
            context={
                "version": __version__,
                "rules": rules,
                "events": events,
                "stats": stats,
            },
        )

    @app.get("/subsystems/personas", response_class=HTMLResponse)
    async def personas_detail(request: Request) -> HTMLResponse:
        nexus: NexusApp = request.app.state.nexus
        templates = request.app.state.templates
        if nexus.personas is None:
            return _disabled_page(templates, request, "Personas", "personas")
        personas = await nexus.personas.list(limit=100)
        return templates.TemplateResponse(
            request=request,
            name="subsystem_personas.html",
            context={
                "version": __version__,
                "personas": personas,
            },
        )

    @app.get("/subsystems/kg", response_class=HTMLResponse)
    async def kg_detail(request: Request) -> HTMLResponse:
        nexus: NexusApp = request.app.state.nexus
        templates = request.app.state.templates
        if nexus.kg is None:
            return _disabled_page(templates, request, "Knowledge graph", "kg")
        stats = await nexus.kg.stats()
        entities = await nexus.kg.list_entities(limit=50)
        return templates.TemplateResponse(
            request=request,
            name="subsystem_kg.html",
            context={
                "version": __version__,
                "stats": stats,
                "entities": entities,
            },
        )


# ---------------------------------------------------------------------------
# Card collector
# ---------------------------------------------------------------------------


async def _collect_cards(nexus: "NexusApp") -> list[dict[str, Any]]:
    """One dict per subsystem, ordered by category then name.

    Each card carries: ``name`` (display), ``slug`` (URL fragment),
    ``category`` (M3/M4/M5), ``wired`` (bool), ``metrics`` (list of
    ``(label, value)`` tuples), and ``detail_href`` (link to the
    detail page, or ``None`` when no detail page exists yet).
    """
    conn = nexus.traces_db.conn if nexus.traces_db is not None else None
    cards: list[dict[str, Any]] = []

    async def _count(table: str, where: str = "") -> int:
        if conn is None:
            return 0
        try:
            async with conn.execute(
                f"SELECT COUNT(*) AS n FROM {table} {where}"
            ) as cur:
                row = await cur.fetchone()
            return int(row["n"] or 0) if row else 0
        except Exception:  # noqa: BLE001
            return 0

    # ---- M3 ----
    cards.append({
        "name": "Memory",
        "slug": "memory",
        "category": "M3",
        "wired": nexus.memory is not None,
        "detail_href": None,
        "metrics": [
            ("items", await _count("memory_items")),
        ],
    })
    cards.append({
        "name": "Sessions",
        "slug": "sessions",
        "category": "M3",
        "wired": nexus.sessions is not None,
        "detail_href": None,
        "metrics": [
            ("sessions", await _count("sessions")),
            ("messages", await _count("session_messages")),
        ],
    })
    cards.append({
        "name": "RAG",
        "slug": "rag",
        "category": "M3",
        "wired": nexus.rag is not None,
        "detail_href": "/subsystems/rag",
        "metrics": [
            ("collections", await _count("rag_collections")),
            ("chunks", await _count("rag_chunks")),
        ],
    })
    cards.append({
        "name": "SQL agent",
        "slug": "sql",
        "category": "M3",
        "wired": nexus.sql is not None,
        "detail_href": None,
        "metrics": [
            ("sources", len(nexus.sql.list_sources()) if nexus.sql else 0),
        ],
    })
    cards.append({
        "name": "Sandbox",
        "slug": "sandbox",
        "category": "M3",
        "wired": nexus.sandbox is not None,
        "detail_href": None,
        "metrics": [
            ("sessions", len(nexus.sandbox.list_sessions()) if nexus.sandbox else 0),
        ],
    })
    cards.append({
        "name": "Delegate",
        "slug": "delegate",
        "category": "M3",
        "wired": nexus.delegate is not None,
        "detail_href": None,
        "metrics": [
            ("workers", len(nexus.delegate.workers()) if nexus.delegate else 0),
        ],
    })
    cards.append({
        "name": "Scheduler",
        "slug": "scheduler",
        "category": "M3",
        "wired": nexus.scheduler is not None,
        "detail_href": None,
        "metrics": [
            ("scheduled", await _count("scheduled_jobs", "WHERE status='scheduled'")),
            ("total", await _count("scheduled_jobs")),
        ],
    })
    cards.append({
        "name": "Web research",
        "slug": "research",
        "category": "M3",
        "wired": nexus.research is not None,
        "detail_href": None,
        "metrics": [],
    })

    # ---- M4 ----
    cards.append({
        "name": "Vision",
        "slug": "vision",
        "category": "M4",
        "wired": nexus.vision is not None,
        "detail_href": None,
        "metrics": [],
    })
    cards.append({
        "name": "Transcription",
        "slug": "transcription",
        "category": "M4",
        "wired": nexus.transcription is not None,
        "detail_href": None,
        "metrics": [],
    })
    cards.append({
        "name": "OCR",
        "slug": "ocr",
        "category": "M4",
        "wired": nexus.ocr is not None,
        "detail_href": None,
        "metrics": [],
    })
    cards.append({
        "name": "Image gen",
        "slug": "imagegen",
        "category": "M4",
        "wired": nexus.imagegen is not None,
        "detail_href": None,
        "metrics": [],
    })
    cards.append({
        "name": "Knowledge graph",
        "slug": "kg",
        "category": "M4",
        "wired": nexus.kg is not None,
        "detail_href": "/subsystems/kg",
        "metrics": [
            ("entities", await _count("kg_entities")),
            ("relations", await _count("kg_relations")),
        ],
    })

    # ---- M5 ----
    cards.append({
        "name": "Personas",
        "slug": "personas",
        "category": "M5",
        "wired": nexus.personas is not None,
        "detail_href": "/subsystems/personas",
        "metrics": [
            ("personas", await _count("personas")),
            ("versions", await _count("persona_versions")),
        ],
    })
    cards.append({
        "name": "Firewall",
        "slug": "firewall",
        "category": "M5",
        "wired": nexus.firewall is not None,
        "detail_href": "/subsystems/firewall",
        "metrics": [
            ("rules", await _count("firewall_rules", "WHERE enabled=1")),
            ("events", await _count("firewall_events")),
        ],
    })

    # ---- Personal-productivity (Phase 1+) ----
    cards.append({
        "name": "Workspaces",
        "slug": "workspaces",
        "category": "Personal",
        "wired": nexus.workspaces is not None,
        "detail_href": None,
        "metrics": [
            ("registered", await _count("workspaces")),
            ("indexed_files",
             await _count("workspaces", "WHERE last_indexed_at IS NOT NULL")),
        ],
    })
    cards.append({
        "name": "Inbox",
        "slug": "inbox",
        "category": "Personal",
        "wired": nexus.inbox is not None,
        "detail_href": None,
        "metrics": [
            ("items", await _count("inbox_items")),
            ("urls", await _count("inbox_items", "WHERE kind='url'")),
            ("pdfs", await _count("inbox_items", "WHERE kind='pdf'")),
        ],
    })
    cards.append({
        "name": "Chat recall",
        "slug": "chatlog",
        "category": "Personal",
        "wired": nexus.chatlog is not None,
        "detail_href": None,
        "metrics": [
            ("conversations", await _count("chat_index_state")),
            ("from_claude",
             await _count("chat_index_state", "WHERE source='claude'")),
            ("from_chatgpt",
             await _count("chat_index_state", "WHERE source='chatgpt'")),
        ],
    })
    cards.append({
        "name": "Vault",
        "slug": "vault",
        "category": "Personal",
        "wired": nexus.vault is not None,
        "detail_href": None,
        "metrics": [
            ("secrets", await _count("secrets")),
            ("keyring", await _count("secrets", "WHERE backend='keyring'")),
            ("file", await _count("secrets", "WHERE backend='file'")),
        ],
    })
    cards.append({
        "name": "Reminders",
        "slug": "reminders",
        "category": "Personal",
        "wired": nexus.notifications is not None,
        "detail_href": None,
        "metrics": [
            ("scheduled",
             await _count("scheduled_jobs", "WHERE kind='notification'")),
            ("pending",
             await _count(
                 "scheduled_jobs",
                 "WHERE kind='notification' AND status='scheduled'",
             )),
        ],
    })
    cards.append({
        "name": "Cost ledger",
        "slug": "costs",
        "category": "Personal",
        "wired": nexus.costs is not None,
        "detail_href": None,
        "metrics": [
            ("imported_rows", await _count("external_usage")),
            ("sources",
             await _count(
                 "(SELECT DISTINCT source FROM external_usage)",
             )),
        ],
    })
    # Bridges metrics are runtime-only (no persistent table) — pull
    # counts straight from the manager when it's up.
    bridge_status = (
        nexus.bridges.list_status() if nexus.bridges is not None else []
    )
    cards.append({
        "name": "MCP bridges",
        "slug": "bridges",
        "category": "Personal",
        "wired": nexus.bridges is not None,
        "detail_href": None,
        "metrics": [
            ("upstreams", len(bridge_status)),
            ("connected", sum(1 for b in bridge_status if b.connected)),
            ("bridged_tools", sum(b.tool_count for b in bridge_status)),
        ],
    })

    return cards


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _disabled_page(
    templates: Any, request: Request, name: str, slug: str
) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="subsystem_disabled.html",
        context={
            "version": __version__,
            "subsystem_name": name,
            "subsystem_slug": slug,
        },
        status_code=404,
    )
