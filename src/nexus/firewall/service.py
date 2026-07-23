"""Firewall service — rules, evaluators, event log.

Rule model
----------

Every rule has ``kind`` + ``action`` + ``pattern`` (plus optional
``scope`` / ``window_s`` / ``max_count`` for rate limits):

* ``kind=domain`` — pattern is a hostname or ``*.example.com`` glob.
  Evaluated by :meth:`FirewallService.check_url`.
* ``kind=backend`` — pattern is a backend slug (``openai``,
  ``groq``…).  Evaluated by :meth:`check_backend`.
* ``kind=content`` — pattern is a Python regex applied to prompt
  content.  Evaluated by :meth:`check_content`.
* ``kind=rate_limit`` — pattern is the scope label (e.g.
  ``"openai"`` or ``"web-fetch"``); ``max_count`` events allowed per
  ``window_s`` seconds.  Evaluated by all three ``check_*`` methods
  when the scope matches.

``action`` is one of ``allow`` / ``deny`` / ``log`` — the last
records an event without changing the outcome (audit trail).

Evaluation order
----------------

Rules for the check's ``kind`` are pulled in ``priority ASC`` order
(low = first).  The first ``allow`` or ``deny`` match wins.  If no
rule matches, the default is **allow** — a firewall with no rules is
transparent, not a lockdown.

Every check (allowed or blocked) writes to ``firewall_events`` so
users get a full audit trail.  Rate-limit rules use that same table
as their sliding-window counter.
"""

from __future__ import annotations

import fnmatch
import json
import re
import urllib.parse
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any

import structlog

from nexus.observability.tracing import utcnow

if TYPE_CHECKING:
    from nexus.observability.traces_db import TracesDB

_log = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums + records
# ---------------------------------------------------------------------------


class RuleKind(str, Enum):
    DOMAIN = "domain"
    BACKEND = "backend"
    CONTENT = "content"
    RATE_LIMIT = "rate_limit"


class RuleAction(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    LOG = "log"


class CheckKind(str, Enum):
    URL = "url"
    BACKEND = "backend"
    CONTENT = "content"


class FirewallError(Exception):
    """Raised on validation / lookup / configuration failures."""


@dataclass(frozen=True, slots=True)
class FirewallRule:
    id: str
    name: str
    kind: RuleKind
    action: RuleAction
    pattern: str
    scope: str | None
    """Rate-limit rules use ``scope`` to bind the counter to a
    subject (e.g. ``"openai"``); other rules leave it ``None``."""
    window_s: int | None
    max_count: int | None
    priority: int
    enabled: bool
    description: str | None
    created_at: datetime
    updated_at: datetime
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FirewallDecision:
    """Result of one check.  ``allowed`` is the callable's answer."""

    allowed: bool
    check_kind: CheckKind
    subject: str
    """URL / backend name / prompt excerpt — whatever was evaluated."""
    matched_rule: str | None
    """The rule name that decided the outcome; ``None`` on default-allow."""
    reason: str


@dataclass(frozen=True, slots=True)
class FirewallEvent:
    id: str
    at: datetime
    check_kind: CheckKind
    subject: str
    action: str
    matched_rule: str | None
    reason: str | None


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class FirewallService:
    """Rule engine, evaluator, and audit log."""

    def __init__(self, db: "TracesDB") -> None:
        self._db = db

    # ==================================================================
    # Rules CRUD
    # ==================================================================

    async def add_rule(
        self,
        *,
        name: str,
        kind: str,
        action: str,
        pattern: str,
        scope: str | None = None,
        window_s: int | None = None,
        max_count: int | None = None,
        priority: int = 100,
        description: str | None = None,
        enabled: bool = True,
    ) -> FirewallRule:
        """Insert a new rule.  Raises on duplicate name / bad shape."""
        name = name.strip()
        if not name:
            raise FirewallError("rule name cannot be empty")
        try:
            rule_kind = RuleKind(kind)
        except ValueError as exc:
            raise FirewallError(
                f"unknown rule kind {kind!r}; choose from "
                f"{', '.join(k.value for k in RuleKind)}"
            ) from exc
        try:
            rule_action = RuleAction(action)
        except ValueError as exc:
            raise FirewallError(
                f"unknown action {action!r}; choose from "
                f"{', '.join(a.value for a in RuleAction)}"
            ) from exc
        pattern = pattern.strip()
        if not pattern:
            raise FirewallError("rule pattern cannot be empty")
        if rule_kind is RuleKind.CONTENT:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise FirewallError(
                    f"content pattern is not a valid regex: {exc}"
                ) from exc
        if rule_kind is RuleKind.RATE_LIMIT:
            if not window_s or window_s <= 0:
                raise FirewallError(
                    "rate_limit rules need window_s > 0"
                )
            if not max_count or max_count <= 0:
                raise FirewallError(
                    "rate_limit rules need max_count > 0"
                )

        rule_id = uuid.uuid4().hex[:16]
        now_iso = utcnow().isoformat()
        conn = self._db.conn
        async with self._db.write_lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO firewall_rules (
                        id, name, kind, action, pattern, scope,
                        window_s, max_count, priority, enabled,
                        description, created_at, updated_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rule_id,
                        name,
                        rule_kind.value,
                        rule_action.value,
                        pattern,
                        scope,
                        window_s,
                        max_count,
                        int(priority),
                        1 if enabled else 0,
                        description,
                        now_iso,
                        now_iso,
                        json.dumps({}),
                    ),
                )
                await conn.commit()
            except Exception as exc:  # noqa: BLE001
                await conn.rollback()
                if "UNIQUE" in str(exc):
                    raise FirewallError(
                        f"rule name {name!r} already exists"
                    ) from exc
                raise
        _log.info(
            "firewall.rule_added",
            id=rule_id,
            name=name,
            kind=rule_kind.value,
            action=rule_action.value,
        )
        return await self._fetch_rule_by_id(rule_id)

    async def list_rules(
        self, *, kind: str | None = None, enabled_only: bool = False
    ) -> list[FirewallRule]:
        conn = self._db.conn
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if enabled_only:
            clauses.append("enabled = 1")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT * FROM firewall_rules" + where
            + " ORDER BY priority ASC, created_at ASC"
        )
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [_row_to_rule(r) for r in rows]

    async def get_rule(self, name_or_id: str) -> FirewallRule:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM firewall_rules WHERE id = ? OR name = ?",
            (name_or_id, name_or_id),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise FirewallError(f"rule {name_or_id!r} not found")
        return _row_to_rule(row)

    async def delete_rule(self, name_or_id: str) -> bool:
        conn = self._db.conn
        rule = None
        try:
            rule = await self.get_rule(name_or_id)
        except FirewallError:
            return False
        async with self._db.write_lock:
            await conn.execute(
                "DELETE FROM firewall_rules WHERE id = ?", (rule.id,)
            )
            await conn.commit()
        _log.info("firewall.rule_deleted", id=rule.id, name=rule.name)
        return True

    async def set_enabled(self, name_or_id: str, enabled: bool) -> FirewallRule:
        rule = await self.get_rule(name_or_id)
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                "UPDATE firewall_rules SET enabled = ?, updated_at = ? WHERE id = ?",
                (1 if enabled else 0, utcnow().isoformat(), rule.id),
            )
            await conn.commit()
        _log.info(
            "firewall.rule_toggled",
            id=rule.id,
            name=rule.name,
            enabled=enabled,
        )
        return await self._fetch_rule_by_id(rule.id)

    # ==================================================================
    # Evaluators
    # ==================================================================

    async def check_url(self, url: str) -> FirewallDecision:
        """Decide whether an outbound fetch to ``url`` is allowed."""
        host = _hostname(url)
        subject = host or url[:200]
        rules = await self._active_rules_of_kind(RuleKind.DOMAIN)
        for rule in rules:
            if _domain_matches(host, rule.pattern):
                decision = await self._apply(
                    rule=rule,
                    check_kind=CheckKind.URL,
                    subject=subject,
                    scope_override=host,
                )
                if decision is not None:
                    return decision
        # Rate-limit rules with a scope matching this host.
        rate_decision = await self._check_rate_limits(
            check_kind=CheckKind.URL, subject=subject, scope=host or subject
        )
        if rate_decision is not None:
            return rate_decision
        return await self._default_allow(CheckKind.URL, subject)

    async def check_backend(
        self,
        backend: str,
        *,
        model: str | None = None,
    ) -> FirewallDecision:
        """Decide whether an outbound call to a backend is allowed."""
        subject = backend if model is None else f"{backend}/{model}"
        rules = await self._active_rules_of_kind(RuleKind.BACKEND)
        for rule in rules:
            if fnmatch.fnmatch(backend, rule.pattern):
                decision = await self._apply(
                    rule=rule,
                    check_kind=CheckKind.BACKEND,
                    subject=subject,
                    scope_override=backend,
                )
                if decision is not None:
                    return decision
        rate_decision = await self._check_rate_limits(
            check_kind=CheckKind.BACKEND, subject=subject, scope=backend
        )
        if rate_decision is not None:
            return rate_decision
        return await self._default_allow(CheckKind.BACKEND, subject)

    async def check_content(
        self,
        text: str,
        *,
        scope: str | None = None,
    ) -> FirewallDecision:
        """Decide whether prompt content may leave.

        ``scope`` binds any matching rate-limit rules to a subject
        (e.g. the destination backend name).
        """
        subject = text[:200] if len(text) > 200 else text
        rules = await self._active_rules_of_kind(RuleKind.CONTENT)
        for rule in rules:
            try:
                pattern = re.compile(rule.pattern)
            except re.error:
                continue
            if pattern.search(text or ""):
                decision = await self._apply(
                    rule=rule,
                    check_kind=CheckKind.CONTENT,
                    subject=subject,
                    scope_override=scope,
                )
                if decision is not None:
                    return decision
        rate_decision = await self._check_rate_limits(
            check_kind=CheckKind.CONTENT,
            subject=subject,
            scope=scope or "content",
        )
        if rate_decision is not None:
            return rate_decision
        return await self._default_allow(CheckKind.CONTENT, subject)

    # ==================================================================
    # Events
    # ==================================================================

    async def list_events(
        self,
        *,
        check_kind: str | None = None,
        action: str | None = None,
        limit: int = 100,
    ) -> list[FirewallEvent]:
        conn = self._db.conn
        clauses: list[str] = []
        params: list[Any] = []
        if check_kind is not None:
            clauses.append("check_kind = ?")
            params.append(check_kind)
        if action is not None:
            clauses.append("action = ?")
            params.append(action)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT * FROM firewall_events" + where
            + " ORDER BY at DESC LIMIT ?"
        )
        params.append(int(limit))
        async with conn.execute(sql, params) as cur:
            rows = await cur.fetchall()
        return [_row_to_event(r) for r in rows]

    async def stats(self) -> dict[str, Any]:
        conn = self._db.conn
        async with conn.execute(
            "SELECT COUNT(*) AS n FROM firewall_rules"
        ) as cur:
            rules_total = int((await cur.fetchone())["n"] or 0)
        async with conn.execute(
            "SELECT COUNT(*) AS n FROM firewall_rules WHERE enabled = 1"
        ) as cur:
            rules_enabled = int((await cur.fetchone())["n"] or 0)
        async with conn.execute(
            "SELECT action, COUNT(*) AS n FROM firewall_events "
            "GROUP BY action"
        ) as cur:
            action_rows = await cur.fetchall()
        return {
            "rules_total": rules_total,
            "rules_enabled": rules_enabled,
            "events_by_action": {r["action"]: int(r["n"] or 0) for r in action_rows},
        }

    # ==================================================================
    # Internals
    # ==================================================================

    async def _apply(
        self,
        *,
        rule: FirewallRule,
        check_kind: CheckKind,
        subject: str,
        scope_override: str | None,
    ) -> FirewallDecision | None:
        """Convert a matched rule into a decision + log the event.

        Returns ``None`` for ``action=log`` so the caller keeps
        evaluating later rules — ``log`` is pure audit.
        """
        reason = f"matched rule {rule.name!r} ({rule.kind.value}/{rule.action.value})"
        if rule.action is RuleAction.ALLOW:
            await self._record_event(
                check_kind=check_kind,
                subject=subject,
                action="allowed",
                matched_rule=rule.name,
                reason=reason,
            )
            return FirewallDecision(
                allowed=True,
                check_kind=check_kind,
                subject=subject,
                matched_rule=rule.name,
                reason=reason,
            )
        if rule.action is RuleAction.DENY:
            await self._record_event(
                check_kind=check_kind,
                subject=subject,
                action="blocked",
                matched_rule=rule.name,
                reason=reason,
            )
            return FirewallDecision(
                allowed=False,
                check_kind=check_kind,
                subject=subject,
                matched_rule=rule.name,
                reason=reason,
            )
        # ``log`` — audit-only, don't decide.
        await self._record_event(
            check_kind=check_kind,
            subject=subject,
            action="logged",
            matched_rule=rule.name,
            reason=reason,
        )
        return None

    async def _default_allow(
        self, check_kind: CheckKind, subject: str
    ) -> FirewallDecision:
        await self._record_event(
            check_kind=check_kind,
            subject=subject,
            action="allowed",
            matched_rule=None,
            reason="no matching rule",
        )
        return FirewallDecision(
            allowed=True,
            check_kind=check_kind,
            subject=subject,
            matched_rule=None,
            reason="no matching rule",
        )

    async def _check_rate_limits(
        self,
        *,
        check_kind: CheckKind,
        subject: str,
        scope: str,
    ) -> FirewallDecision | None:
        """Query recent ``allowed`` events for scope-matching rate rules."""
        rules = await self._active_rules_of_kind(RuleKind.RATE_LIMIT)
        for rule in rules:
            if not _scope_matches(rule.pattern, scope):
                continue
            since = utcnow() - timedelta(seconds=int(rule.window_s or 0))
            conn = self._db.conn
            async with conn.execute(
                "SELECT COUNT(*) AS n FROM firewall_events "
                "WHERE check_kind = ? AND subject = ? AND action = 'allowed' "
                "AND at >= ?",
                (check_kind.value, subject, since.isoformat()),
            ) as cur:
                row = await cur.fetchone()
            recent = int(row["n"] or 0)
            if recent >= (rule.max_count or 0):
                reason = (
                    f"rate limit {rule.name!r} — "
                    f"{recent}/{rule.max_count} in {rule.window_s}s"
                )
                await self._record_event(
                    check_kind=check_kind,
                    subject=subject,
                    action="blocked",
                    matched_rule=rule.name,
                    reason=reason,
                )
                return FirewallDecision(
                    allowed=False,
                    check_kind=check_kind,
                    subject=subject,
                    matched_rule=rule.name,
                    reason=reason,
                )
        return None

    async def _record_event(
        self,
        *,
        check_kind: CheckKind,
        subject: str,
        action: str,
        matched_rule: str | None,
        reason: str | None,
    ) -> None:
        event_id = uuid.uuid4().hex[:16]
        now_iso = utcnow().isoformat()
        conn = self._db.conn
        async with self._db.write_lock:
            await conn.execute(
                """
                INSERT INTO firewall_events (
                    id, at, check_kind, subject, action,
                    matched_rule, reason, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    now_iso,
                    check_kind.value,
                    subject[:2000],
                    action,
                    matched_rule,
                    reason,
                    json.dumps({}),
                ),
            )
            await conn.commit()

    async def _active_rules_of_kind(self, kind: RuleKind) -> list[FirewallRule]:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM firewall_rules "
            "WHERE kind = ? AND enabled = 1 "
            "ORDER BY priority ASC, created_at ASC",
            (kind.value,),
        ) as cur:
            rows = await cur.fetchall()
        return [_row_to_rule(r) for r in rows]

    async def _fetch_rule_by_id(self, rule_id: str) -> FirewallRule:
        conn = self._db.conn
        async with conn.execute(
            "SELECT * FROM firewall_rules WHERE id = ?", (rule_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            raise FirewallError(f"rule {rule_id!r} vanished mid-insert")
        return _row_to_rule(row)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hostname(url: str) -> str:
    """Extract the lowercase hostname from a URL, or ``''`` on parse failure."""
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return ""
    return (parsed.hostname or "").lower()


def _domain_matches(host: str, pattern: str) -> bool:
    """Match ``host`` against ``pattern`` — exact, ``*.suffix``, or ``fnmatch`` glob."""
    if not host:
        return False
    p = pattern.lower().strip()
    h = host.lower().strip()
    if not p:
        return False
    if p == h:
        return True
    if p.startswith("*."):
        suffix = p[2:]
        return h == suffix or h.endswith("." + suffix)
    return fnmatch.fnmatch(h, p)


def _scope_matches(pattern: str, scope: str) -> bool:
    """Rate-limit scope match — same semantics as domain match on lowercased strings."""
    if not scope:
        return False
    p = pattern.lower().strip()
    s = scope.lower().strip()
    if not p:
        return False
    if p == "*" or p == s:
        return True
    if p.startswith("*."):
        suffix = p[2:]
        return s == suffix or s.endswith("." + suffix)
    return fnmatch.fnmatch(s, p)


def _row_to_rule(row: Any) -> FirewallRule:
    try:
        meta = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
        if not isinstance(meta, dict):
            meta = {}
    except (json.JSONDecodeError, TypeError):
        meta = {}
    return FirewallRule(
        id=row["id"],
        name=row["name"],
        kind=RuleKind(row["kind"]),
        action=RuleAction(row["action"]),
        pattern=row["pattern"],
        scope=row["scope"],
        window_s=int(row["window_s"]) if row["window_s"] is not None else None,
        max_count=int(row["max_count"]) if row["max_count"] is not None else None,
        priority=int(row["priority"] or 100),
        enabled=bool(row["enabled"]),
        description=row["description"],
        created_at=datetime.fromisoformat(row["created_at"]),
        updated_at=datetime.fromisoformat(row["updated_at"]),
        metadata=meta,
    )


def _row_to_event(row: Any) -> FirewallEvent:
    return FirewallEvent(
        id=row["id"],
        at=datetime.fromisoformat(row["at"]),
        check_kind=CheckKind(row["check_kind"]),
        subject=row["subject"],
        action=row["action"],
        matched_rule=row["matched_rule"],
        reason=row["reason"],
    )
