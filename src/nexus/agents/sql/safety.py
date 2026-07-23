"""SQL safety layer — enforce read-only semantics before execution.

The LLM writes SQL, but we don't trust it.  Rules:

1. Must start with ``SELECT`` or ``WITH`` (after stripping comments +
   whitespace).  This rejects the whole DML/DDL surface up front.
2. Must not contain any banned keyword outside of string literals —
   ``INSERT``, ``UPDATE``, ``DELETE``, ``DROP``, ``ALTER``, ``CREATE``,
   ``TRUNCATE``, ``ATTACH``, ``DETACH``, ``PRAGMA``, ``COPY``, ``VACUUM``,
   ``REPLACE``, ``GRANT``, ``REVOKE``, ``EXECUTE``, ``CALL``.
3. Only a single statement.  Anything after the first ``;`` (outside
   strings/comments) is rejected — blocks stacked-query injections like
   ``SELECT 1; DELETE FROM users``.

This is defence in depth on top of a read-only connection.  Cheap enough
to run on every query — the whole check is a single tokeniser pass.
"""

from __future__ import annotations

import re

_BANNED_KEYWORDS = frozenset(
    {
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "create",
        "truncate",
        "attach",
        "detach",
        "pragma",
        "copy",
        "vacuum",
        "replace",
        "grant",
        "revoke",
        "execute",
        "call",
        "reindex",
        "checkpoint",
    }
)

# Line + block comment strippers.  Applied before tokenisation so a
# ``-- DROP TABLE`` comment doesn't trip the banned-keyword check.
_LINE_COMMENT = re.compile(r"--[^\n]*")
_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


class SQLSafetyError(Exception):
    """Raised when a SQL statement violates the read-only policy."""


def ensure_read_only(sql: str) -> str:
    """Validate ``sql`` and return the cleaned, single-statement form.

    Raises :class:`SQLSafetyError` on any violation.
    """
    if not sql or not sql.strip():
        raise SQLSafetyError("empty SQL")

    stripped = _strip_comments(sql).strip()
    if not stripped:
        raise SQLSafetyError("SQL is only comments")

    # Strip a trailing semicolon so we can enforce single-statement below.
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()

    # First non-whitespace token must be SELECT or WITH.
    first = stripped.split(None, 1)[0].lower()
    if first not in {"select", "with"}:
        raise SQLSafetyError(
            f"only SELECT / WITH queries allowed (saw {first!r})"
        )

    # Reject multiple statements (a ``;`` outside strings/comments after
    # the trailing one we already stripped means stacked).
    if _contains_statement_separator(stripped):
        raise SQLSafetyError("multiple statements are not allowed")

    # Banned keywords — check against a lexed token stream so we're not
    # fooled by substrings inside identifiers or string literals.
    for tok in _lex_identifiers(stripped):
        if tok.lower() in _BANNED_KEYWORDS:
            raise SQLSafetyError(f"banned keyword: {tok.upper()}")

    return stripped


def _strip_comments(sql: str) -> str:
    """Remove line + block comments so keyword scans see only real code."""
    sql = _BLOCK_COMMENT.sub(" ", sql)
    sql = _LINE_COMMENT.sub("", sql)
    return sql


def _contains_statement_separator(sql: str) -> bool:
    """True if ``sql`` contains a ``;`` outside of a string literal."""
    in_single = False
    in_double = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'" and not in_double:
            # Escaped '' inside a single-quoted string.
            if in_single and i + 1 < len(sql) and sql[i + 1] == "'":
                i += 2
                continue
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ";" and not in_single and not in_double:
            return True
        i += 1
    return False


def _lex_identifiers(sql: str) -> list[str]:
    """Yield word-like tokens from ``sql``, ignoring string literals.

    Cheap tokeniser — not a real parser.  Sufficient for banned-keyword
    detection because SQL keywords are always bare identifiers.
    """
    out: list[str] = []
    in_single = False
    in_double = False
    buf: list[str] = []

    def flush() -> None:
        if buf:
            out.append("".join(buf))
            buf.clear()

    i = 0
    while i < len(sql):
        ch = sql[i]
        if in_single:
            if ch == "'":
                if i + 1 < len(sql) and sql[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        elif in_double:
            # Double-quoted identifiers in ANSI SQL — we still emit them
            # since a banned keyword *is* dangerous even quoted.
            if ch == '"':
                flush()
                in_double = False
            else:
                buf.append(ch)
        elif ch == "'":
            flush()
            in_single = True
        elif ch == '"':
            flush()
            in_double = True
        elif ch.isalnum() or ch == "_":
            buf.append(ch)
        else:
            flush()
        i += 1
    flush()
    return out
