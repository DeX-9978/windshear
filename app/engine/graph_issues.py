"""Shared critique-issue prefix taxonomy (Approach A).

Critique issues may carry a machine-actionable prefix:
  [set] field X should be Y (record 3)   -> targeted_fix mode=set
  [clear] field X is unsupported         -> targeted_fix mode=clear
  [delete_record] record 2 is out of scope -> targeted_fix mode=delete_record
  [note] informational only              -> no direct fix
Unprefixed issues are treated as [note].
"""
from __future__ import annotations

ISSUE_PREFIXES = ("[set]", "[clear]", "[delete_record]", "[note]")


def parse_issue_prefix(text: str) -> tuple[str, str]:
    """Split a critique issue into (op, rest) using the [set]/[clear]/... prefix.

    Unprefixed issues map to op "note" (not directly actionable).
    """
    stripped = (text or "").strip()
    for prefix in ISSUE_PREFIXES:
        if stripped.lower().startswith(prefix):
            return prefix[1:-1], stripped[len(prefix):].strip()
    return "note", stripped