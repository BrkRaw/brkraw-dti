"""Transform helpers for brkraw-mrs metadata and info mapping."""

from __future__ import annotations

import os
import re
from typing import Any, Optional, cast
from importlib import metadata


def strip_bruker_string(value: Any) -> Any:
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1]
    return text.strip()


def strip_jcamp_string(value: Optional[str]) -> str:
    if value is None:
        return "Unknown"
    text = str(value).strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1]
    text = re.sub(r"\^+", " ", text)
    return " ".join(text.split())


def _bvalue_list(value: Any) -> list:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        value = [value]
    out = []
    for item in value:
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            continue
    return out


def summarize_bvalues(value: Any) -> Optional[str]:
    """Group b-values into shells, e.g. '36 vol: 19.1 x6, 1005.5-1039.6 x30'.

    A new shell starts where the gap to the previous sorted value exceeds
    max(50, 10% of that value). More than 4 shells show the first 3 and '+N more'.
    """
    vals = sorted(_bvalue_list(value))
    if not vals:
        return None
    shells = [[vals[0]]]
    for v in vals[1:]:
        prev = shells[-1][-1]
        if v - prev > max(50.0, 0.1 * prev):
            shells.append([v])
        else:
            shells[-1].append(v)
    parts = []
    for shell in shells:
        lo, hi = shell[0], shell[-1]
        label = f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}-{hi:.1f}"
        parts.append(f"{label} x{len(shell)}")
    if len(parts) > 4:
        extra = len(parts) - 3
        parts = parts[:3] + [f"+{extra} more"]
    return f"{len(vals)} vol: " + ", ".join(parts)
