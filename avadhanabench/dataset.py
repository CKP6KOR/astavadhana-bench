"""Load and validate pilot session data from JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .schema import Session


def load_sessions(path: str | Path) -> list[Session]:
    """Load all sessions from a pilot_sessions.json file.

    Parameters
    ----------
    path : str | Path
        Path to the JSON file containing session definitions.

    Returns
    -------
    list[Session]
        Validated list of Session objects.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    sessions_data = raw.get("sessions", [])
    if not sessions_data:
        raise ValueError("No sessions found in dataset file.")

    sessions = [Session.model_validate(s) for s in sessions_data]
    return sessions


def load_session_by_id(
    path: str | Path, session_id: str
) -> Optional[Session]:
    """Load a single session by its ID.

    Parameters
    ----------
    path : str | Path
        Path to the JSON file.
    session_id : str
        The session ID to look up.

    Returns
    -------
    Session or None
    """
    sessions = load_sessions(path)
    for session in sessions:
        if session.id == session_id:
            return session
    return None


def list_session_ids(path: str | Path) -> list[str]:
    """Return all session IDs available in the dataset."""
    sessions = load_sessions(path)
    return [s.id for s in sessions]
