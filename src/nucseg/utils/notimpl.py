"""Marker used by every not-yet-written function so tests can skip cleanly.

STATUS: implemented (repo setup). Delete the ``raise todo(...)`` line when you
implement a function; the matching test in tests/ then runs automatically.
"""


class NotImplementedYet(NotImplementedError):
    """Raised by stubs. Tests treat it as 'skip', CI stays green until implemented."""


def todo(owner: str, what: str) -> NotImplementedYet:
    return NotImplementedYet(f"TODO({owner}): {what}")
