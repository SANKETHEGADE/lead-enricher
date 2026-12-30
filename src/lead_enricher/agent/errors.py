"""Agent error types with no internal imports, so low-level modules (``tools.registry``) can raise or re-raise them."""

from __future__ import annotations


class FatalAPIError(Exception):
    """Credentials, permissions or model-id problem: retrying on other domains cannot succeed."""
