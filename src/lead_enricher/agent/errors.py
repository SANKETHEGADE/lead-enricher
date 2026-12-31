"""Agent error types with no internal imports, so low-level modules (``tools.registry``) can raise or re-raise them."""

from __future__ import annotations


class FatalAPIError(Exception):
    """Credentials, permissions or model-id problem: retrying on other domains cannot succeed."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code

    @property
    def model_unavailable(self) -> bool:
        """HTTP 403/404: this model is not available to the key, though another model may be. A 401 (or Gemini's
        400 "API key not valid") means the key itself is bad, so every call would fail."""
        return self.status_code in (403, 404)
