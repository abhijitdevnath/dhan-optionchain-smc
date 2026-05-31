"""Dhan v2 REST client for Option Chain + Expiry List with rate limiting.

API reference: https://dhanhq.co/docs/v2/option-chain/

Endpoints:
  POST /optionchain            -> full strike-wise chain for an expiry
  POST /optionchain/expirylist -> list of active expiry dates

Rate limit: one unique request every 3 seconds. This client serialises calls
through a token-bucket-style spacing limiter so callers cannot trip the limit.
"""

from __future__ import annotations

import threading
import time
from typing import List, Optional

import requests

from .config import Settings


class DhanAPIError(RuntimeError):
    """Raised when the Dhan API returns an error or malformed payload."""

    def __init__(self, message: str, *, status_code: Optional[int] = None, payload=None):
        super().__init__(message)
        self.status_code = status_code
        self.payload = payload


class _RateLimiter:
    """Ensures at least `min_interval` seconds elapse between acquisitions."""

    def __init__(self, min_interval: float):
        self.min_interval = max(0.0, min_interval)
        self._lock = threading.Lock()
        self._last = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self.min_interval - (now - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()


class DhanClient:
    """Thin, resilient wrapper over the Dhan v2 option-chain endpoints."""

    def __init__(self, settings: Optional[Settings] = None, session: Optional[requests.Session] = None):
        self.settings = settings or Settings.from_env()
        if not self.settings.has_credentials:
            raise DhanAPIError(
                "Missing Dhan credentials. Set DHAN_CLIENT_ID and DHAN_ACCESS_TOKEN "
                "(see .env.example), or use mock mode."
            )
        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "access-token": self.settings.access_token,
                "client-id": self.settings.client_id,
            }
        )
        self._limiter = _RateLimiter(self.settings.min_request_interval)

    # -- low level ---------------------------------------------------------
    def _post(self, path: str, body: dict) -> dict:
        url = f"{self.settings.api_base}{path}"
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.settings.max_retries + 1):
            self._limiter.acquire()
            try:
                resp = self._session.post(url, json=body, timeout=self.settings.timeout)
            except requests.RequestException as exc:  # network errors
                last_exc = exc
                time.sleep(min(2 ** attempt, 8))
                continue

            if resp.status_code == 429:
                # Too many requests; back off beyond the standard interval.
                time.sleep(self.settings.min_request_interval * attempt)
                last_exc = DhanAPIError("Rate limited (429)", status_code=429)
                continue

            if resp.status_code >= 500:
                last_exc = DhanAPIError(
                    f"Server error {resp.status_code}", status_code=resp.status_code
                )
                time.sleep(min(2 ** attempt, 8))
                continue

            try:
                data = resp.json()
            except ValueError:
                raise DhanAPIError(
                    f"Non-JSON response (HTTP {resp.status_code}): {resp.text[:200]}",
                    status_code=resp.status_code,
                )

            if resp.status_code != 200:
                raise DhanAPIError(
                    f"HTTP {resp.status_code}: {data}",
                    status_code=resp.status_code,
                    payload=data,
                )
            if isinstance(data, dict) and data.get("status") not in (None, "success"):
                raise DhanAPIError(f"API returned status={data.get('status')}: {data}", payload=data)
            return data

        raise DhanAPIError(f"Request to {path} failed after retries: {last_exc}")

    # -- public API --------------------------------------------------------
    def expiry_list(self, security_id: int, segment: str) -> List[str]:
        """Return all active expiry dates (YYYY-MM-DD) for an underlying."""
        body = {"UnderlyingScrip": int(security_id), "UnderlyingSeg": segment}
        data = self._post("/optionchain/expirylist", body)
        result = data.get("data", [])
        if not isinstance(result, list):
            raise DhanAPIError(f"Unexpected expirylist payload: {data}", payload=data)
        return result

    def option_chain(self, security_id: int, segment: str, expiry: str) -> dict:
        """Return the raw option-chain payload for one underlying + expiry."""
        body = {
            "UnderlyingScrip": int(security_id),
            "UnderlyingSeg": segment,
            "Expiry": expiry,
        }
        data = self._post("/optionchain", body)
        if "data" not in data:
            raise DhanAPIError(f"Unexpected optionchain payload: {data}", payload=data)
        return data["data"]
