"""Cached, retrying HTTP session for data retrieval."""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import CACHE, USER_AGENT


class CachedSession:
    """GET with on-disk caching, retries, and polite rate limiting."""

    def __init__(self, cache_dir: Path = CACHE, min_interval: float = 0.15):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})
        retry = Retry(
            total=5,
            backoff_factor=0.6,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _key(self, url: str, params: dict | None) -> Path:
        payload = url + "?" + "&".join(f"{k}={params[k]}" for k in sorted(params or {}))
        return self.cache_dir / (hashlib.sha256(payload.encode()).hexdigest() + ".bin")

    def get(self, url: str, params: dict | None = None, timeout: int = 120,
            use_cache: bool = True) -> bytes:
        path = self._key(url, params)
        if use_cache and path.exists():
            return path.read_bytes()
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.get(url, params=params, timeout=timeout)
        self._last = time.monotonic()
        resp.raise_for_status()
        if use_cache:
            path.write_bytes(resp.content)
        return resp.content
