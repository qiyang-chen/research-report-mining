"""Bounded, explicit HTTP requests; no cookies, retries, redirects or disk cache."""

from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener
import ssl
from contextlib import contextmanager
from contextvars import ContextVar

_POLICY = ContextVar('digalpha_network_policy', default=None)


@contextmanager
def network_policy(allow_network=False, allowed_urls=()):
    """Scoped policy for built-in workflows; does not change legacy CLI defaults."""
    if type(allow_network) is not bool or any(not isinstance(url, str) or not url.startswith('https://') for url in allowed_urls):
        raise ValueError('Network policy requires a boolean and explicit HTTPS source URLs.')
    allowed = frozenset(allowed_urls) if allow_network else frozenset()
    parent = _POLICY.get()
    token = _POLICY.set(allowed if parent is None else allowed.intersection(parent))
    try:
        yield
    finally:
        _POLICY.reset(token)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_bytes(url: str, *, data: bytes | None = None, headers: dict | None = None,
                  max_bytes: int = 2 * 1024**2, ca_bundle: str | None = None) -> bytes:
    policy = _POLICY.get()
    if policy is not None and (data is not None or url not in policy):
        raise ValueError('Network request is forbidden by the workflow policy.')
    request = Request(url, data=data, headers={"User-Agent": "digAlpha-research/0.1", **(headers or {})})
    try:
        handlers = [NoRedirect]
        if ca_bundle is not None:
            handlers.append(HTTPSHandler(context=ssl.create_default_context(cafile=ca_bundle)))
        with build_opener(*handlers).open(request, timeout=30) as response:
            if int(response.headers.get("Content-Length", "0")) > max_bytes:
                raise ValueError("Response exceeds the in-memory download limit.")
            result = response.read(max_bytes + 1)
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}; request failed (response body and credentials withheld).") from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError("Network request failed or timed out; no automatic retry.") from None
    if len(result) > max_bytes:
        raise ValueError("Response exceeds the in-memory download limit.")
    return result
