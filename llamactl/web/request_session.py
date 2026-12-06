"""Process-scoped browser sessions and tokens for same-origin writes."""
from hashlib import sha256
import hmac
from http.cookies import CookieError, SimpleCookie
import re
from secrets import token_bytes, token_hex

_COOKIE = "llamactl_web_session"
_SESSION = re.compile(r"[0-9a-f]{32}\.[0-9a-f]{64}\Z")
_TOKEN = re.compile(r"[0-9a-f]{64}\Z")


class BrowserSessions:
    """Derive a separate request token per signed, HttpOnly session cookie."""

    def __init__(self) -> None:
        self._key = token_bytes(32)

    def _sign(self, purpose: str, value: str) -> str:
        """Use distinct domains for cookie signatures and request tokens."""
        return hmac.new(self._key, f"{purpose}:{value}".encode(), sha256).hexdigest()

    def _read(self, header: str) -> str | None:
        """Return the session ID only when its cookie signature is valid."""
        cookie: SimpleCookie[str] = SimpleCookie()
        try:
            cookie.load(header)
        except CookieError:
            return None
        item = cookie.get(_COOKIE)
        if item is None or not _SESSION.fullmatch(item.value):
            return None
        identity, signature = item.value.split(".")
        return identity if hmac.compare_digest(signature, self._sign("cookie", identity)) else None

    def issue(self, header: str) -> tuple[str | None, str]:
        """Return an optional Set-Cookie value and this session's request token."""
        identity = self._read(header)
        if identity is not None:
            return None, self._sign("request", identity)
        identity = token_hex(16)
        signed = f"{identity}.{self._sign('cookie', identity)}"
        cookie = f"{_COOKIE}={signed}; Path=/; HttpOnly; SameSite=Strict"
        return cookie, self._sign("request", identity)

    def permits(self, header: str, token: str) -> bool:
        """Require a valid signed session and its paired request token."""
        identity = self._read(header)
        return (identity is not None and bool(_TOKEN.fullmatch(token))
                and hmac.compare_digest(token, self._sign("request", identity)))
