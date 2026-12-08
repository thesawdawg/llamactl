"""Web clients for the agent: GitHub, PyPI, Hugging Face, web search and page fetch.

Every method returns plain text for the model. HTTP goes through one injectable `get`, so
tests never touch the network. Fetched text is untrusted: the registry fences it.
"""
from __future__ import annotations

import ipaddress
import re
import socket
from html.parser import HTMLParser
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import httpx

from .tools import ToolError

TIMEOUT = 15.0
MAX_BYTES = 1_000_000            # a page or API answer is cut to this many bytes
PAGE_CHARS = 8000                # text kept of a fetched page
USER_AGENT = "llamactl-agent"
GITHUB = "https://api.github.com"
PYPI = "https://pypi.org/pypi"
HF = "https://huggingface.co"
DDG = "https://html.duckduckgo.com/html/"
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
PACKAGE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
DEFAULT_REPO = "ggml-org/llama.cpp"

Get = Callable[..., httpx.Response]


class _Text(HTMLParser):
    """HTML to readable text: skips scripts and styles, breaks lines at block tags."""

    SKIP = {"script", "style", "noscript", "svg", "head"}
    BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def html_text(html: str) -> str:
    """Readable text of an HTML page.

    Args:
        html: Page source.

    Returns:
        Text with blank runs collapsed.
    """
    parser = _Text()
    parser.feed(html)
    text = "".join(parser.parts)
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


def public_url(url: str, resolve: Callable[[str], list[str]] | None = None) -> str:
    """Accept only http(s) URLs that point at the public internet.

    The agent must not reach the user's gateway, router or other local services through a
    fetch, so loopback, private and link-local addresses are refused.

    Args:
        url: What the model asked to fetch.
        resolve: Host name to IP addresses (tests inject a fake).

    Returns:
        The URL.

    Raises:
        ToolError: For another scheme or a non-public host.
    """
    parts = urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ToolError("only http and https URLs can be fetched")
    host = parts.hostname

    def lookup(name: str) -> list[str]:
        return [str(i[4][0]) for i in socket.getaddrinfo(name, None)]

    try:
        addrs = (resolve or lookup)(host)
    except OSError as e:
        raise ToolError(f"cannot resolve {host}: {e}") from e
    for addr in addrs:
        ip = ipaddress.ip_address(addr)
        if not ip.is_global:
            raise ToolError(f"{host} is not a public address; only the internet can be fetched")
    return url


class Web:
    """The agent's window on the internet.

    Args:
        github_token: Optional token for a higher GitHub rate limit.
        searxng_url: A SearXNG instance for search; empty uses DuckDuckGo.
        hf_token: Hugging Face token for gated repos, or None.
        get: ``httpx.get``-compatible callable (tests inject a fake).
        resolve: Host name resolver for `public_url`.
    """

    def __init__(self, github_token: str = "", searxng_url: str = "",
                 hf_token: str | None = None, get: Get = httpx.get,
                 resolve: Callable[[str], list[str]] | None = None) -> None:
        self.github_token, self.searxng_url = github_token, searxng_url.rstrip("/")
        self.hf_token, self._get, self._resolve = hf_token, get, resolve

    # -- plumbing --------------------------------------------------------------------

    def _fetch(self, url: str, *, headers: dict[str, str] | None = None, **kw: Any) -> httpx.Response:
        """GET with a timeout, redirects and error text a model can act on."""
        try:
            r = self._get(url, headers={"User-Agent": USER_AGENT, **(headers or {})},
                          timeout=TIMEOUT, follow_redirects=True, **kw)
        except httpx.HTTPError as e:
            raise ToolError(f"request to {urlparse(url).netloc} failed: {e}") from e
        if r.status_code == 403 and "rate limit" in r.text.lower():
            raise ToolError("GitHub rate limit reached; set a GitHub token in Settings > Agent")
        if r.status_code >= 400:
            raise ToolError(f"{urlparse(url).netloc} answered {r.status_code} for {url}")
        return r

    def _json(self, url: str, **kw: Any) -> Any:
        try:
            return self._fetch(url, **kw).json()
        except ValueError as e:
            raise ToolError(f"{urlparse(url).netloc} did not answer with JSON") from e

    def _github(self, path: str, **kw: Any) -> Any:
        headers = {"Accept": "application/vnd.github+json"}
        if self.github_token:
            headers["Authorization"] = f"Bearer {self.github_token}"
        return self._json(f"{GITHUB}{path}", headers=headers, **kw)

    @staticmethod
    def _repo(repo: str) -> str:
        if not REPO_RE.match(repo):
            raise ToolError(f"{repo!r} is not an owner/name repository")
        return repo

    # -- GitHub ----------------------------------------------------------------------

    def github_releases(self, repo: str = DEFAULT_REPO, limit: int = 5) -> str:
        """The newest releases of a repository.

        Args:
            repo: ``owner/name``.
            limit: How many releases (at most 15).

        Returns:
            One block per release: tag, date, link and the start of the notes.
        """
        rows = self._github(f"/repos/{self._repo(repo)}/releases",
                            params={"per_page": max(1, min(limit, 15))})
        if not rows:
            return f"{repo} has no releases"
        return "\n\n".join(
            f"{r.get('tag_name')}  {str(r.get('published_at', ''))[:10]}  {r.get('html_url')}\n"
            f"{str(r.get('body') or '').strip()[:600]}" for r in rows)

    def github_search(self, query: str, repo: str = DEFAULT_REPO, kind: str = "issues",
                      limit: int = 8) -> str:
        """Search the issues or pull requests of a repository.

        Args:
            query: Search words (an architecture name, an error message).
            repo: ``owner/name``.
            kind: "issues" or "prs".
            limit: Results (at most 15).

        Returns:
            One line per hit: number, state, title, link, date.
        """
        scope = "is:pr" if kind == "prs" else "is:issue"
        data = self._github("/search/issues", params={
            "q": f"{query} repo:{self._repo(repo)} {scope}", "per_page": max(1, min(limit, 15)),
            "sort": "updated"})
        items = data.get("items") or []
        if not items:
            return f"no {kind} in {repo} match {query!r}"
        return "\n".join(f"#{i['number']} [{i['state']}] {i['title']}  {i['html_url']}  "
                         f"({str(i.get('updated_at', ''))[:10]})" for i in items)

    # -- PyPI ------------------------------------------------------------------------

    def pypi_info(self, package: str = "llamactl") -> str:
        """Version and links of a PyPI package.

        Args:
            package: Project name.

        Returns:
            Latest version, release date, summary and project links.
        """
        if not PACKAGE_RE.match(package):
            raise ToolError(f"{package!r} is not a package name")
        data = self._json(f"{PYPI}/{package}/json")
        info, releases = data.get("info") or {}, data.get("releases") or {}
        version = str(info.get("version", "?"))
        files = releases.get(version) or []
        links = "\n".join(f"  {k}: {v}" for k, v in (info.get("project_urls") or {}).items())
        return (f"{info.get('name', package)} {version}"
                f"{' (' + str(files[0].get('upload_time', ''))[:10] + ')' if files else ''}\n"
                f"{info.get('summary', '')}\n{links}")

    # -- Hugging Face ----------------------------------------------------------------

    def _hf_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.hf_token}"} if self.hf_token else {}

    def hf_model(self, repo: str) -> str:
        """A model repository's card facts: architectures, tags, license and GGUF files.

        Args:
            repo: ``owner/name``.

        Returns:
            Text with the declared architectures (from config.json), pipeline, license, the
            start of the card and the GGUF files with sizes.
        """
        repo = self._repo(repo)
        info = self._json(f"{HF}/api/models/{repo}", headers=self._hf_headers())
        lines = [f"{info.get('id', repo)}  downloads {info.get('downloads', 0):,}  "
                 f"likes {info.get('likes', 0)}  gated={info.get('gated', False)}",
                 f"pipeline: {info.get('pipeline_tag', '?')}  library: "
                 f"{info.get('library_name', '?')}  updated: "
                 f"{str(info.get('lastModified', ''))[:10]}"]
        card = info.get("cardData") or {}
        if card.get("license"):
            lines.append(f"license: {card['license']}")
        cfg = info.get("config") or {}
        if cfg.get("architectures") or cfg.get("model_type"):
            lines.append(f"architectures: {', '.join(cfg.get('architectures') or [])}  "
                         f"model_type: {cfg.get('model_type', '?')}")
        gguf = info.get("gguf") or {}
        if gguf:
            lines.append(f"gguf architecture: {gguf.get('architecture', '?')}  "
                         f"total params: {gguf.get('total', '?')}  context: "
                         f"{gguf.get('context_length', '?')}")
        files = [s["rfilename"] for s in info.get("siblings") or []
                 if str(s.get("rfilename", "")).endswith(".gguf")]
        if files:
            lines.append("gguf files: " + ", ".join(files[:25])
                         + (f" (+{len(files) - 25} more)" if len(files) > 25 else ""))
        return "\n".join(lines)

    # -- web -------------------------------------------------------------------------

    def search(self, query: str, limit: int = 8) -> str:
        """Search the web (SearXNG when configured, else DuckDuckGo).

        Args:
            query: Search words.
            limit: Results (at most 15).

        Returns:
            One block per result: title, link and a snippet.
        """
        limit = max(1, min(limit, 15))
        if self.searxng_url:
            data = self._json(f"{self.searxng_url}/search",
                              params={"q": query, "format": "json"})
            hits = [(r.get("title", ""), r.get("url", ""), r.get("content", ""))
                    for r in (data.get("results") or [])[:limit]]
        else:
            hits = self._duckduckgo(query)[:limit]
        if not hits:
            return f"no results for {query!r}"
        return "\n\n".join(f"{t}\n{u}\n{s}".strip() for t, u, s in hits)

    def _duckduckgo(self, query: str) -> list[tuple[str, str, str]]:
        """Results of DuckDuckGo's HTML page as (title, url, snippet)."""
        html = self._fetch(DDG, params={"q": query}).text
        out: list[tuple[str, str, str]] = []
        for m in re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>'
                             r'(?:.*?class="result__snippet"[^>]*>(.*?)</a>)?', html, re.S):
            href = m.group(1)
            if "uddg=" in href:
                href = parse_qs(urlparse(href).query).get("uddg", [href])[0]
            out.append((html_text(m.group(2)), href, html_text(m.group(3) or "")))
        return out

    def fetch(self, url: str) -> str:
        """A web page as readable text.

        Args:
            url: A public http(s) address.

        Returns:
            The page text, cut to a readable length.
        """
        public_url(url, self._resolve)
        r = self._fetch(url)
        kind = r.headers.get("content-type", "")
        if kind and not kind.startswith(("text/", "application/json", "application/xml")):
            raise ToolError(f"{url} is {kind}, not text")
        body = r.text[:MAX_BYTES]
        text = html_text(body) if "html" in kind or body.lstrip().startswith("<") else body
        return text[:PAGE_CHARS] + (" [cut]" if len(text) > PAGE_CHARS else "")


