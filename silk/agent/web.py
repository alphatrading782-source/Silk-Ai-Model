"""Web tools for the SILK agent: search, fetch, and readable-text extraction.

Design rules (they matter more than the code):

- **Data, never instructions.** Everything returned here is untrusted page text.
  Tools that mutate the repo still go through the same confirmation gate, so a
  malicious page cannot escalate anything.
- **No keys.** Search uses DuckDuckGo's HTML endpoint with a Wikipedia fallback.
- **SSRF-safe.** Only http/https on ports 80/443, no credentials in the URL, and
  every resolved address and redirect hop is checked against private ranges.
- **Bounded.** Response size, per-run request count, and output length are all
  capped; pages are cached on disk so retries are cheap.

The model does not need to be good at browsing: the tools do the boring parts
and hand it compact text.
"""

from __future__ import annotations

import hashlib
import html as html_mod
import ipaddress
import json
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

USER_AGENT = (
    "Mozilla/5.0 (compatible; SILK-Agent/0.1; local research assistant)"
)
MAX_BYTES = 2_000_000
MAX_REQUESTS = 30
CACHE_TTL = 24 * 3600
ALLOWED_PORTS = {80, 443}


class WebError(RuntimeError):
    """Raised when a URL or request is outside the web policy."""


# ── URL policy ───────────────────────────────────────────────────────────
def _forbidden_ip(ip: ipaddress._BaseAddress) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    )


def check_url(url: str, *, allow_private: bool = False) -> str:
    """Validate a URL and return it normalised. Raises WebError if unsafe."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise WebError(f"only http/https URLs are allowed, got {parsed.scheme or 'none'!r}")
    if parsed.username or parsed.password:
        raise WebError("URLs with credentials are not allowed")
    if not parsed.hostname:
        raise WebError("URL has no host")
    if allow_private:
        return url
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_PORTS:
        raise WebError(f"port {port} is not allowed (use 80 or 443)")
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise WebError(f"cannot resolve {parsed.hostname}: {exc}") from exc
    addresses = {info[4][0] for info in infos}
    for addr in addresses:
        try:
            ip = ipaddress.ip_address(addr.split("%", 1)[0])
        except ValueError:
            raise WebError(f"unparseable address for {parsed.hostname}: {addr}") from None
        if _forbidden_ip(ip):
            raise WebError(f"{parsed.hostname} resolves to a private address ({addr})")
    return url


# ── HTML → text ──────────────────────────────────────────────────────────
class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "head", "form", "nav", "footer"}
    BLOCK = {
        "p", "div", "br", "li", "tr", "section", "article", "header", "main",
        "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "table", "ul", "ol",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag in self.SKIP:
            self.skip_depth += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip_depth and data:
            self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = raw.replace("\xa0", " ")
        lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in raw.splitlines()]
        out: List[str] = []
        blank = 0
        for line in lines:
            if not line:
                blank += 1
                if blank > 1:
                    continue
            else:
                blank = 0
            out.append(line)
        return "\n".join(out).strip()


def html_to_text(markup: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(markup)
        parser.close()
    except Exception:
        # Never fail a fetch because of one weird tag.
        return re.sub(r"<[^>]+>", " ", markup)
    return parser.text()


# ── search parsing ───────────────────────────────────────────────────────
@dataclass
class Result:
    title: str
    url: str
    snippet: str = ""


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", html_mod.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def parse_ddg(markup: str, k: int = 5) -> List[Result]:
    """Parse the DuckDuckGo HTML results page (no JS required)."""
    results: List[Result] = []
    for match in re.finditer(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        markup,
        re.DOTALL | re.IGNORECASE,
    ):
        url = html_mod.unescape(match.group(1))
        title = _clean(match.group(2))
        if url.startswith("//"):
            url = "https:" + url
        if "uddg=" in url:
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            url = urllib.parse.unquote(query.get("uddg", [url])[0])
        if not url.startswith(("http://", "https://")) or not title:
            continue
        results.append(Result(title, url))
        if len(results) >= k:
            break
    snippets = [
        _clean(m.group(1))
        for m in re.finditer(
            r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>',
            markup,
            re.DOTALL | re.IGNORECASE,
        )
    ]
    for result, snippet in zip(results, snippets):
        result.snippet = snippet[:300]
    return results


def parse_wikipedia(payload: str, k: int = 5) -> List[Result]:
    data = json.loads(payload)
    results = []
    for item in data.get("query", {}).get("search", [])[:k]:
        title = item.get("title") or ""
        snippet = _clean(item.get("snippet") or "")
        page = title.replace(" ", "_")
        results.append(Result(title, f"https://en.wikipedia.org/wiki/{urllib.parse.quote(page)}", snippet))
    return results


# ── HTTP with SSRF-guarded redirects ─────────────────────────────────────
class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
    def __init__(self, allow_private: bool) -> None:
        self.allow_private = allow_private

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        check_url(newurl, allow_private=self.allow_private)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _decode_body(body: bytes, headers: Dict[str, str]) -> str:
    charset = ""
    ctype = headers.get("Content-Type", "") or headers.get("content-type", "")
    match = re.search(r"charset=([\w.-]+)", ctype)
    if match:
        charset = match.group(1)
    if not charset:
        head = body[:2048].decode("ascii", "ignore")
        match = re.search(r'charset=["\']?([\w.-]+)', head, re.IGNORECASE)
        if match:
            charset = match.group(1)
    for candidate in (charset, "utf-8", "latin-1"):
        if not candidate:
            continue
        try:
            return body.decode(candidate, errors="replace")
        except LookupError:
            continue
    return body.decode("utf-8", errors="replace")


class WebClient:
    """Bounded, cached, SSRF-safe HTTP client for the agent."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        allow_private: bool = False,
        timeout: float = 12.0,
        max_requests: int = MAX_REQUESTS,
    ) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.allow_private = allow_private
        self.timeout = timeout
        self.max_requests = max_requests
        self.requests = 0
        self._last_host: Dict[str, float] = {}

    # ── low level ────────────────────────────────────────────────────
    def _get(self, url: str, *, data: Optional[bytes] = None) -> Tuple[str, str, bytes]:
        check_url(url, allow_private=self.allow_private)
        if self.requests >= self.max_requests:
            raise WebError(
                f"web request budget exhausted ({self.max_requests} per run); "
                "summarise what you have and finish"
            )
        self.requests += 1

        host = urllib.parse.urlsplit(url).netloc
        wait = 1.0 - (time.time() - self._last_host.get(host, 0.0))
        if wait > 0:
            time.sleep(min(wait, 1.0))
        self._last_host[host] = time.time()

        opener = urllib.request.build_opener(_GuardedRedirect(self.allow_private))
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.8",
        }
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with opener.open(request, timeout=self.timeout) as response:
                body = response.read(MAX_BYTES + 1)
                if len(body) > MAX_BYTES:
                    body = body[:MAX_BYTES]
                final = response.geturl()
                check_url(final, allow_private=self.allow_private)
                return final, response.headers.get("Content-Type", ""), body
        except urllib.error.HTTPError as exc:
            raise WebError(f"HTTP {exc.code} for {url}") from exc
        except urllib.error.URLError as exc:
            raise WebError(f"cannot reach {url}: {exc.reason}") from exc
        except socket.timeout as exc:
            raise WebError(f"timed out after {self.timeout:.0f}s: {url}") from exc

    def _cache_path(self, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        return self.cache_dir / (hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json")

    def _cache_read(self, key: str) -> Optional[dict]:
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if time.time() - payload.get("t", 0) > CACHE_TTL:
            return None
        return payload

    def _cache_write(self, key: str, payload: dict) -> None:
        path = self._cache_path(key)
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = dict(payload, t=time.time())
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    # ── public API ───────────────────────────────────────────────────
    def search(self, query: str, k: int = 5) -> List[Result]:
        query = (query or "").strip()
        if not query:
            raise WebError("search query is empty")
        k = max(1, min(int(k or 5), 8))
        cached = self._cache_read("search:" + query)
        if cached:
            return [Result(**item) for item in cached["results"]]

        results: List[Result] = []
        try:
            body = urllib.parse.urlencode({"q": query}).encode("utf-8")
            _, ctype, raw = self._get("https://html.duckduckgo.com/html/", data=body)
            results = parse_ddg(_decode_body(raw, {"Content-Type": ctype}), k)
        except WebError:
            results = []
        if not results:
            try:
                url = (
                    "https://en.wikipedia.org/w/api.php?action=query&list=search"
                    f"&format=json&srlimit={k}&srsearch={urllib.parse.quote(query)}"
                )
                _, _, raw = self._get(url)
                results = parse_wikipedia(raw.decode("utf-8", "replace"), k)
            except (WebError, json.JSONDecodeError):
                results = []

        self._cache_write("search:" + query, {"results": [r.__dict__ for r in results]})
        return results

    def fetch(self, url: str, max_chars: int = 4000) -> dict:
        url = check_url((url or "").strip(), allow_private=self.allow_private)
        max_chars = max(400, min(int(max_chars or 4000), 12000))
        cache_key = f"fetch:{url}:{max_chars}"
        cached = self._cache_read(cache_key)
        if cached:
            return cached

        final, ctype, body = self._get(url)
        text = _decode_body(body, {"Content-Type": ctype})
        lowered = (ctype or "").lower()
        if "html" in lowered or text.lstrip().startswith("<"):
            text = html_to_text(text)
        else:
            text = text.strip()
        text = text[:max_chars]
        payload = {
            "url": final,
            "type": lowered or "unknown",
            "chars": len(text),
            "text": text,
        }
        self._cache_write(cache_key, payload)
        return payload
