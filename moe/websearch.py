"""Lightweight stdlib web search and page fetcher for WarpDrive61 Chat and Pi."""

import gzip
import html
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
TIMEOUT = 10
MAX_BYTES = 1_500_000

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "for", "of", "to", "in", "on", "at", "by",
    "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "about",
    "into", "that", "this", "these", "those", "it", "its", "their", "them", "they",
    "can", "could", "would", "should", "will", "please", "me", "my", "you", "your",
    "search", "find", "look", "lookup", "tell", "give", "show", "get", "check",
    "web", "online", "internet", "using", "use", "python", "lab", "matplotlib",
    "make", "create", "build", "draw", "generate", "plot", "graph", "chart", "diagram",
    "visual", "visualize", "visualise", "compare", "comparing", "explain", "summary",
    "summarize", "write", "report", "detail", "detailed", "also", "then", "some",
    "data", "info", "information", "proper", "nice", "good", "clean", "best",
}
_STRIP_CLAUSE_RE = re.compile(
    r"(?:\b(?:and|then|also|plus)\s+)?"
    r"\b(?:make|create|draw|generate|build|render|plot|show|give|provide|include|add)\s+"
    r"(?:me\s+)?(?:a|an|the|some)?\s*"
    r"(?:nice|clean|detailed|interactive|visual|neat|clear|proper|good)?\s*"
    r"(?:diagram|chart|graph|plot|figure|visuali[sz]ation|svg|mermaid|flowchart|table|infographic)\b.*$",
    re.I,
)
_STRIP_LEAD_RE = re.compile(
    r"^(?:please\s+|can you\s+|could you\s+)?"
    r"(?:search(?:\s+the\s+web)?(?:\s+for)?|look\s+up|find(?:\s+out)?|check(?:\s+online)?|tell\s+me(?:\s+about)?|give\s+me|get\s+me)\s+",
    re.I,
)


def distill_query(raw_query: str) -> str:
    """Distill a conversational prompt into a clean, high-signal web search query."""
    q = re.sub(r"\s+", " ", (raw_query or "")).strip()
    if not q:
        return ""
    # Short queries (<= 8 words) with no diagram/python instructions stay verbatim.
    words = q.split()
    if len(words) <= 8 and not re.search(r"\b(diagram|chart|plot|python|mermaid|svg)\b", q, re.I):
        return q[:200]
    cleaned = _STRIP_CLAUSE_RE.sub("", q).strip(" ,;:-.")
    cleaned = _STRIP_LEAD_RE.sub("", cleaned).strip(" ,;:-.")
    cleaned = re.sub(r"\b(?:using|with|in)\s+(?:python(?:\s+lab)?|matplotlib|mermaid|svg)\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;:-.")
    if len(cleaned.split()) >= 2:
        return cleaned[:160]
    return q[:160]


def _keyword_fallback_query(raw_query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9.+#/-]{1,}", raw_query or "")
    kept = []
    seen = set()
    for tok in tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        kept.append(tok)
        if len(kept) >= 8:
            break
    return " ".join(kept)


def _load_pi_web_config():
    cfg = Path.home() / ".pi" / "agent" / "web-search.json"
    if not cfg.is_file():
        return {}
    try:
        data = json.loads(cfg.read_text(encoding="utf8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _http_get(url, headers=None, timeout=TIMEOUT):
    hdrs = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/json,text/plain;q=0.9,*/*;q=0.5",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip",
    }
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read(MAX_BYTES)
        if resp.headers.get("Content-Encoding", "").lower() == "gzip":
            raw = gzip.decompress(raw)
        charset = "utf-8"
        m = re.search(r"charset=([^\s;]+)", ctype, re.I)
        if m:
            charset = m.group(1).strip("\"'")
        text = raw.decode(charset, "replace")
        return resp.status, ctype, resp.geturl(), text


def _is_public_url(url):
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False, "Only public http:// and https:// URLs are allowed."
    host = parsed.hostname.lower().rstrip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(
        (".local", ".internal", ".invalid")
    ):
        return False, "Loopback and local hosts are blocked."
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        return False, f"DNS lookup failed: {exc}"
    for info in infos:
        ip_str = info[4][0].split("%")[0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False, "Invalid host IP."
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False, "Private or non-public network address is blocked."
    return True, ""


def _decode_ddg_href(href):
    href = html.unescape(href.strip())
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlsplit(href)
    qs = urllib.parse.parse_qs(parsed.query)
    if "uddg" in qs and qs["uddg"]:
        target = qs["uddg"][0]
        if target.startswith(("http://", "https://")):
            return target
    if href.startswith(("http://", "https://")) and "duckduckgo.com" not in parsed.netloc:
        return href
    return ""


def _strip_tags(fragment):
    text = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _search_brave(query, max_results, api_key):
    url = (
        "https://api.search.brave.com/res/v1/web/search?q="
        + urllib.parse.quote(query)
        + f"&count={max_results}"
    )
    _, _, _, body = _http_get(
        url,
        headers={"Accept": "application/json", "X-Subscription-Token": api_key},
    )
    data = json.loads(body)
    out = []
    for item in (data.get("web") or {}).get("results") or []:
        u = item.get("url") or ""
        if not u.startswith(("http://", "https://")):
            continue
        out.append(
            {
                "title": (item.get("title") or "").strip()[:160],
                "url": u,
                "snippet": _strip_tags(item.get("description") or "")[:320],
                "source": "brave",
            }
        )
        if len(out) >= max_results:
            break
    return out


def _search_searxng(query, max_results, base_url):
    url = (
        base_url.rstrip("/")
        + "/search?format=json&q="
        + urllib.parse.quote(query)
    )
    _, _, _, body = _http_get(url, headers={"Accept": "application/json"})
    data = json.loads(body)
    out = []
    for item in data.get("results") or []:
        u = item.get("url") or ""
        if not u.startswith(("http://", "https://")):
            continue
        out.append(
            {
                "title": (item.get("title") or "").strip()[:160],
                "url": u,
                "snippet": _strip_tags(item.get("content") or "")[:320],
                "source": "searxng",
            }
        )
        if len(out) >= max_results:
            break
    return out


def _search_ddg_lite(query, max_results):
    url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
    status, _, _, body = _http_get(url)
    if status != 200 or "anomaly-modal" in body.lower() or "captcha" in body.lower():
        raise RuntimeError("DuckDuckGo Lite unavailable or rate-limited")
    anchors = re.findall(
        r'<a\s+[^>]*href=["\']([^"\']+)["\'][^>]*class=["\']result-link["\'][^>]*>(.*?)</a>'
        r'|<a\s+[^>]*class=["\']result-link["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
        body,
        re.S | re.I,
    )
    snippets = re.findall(
        r'class=["\']result-snippet["\'][^>]*>(.*?)</td>', body, re.S | re.I
    )
    results = []
    seen = set()
    for idx, match in enumerate(anchors):
        href = match[0] or match[2]
        title = _strip_tags(match[1] or match[3])
        target = _decode_ddg_href(href)
        if not target or target in seen or not title:
            continue
        seen.add(target)
        snip = _strip_tags(snippets[idx]) if idx < len(snippets) else ""
        results.append(
            {
                "title": title[:160],
                "url": target,
                "snippet": snip[:320],
                "source": "web",
            }
        )
        if len(results) >= max_results:
            break
    return results


def _search_mdn(query, max_results):
    url = (
        "https://developer.mozilla.org/api/v1/search?q="
        + urllib.parse.quote(query)
        + f"&size={max_results}"
    )
    _, _, _, body = _http_get(url, headers={"Accept": "application/json"})
    data = json.loads(body)
    out = []
    for doc in data.get("documents") or []:
        path = doc.get("mdn_url") or ""
        if not path:
            continue
        out.append(
            {
                "title": (doc.get("title") or "").strip()[:160],
                "url": "https://developer.mozilla.org" + path,
                "snippet": _strip_tags(doc.get("summary") or "")[:320],
                "source": "mdn",
            }
        )
        if len(out) >= max_results:
            break
    return out


def _search_stackoverflow(query, max_results):
    url = (
        "https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance"
        "&site=stackoverflow&pagesize="
        + str(max_results)
        + "&q="
        + urllib.parse.quote(query)
    )
    _, _, _, body = _http_get(url, headers={"Accept": "application/json"})
    data = json.loads(body)
    out = []
    for item in data.get("items") or []:
        link = item.get("link") or ""
        if not link:
            continue
        tags = ", ".join(item.get("tags") or [])
        meta = f"Score {item.get('score', 0)}, {item.get('answer_count', 0)} answers"
        if tags:
            meta += f" [{tags}]"
        out.append(
            {
                "title": html.unescape(item.get("title") or "")[:160],
                "url": link,
                "snippet": meta[:320],
                "source": "stackoverflow",
            }
        )
        if len(out) >= max_results:
            break
    return out


def _search_wikipedia(query, max_results):
    url = (
        "https://en.wikipedia.org/w/api.php?action=opensearch&format=json&limit="
        + str(max_results)
        + "&search="
        + urllib.parse.quote(query)
    )
    _, _, _, body = _http_get(url, headers={"Accept": "application/json"})
    data = json.loads(body)
    if not isinstance(data, list) or len(data) < 4:
        return []
    titles, descs, urls = data[1], data[2], data[3]
    out = []
    for title, desc, link in zip(titles, descs, urls):
        out.append(
            {
                "title": str(title)[:160],
                "url": str(link),
                "snippet": str(desc)[:320],
                "source": "wikipedia",
            }
        )
    return out


def search(query, max_results=6, source="auto"):
    query = (query or "").strip()
    if not query or len(query) > 400:
        raise ValueError("Enter a search query between 1 and 400 characters.")
    max_results = max(1, min(int(max_results or 6), 10))
    source = (source or "auto").strip().lower()
    if source not in ("auto", "web", "mdn", "stackoverflow", "wikipedia"):
        source = "auto"

    cfg = _load_pi_web_config()
    brave_key = os.getenv("BRAVE_API_KEY") or cfg.get("braveApiKey") or ""
    searxng = os.getenv("SEARXNG_URL") or cfg.get("searxngUrl") or ""

    errors = []
    if source == "mdn":
        return {"query": query, "provider": "mdn", "results": _search_mdn(query, max_results)}
    if source == "stackoverflow":
        return {
            "query": query,
            "provider": "stackoverflow",
            "results": _search_stackoverflow(query, max_results),
        }
    if source == "wikipedia":
        return {
            "query": query,
            "provider": "wikipedia",
            "results": _search_wikipedia(query, max_results),
        }

    search_q = distill_query(query) or query
    providers = []
    if brave_key:
        providers.append(("brave", lambda: _search_brave(search_q, max_results, brave_key)))
    if searxng:
        providers.append(("searxng", lambda: _search_searxng(search_q, max_results, searxng)))
    providers.append(("ddg-lite", lambda: _search_ddg_lite(search_q, max_results)))
    kw_q = _keyword_fallback_query(query)
    if kw_q and kw_q.lower() != search_q.lower():
        providers.append(("ddg-lite-kw", lambda: _search_ddg_lite(kw_q, max_results)))

    for name, fn in providers:
        try:
            items = fn()
            if items:
                return {"query": search_q, "provider": name, "results": items}
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")

    # Clean JSON fallbacks if general web search returned nothing or rate-limited.
    fb_q = kw_q or search_q
    combined = []
    for name, fn in (
        ("wikipedia", lambda: _search_wikipedia(fb_q, min(4, max_results))),
        ("mdn", lambda: _search_mdn(fb_q, min(3, max_results))),
        ("stackoverflow", lambda: _search_stackoverflow(fb_q, min(3, max_results))),
    ):
        try:
            combined.extend(fn())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")
    if combined:
        return {
            "query": query,
            "provider": "docs-fallback",
            "results": combined[:max_results],
        }
    raise RuntimeError("Web search failed: " + "; ".join(errors)[:300])


class _ReadableHTML(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "aside", "iframe"}
    BLOCK_TAGS = {
        "p",
        "div",
        "section",
        "article",
        "main",
        "li",
        "tr",
        "br",
        "hr",
        "blockquote",
        "pre",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_depth = 0
        self.in_title = False
        self.in_pre = False
        self.title = ""
        self.parts = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if t == "title":
            self.in_title = True
        elif t == "pre":
            self.in_pre = True
            self.parts.append("\n```\n")
        elif t in ("h1", "h2", "h3", "h4"):
            self.parts.append("\n" + "#" * int(t[1]) + " ")
        elif t == "li":
            self.parts.append("\n- ")
        elif t == "tr":
            self.parts.append("\n")
        elif t in ("td", "th"):
            self.parts.append(" | ")
        elif t in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self.SKIP_TAGS and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if t == "title":
            self.in_title = False
        elif t == "pre":
            self.in_pre = False
            self.parts.append("\n```\n")
        elif t in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip_depth:
            return
        if self.in_title:
            self.title += data
            return
        if self.in_pre:
            self.parts.append(data)
        else:
            cleaned = re.sub(r"[ \t\r\n]+", " ", data)
            if cleaned.strip():
                self.parts.append(cleaned)

    def text(self):
        raw = "".join(self.parts)
        lines = [line.rstrip() for line in raw.splitlines()]
        out = []
        blank = 0
        for line in lines:
            if line.strip():
                blank = 0
                out.append(line)
            else:
                blank += 1
                if blank <= 1:
                    out.append("")
        return "\n".join(out).strip()


def fetch_page(url, max_chars=7000, timeout=TIMEOUT):
    url = (url or "").strip()
    ok, reason = _is_public_url(url)
    if not ok:
        raise ValueError(reason)
    max_chars = max(500, min(int(max_chars or 7000), 16000))
    status, ctype, final_url, body = _http_get(url, timeout=timeout)
    ok_final, reason_final = _is_public_url(final_url)
    if not ok_final:
        raise ValueError("Redirected to blocked host: " + reason_final)
    title = ""
    if "html" in ctype.lower() or "<html" in body[:500].lower():
        parser = _ReadableHTML()
        parser.feed(body)
        title = re.sub(r"\s+", " ", parser.title).strip()[:180]
        content = parser.text()
    else:
        content = body.strip()
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars] + "\n...[truncated]"
    return {
        "url": final_url,
        "status": status,
        "title": title,
        "content": content,
        "truncated": truncated,
    }


def search_and_fetch(query, max_results=5, source="auto", fetch_top=3, max_chars=2600):
    """Search the web and enrich up to `fetch_top` results in parallel with readable page excerpts."""
    res = search(query, max_results, source)
    items = list(res.get("results") or [])
    top_n = max(0, min(5, int(fetch_top or 0)))
    if not items or top_n <= 0:
        return res

    candidates = [
        (idx, item["url"])
        for idx, item in enumerate(items)
        if str(item.get("url") or "").startswith(("http://", "https://"))
    ][: min(len(items), max(top_n + 2, 5))]

    def _grab(pair):
        idx, url = pair
        try:
            page = fetch_page(url, max_chars=max_chars, timeout=6)
            txt = (page.get("content") or "").strip()
            # Skip empty/cookie-only/bot-challenge stub pages so another result can fill the slot.
            low = txt.lower()
            if len(txt) < 160 or any(
                m in low[:600]
                for m in ("just a moment...", "enable javascript and cookies", "access denied", "verify you are human")
            ):
                return idx, ""
            return idx, txt
        except Exception:
            return idx, ""

    fetched_map = {}
    with ThreadPoolExecutor(max_workers=min(4, len(candidates) or 1)) as pool:
        futs = [pool.submit(_grab, pair) for pair in candidates]
        for fut in as_completed(futs):
            idx, txt = fut.result()
            if txt:
                fetched_map[idx] = txt

    kept = 0
    for idx, item in enumerate(items):
        if kept >= top_n:
            break
        txt = fetched_map.get(idx)
        if txt:
            item["excerpt"] = txt
            kept += 1

    res["fetched"] = kept
    return res


def main():
    try:
        if len(sys.argv) >= 2 and sys.argv[1] == "--search":
            req = json.loads(sys.stdin.buffer.read() or b"{}")
            res = search(
                req.get("query", ""),
                req.get("max_results", 6),
                req.get("source", "auto"),
            )
            sys.stdout.buffer.write(
                (json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8")
            )
            sys.stdout.buffer.flush()
        elif len(sys.argv) >= 2 and sys.argv[1] == "--fetch":
            req = json.loads(sys.stdin.buffer.read() or b"{}")
            res = fetch_page(req.get("url", ""), req.get("max_chars", 7000))
            sys.stdout.buffer.write(
                (json.dumps(res, ensure_ascii=False) + "\n").encode("utf-8")
            )
            sys.stdout.buffer.flush()
        else:
            raise ValueError("Use --search or --fetch")
    except Exception as exc:  # noqa: BLE001
        sys.stdout.buffer.write(
            (json.dumps({"error": str(exc)[:300]}, ensure_ascii=False) + "\n").encode("utf-8")
        )
        sys.stdout.buffer.flush()
        sys.exit(1)


if __name__ == "__main__":
    main()
