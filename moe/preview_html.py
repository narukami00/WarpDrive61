"""Adapt static HTML for the session-prefixed, opaque Work preview only."""
from html.parser import HTMLParser
import json
import re


# Tokenize a single start tag so examples in JavaScript, comments and attribute
# values stay untouched. Ignore protocol-relative URLs and already scoped paths.
_ATTR = re.compile(r"""([^\s/>=]+)(?:\s*=\s*("[^"]*"|'[^']*'|[^\s>]+))?""")
_HEAD = re.compile(r"\s+|<!--.*?-->|<!doctype\s[^>]*>", re.I | re.S)
_URL = re.compile(r"""(\burl\(\s*["']?|@import\s+["'])/(?!/|\\|preview/)""", re.I)


def render_css(data, sid):
    """Only used for browser stylesheet requests. Source reads stay verbatim."""
    path = "/preview/" + sid + "/"
    return _URL.sub(lambda m: m[1] + path, data.decode("utf-8-sig")).encode()


class _DraftHTML(HTMLParser):
    def __init__(self, text):
        super().__init__(convert_charrefs=False)
        self.lines = [0] + [m.end() for m in re.finditer("\n", text)]
        self.inserts = []

    def handle_starttag(self, tag, attrs):
        if tag == "base":
            return
        raw = self.get_starttag_text()
        line, col = self.getpos()
        for token in _ATTR.finditer(raw, 1):
            if token[1].lower() not in ("src", "href", "poster") or not token[2]:
                continue
            value = token[2].lstrip("\"'")
            if value.startswith("/") and not value.startswith(("//", "/preview/", "/\\")):
                offset = token.start(2) + len(token[2]) - len(value)
                self.inserts.append(self.lines[line - 1] + col + offset)


def render(data, sid):
    text = data.decode("utf-8-sig")
    base = "/preview/" + sid
    # Leave line numbers intact for console errors and the doctype first for
    # standards mode. Do not write transformed markup back into the draft.
    start = 0
    while match := _HEAD.match(text, start):
        start = match.end()
    pieces = [text[:start], f'<meta charset="utf-8"><script src="{base}/.bridge.js"></script>']
    if not re.search(r"""\btype\s*=\s*["']?importmap\b""", text, re.I):
        # Cover root imports in modules while preserving already-prefixed
        # relative imports. A project's own import map always wins.
        paths = json.dumps({"imports": {base + "/": base + "/", "/": base + "/"}})
        pieces.append(f'<script type="importmap">{paths}</script>')
    if re.search(r"""=\s*["']?/(?!/)""", text):
        parser = _DraftHTML(text)
        try:
            parser.feed(text)
            parser.close()
        except (ValueError, AssertionError):
            # An incomplete draft should still render while the agent writes.
            parser.inserts.clear()
        for i in parser.inserts:
            pieces.extend((text[start:i], base))
            start = i
    pieces.append(text[start:])
    return "".join(pieces).encode("utf-8")
