"""Bounded, read-only thumbnails of complete marks in the local artist's stream."""

import base64
import io
import re
import threading
import time


def score_prefix(raw):
    # Only the current write call's content. Never expose raw tool arguments to the client.
    tail = raw[-48000:].rsplit("<tool_call>", 1)[-1]
    if not re.search(r'<function=write>|"name"\s*:\s*"write"', tail):
        return ""
    body = re.search(r'<parameter=content>\s*|["]content["]\s*:\s*["]', tail)
    if not body:
        return ""
    text = tail[body.end() :].split("</parameter>", 1)[0].replace("\\n", "\n")
    rows=text.split("\n")[:-1][:400]
    while rows and (not rows[0].strip() or rows[0].lstrip().startswith(("//","#",chr(96)*3))):
        rows.pop(0)
    if not rows or not re.fullmatch(r"canvas\s+\d+\s+\d+\s+#[0-9a-fA-F]{3,8}", rows[0].strip(), re.I):
        return ""
    return "\n".join(rows)


def preview(text):
    import paint_engine

    rows = text.splitlines()
    if len(rows) < 2:
        return None
    # An invalid mark is a problem for verification. Keep a clearly labeled
    # preview of the usable marks while the actual artist fixes the file.
    skipped=0
    for attempt in range(3):
        try:
            image, _, count = paint_engine.render("\n".join(rows), preview=True)
            break
        except ValueError as exc:
            errors=[int(n)-1 for n in re.findall(r"(?im)^line (\d+)",str(exc))]
            if not errors or attempt==2 or any(n<=0 or n>=len(rows) or rows[n].lstrip().startswith(("layer","region","clip")) for n in errors):
                raise
            for n in set(errors):
                rows[n]=""
                skipped+=1
    image.thumbnail((720, 540))
    buf = io.BytesIO()
    image.save(buf, "PNG", compress_level=2)
    return dict(
        data="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
        marks=count,
        skipped=skipped,
        layer=next(
            (
                s.split()[1][:42]
                for s in reversed(rows)
                if s.startswith("layer ") and len(s.split()) > 1
            ),
            "Canvas",
        ),
    )


class Monitor:
    def __init__(self):
        self.key = None
        self.frame = None
        self.last = ""
        self.next = 0
        self.busy = False

    def poll(self, key, stream):
        if key != self.key:
            self.key = key
            self.frame = None
            self.last = ""
            self.next = 0
        if self.busy or time.monotonic() < self.next:
            return self.frame
        self.next = time.monotonic() + 3
        text = score_prefix(stream)
        if text and text != self.last:
            self.last = text
            self.busy = True

            def update():
                try:
                    result = preview(text)
                    if result and key == self.key:
                        self.frame = result
                except (ValueError, IndexError, ArithmeticError, OSError):
                    pass
                finally:
                    self.busy = False

            threading.Thread(target=update, daemon=True).start()
        return self.frame
