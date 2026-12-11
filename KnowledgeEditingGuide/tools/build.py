import html
import json
import pathlib
import re
import subprocess
import sys

import markdown

BASE = pathlib.Path(__file__).resolve().parent.parent
CHAPTERS = BASE / "chapters"
BUILD = BASE / "build"
BUILD.mkdir(exist_ok=True)

ORDER = [
    "ch00_preface.md",
    "ch01_foundations.md",
    "ch02_task.md",
    "ch03_mechanism.md",
    "ch04_preserve.md",
    "ch05_modify.md",
    "ch06_scenarios.md",
    "ch07_safety.md",
    "ch08_fusion_tools_future.md",
    "appA1_papers.md",
    "appA2_papers.md",
    "appA3_papers.md",
]

FENCE_RE = re.compile(r"^(```|~~~)")


def split_fences(text):
    """Yield (is_code, chunk) so math protection skips code blocks."""
    lines = text.split("\n")
    buf, out, in_code, fence = [], [], False, None
    for line in lines:
        stripped = line.lstrip()
        m = FENCE_RE.match(stripped)
        if m and not in_code:
            if buf:
                out.append((False, "\n".join(buf)))
            buf, in_code, fence = [line], True, m.group(1)
        elif in_code and stripped.startswith(fence) and stripped.strip() == fence:
            buf.append(line)
            out.append((True, "\n".join(buf)))
            buf, in_code = [], False
        else:
            buf.append(line)
    if buf:
        out.append((in_code, "\n".join(buf)))
    return out


class Doc:
    def __init__(self):
        self.math = []
        self.mermaid = []
        self.figure_no = 0

    def protect(self, text):
        parts = []
        for is_code, chunk in split_fences(text):
            if is_code:
                m = re.match(r"\s*```\s*mermaid\s*\n(.*?)\n\s*```\s*$", chunk, re.S)
                if m:
                    self.mermaid.append(m.group(1))
                    indent = re.match(r"\s*", chunk).group(0)
                    parts.append(f"{indent}MERMAIDBLOCK{len(self.mermaid)-1}X")
                else:
                    parts.append(chunk)
                continue
            chunk = re.sub(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", lambda m: self._math(m.group(1), True), chunk, flags=re.S)
            chunk = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<![\s\\])\$(?!\d)", lambda m: self._math(m.group(1), False), chunk)
            parts.append(chunk)
        return "\n".join(parts)

    def _math(self, tex, display):
        self.math.append({"tex": tex.strip(), "display": display})
        return f"MATHTOKEN{len(self.math)-1}X"


def resolve_images(text):
    def slide(m):
        key, page = m.group(1), int(m.group(2))
        return f"(../slides/{key}/p{page:03d}.jpg)"

    text = re.sub(r"\(slide:([A-Z]+):(\d+)\)", slide, text)
    text = re.sub(r"\(img:([^)]+)\)", lambda m: f"(../../KnowledgeEditingPapers/img/{m.group(1)})", text)
    return text


def render_math(items):
    src = BUILD / "math_in.json"
    dst = BUILD / "math_out.json"
    src.write_text(json.dumps(items, ensure_ascii=False))
    subprocess.run(["node", str(BASE / "tools/katex_render.js"), str(src), str(dst)], check=True, cwd=BASE)
    res = json.loads(dst.read_text())
    for e in res["errors"]:
        print("KaTeX error:", e["msg"], "|", e["tex"][:100], file=sys.stderr)
    return res["out"]


def figure_captions(body):
    n = [0]

    def repl(m):
        attrs = m.group(1)
        alt = re.search(r'alt="([^"]*)"', attrs)
        n[0] += 1
        cap = alt.group(1) if alt else ""
        return f'<figure><img{attrs}><figcaption>图 {n[0]}　{cap}</figcaption></figure>'

    return re.sub(r"<p>\s*<img([^>]*)>\s*</p>", repl, body)


def build_toc(body):
    toc = []
    counter = [0]

    def repl(m):
        level, attrs, inner = m.group(1), m.group(2), m.group(3)
        counter[0] += 1
        hid = f"h{counter[0]}"
        if level in ("1", "2"):
            toc.append((int(level), hid, re.sub(r"<[^>]+>", "", inner)))
        return f'<h{level} id="{hid}">{inner}</h{level}>'

    body = re.sub(r"<h([1-4])([^>]*)>(.*?)</h\1>", repl, body, flags=re.S)
    items = []
    for level, hid, text in toc:
        cls = "toc1" if level == 1 else "toc2"
        items.append(f'<li class="{cls}"><a href="#{hid}">{text}</a></li>')
    return body, "\n".join(items)


def main():
    doc = Doc()
    pieces = []
    for name in ORDER:
        p = CHAPTERS / name
        if not p.exists():
            print("missing", name, file=sys.stderr)
            continue
        text = p.read_text()
        text = resolve_images(text)
        text = doc.protect(text)
        pieces.append(f'\n\n<div class="chapter-break"></div>\n\n{text}')
    md_text = "\n".join(pieces)

    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "admonition", "attr_list", "md_in_html", "sane_lists", "def_list"],
        output_format="html5",
    )

    rendered = render_math(doc.math)

    def math_sub(m):
        i = int(m.group(1))
        h = rendered[i]
        if doc.math[i]["display"]:
            return f'<div class="math-display">{h}</div>'
        return h

    body = re.sub(r"<p>\s*MATHTOKEN(\d+)X\s*</p>", math_sub, body)
    body = re.sub(r"MATHTOKEN(\d+)X", math_sub, body)

    def mermaid_sub(m):
        i = int(m.group(1))
        return f'<div class="mermaid-wrap"><pre class="mermaid">{html.escape(doc.mermaid[i])}</pre></div>'

    body = re.sub(r"<p>\s*MERMAIDBLOCK(\d+)X\s*</p>", mermaid_sub, body)
    body = re.sub(r"MERMAIDBLOCK(\d+)X", mermaid_sub, body)

    body = figure_captions(body)
    body, toc = build_toc(body)

    template = (BASE / "tools/template.html").read_text()
    out = template.replace("{{TOC}}", toc).replace("{{BODY}}", body)
    (BUILD / "guide.html").write_text(out)
    print(f"math={len(doc.math)} mermaid={len(doc.mermaid)} chars={len(md_text)}")


if __name__ == "__main__":
    main()
