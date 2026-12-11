import pathlib
import re
import subprocess
import sys

import pymupdf

BASE = pathlib.Path(__file__).resolve().parent.parent
BUILD = BASE / "build"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
RAW = BUILD / "guide_raw.pdf"
OUT = BASE / "大模型知识编辑_从第一性原理到前沿_详解讲义.pdf"


def print_pdf():
    html = (BUILD / "guide.html").resolve()
    cmd = [
        CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
        "--allow-file-access-from-files", "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=180000", "--no-pdf-header-footer",
        "--generate-pdf-document-outline",
        f"--print-to-pdf={RAW}", f"file://{html}",
    ]
    subprocess.run(cmd, check=True, timeout=1800)


def check_mermaid():
    html = (BUILD / "guide.html").resolve()
    cmd = [
        CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files",
        "--virtual-time-budget=180000", "--dump-dom", f"file://{html}",
    ]
    dom = subprocess.run(cmd, capture_output=True, text=True, timeout=1800).stdout
    errs = re.findall(r'<pre class="mermaid"[^>]*data-error="([^"]*)"[^>]*>(.{0,160})', dom, re.S)
    for msg, src in errs:
        print("MERMAID ERROR:", msg[:160].replace("\n", " "), "| src:", src[:120].replace("\n", " "))
    print("mermaid errors:", len(errs), "| rendered svgs:", dom.count('<svg id="mermaid-'))


def headings():
    text = (BUILD / "guide.html").read_text()
    out = []
    for m in re.finditer(r'<h([12]) id="h\d+">(.*?)</h\1>', text, re.S):
        title = re.sub(r"<[^>]+>", "", m.group(2))
        title = re.sub(r"\s+", " ", title).strip()
        out.append((int(m.group(1)), title))
    return out


def postprocess():
    doc = pymupdf.open(RAW)
    heads = headings()
    toc, page_idx = [], 2
    for level, title in heads:
        probe = title[:18]
        for p in range(page_idx, len(doc)):
            if probe in doc[p].get_text().replace("\n", " "):
                toc.append([level, title, p + 1])
                page_idx = p
                break
    doc.set_toc(toc)
    for i, page in enumerate(doc):
        if i == 0:
            continue
        r = page.rect
        page.insert_text((r.width / 2 - 8, r.height - 22), f"{i + 1}", fontsize=9, color=(0.4, 0.45, 0.55))
        page.insert_text((40, 26), "大模型知识编辑：从第一性原理到前沿", fontsize=7.5, fontname="china-s", color=(0.55, 0.6, 0.7))
    doc.save(OUT, garbage=3, deflate=True)
    print("pages", len(doc), "toc", len(toc), "->", OUT)


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_mermaid()
        sys.exit()
    if "--no-print" not in sys.argv:
        print_pdf()
    postprocess()
