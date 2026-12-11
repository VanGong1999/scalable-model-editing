import pathlib
import re
import shutil
import sys

import pymupdf

BASE = pathlib.Path(__file__).resolve().parent.parent
BUILD = BASE / "build"
SITE = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "site"
PAPERS_IMG = BASE.parent / "KnowledgeEditingPapers" / "img"
PDF_URL = ("https://github.com/VanGong1999/scalable-model-editing/raw/main/KnowledgeEditingGuide/"
           "%E5%A4%A7%E6%A8%A1%E5%9E%8B%E7%9F%A5%E8%AF%86%E7%BC%96%E8%BE%91_%E4%BB%8E%E7%AC%AC%E4%B8%80"
           "%E6%80%A7%E5%8E%9F%E7%90%86%E5%88%B0%E5%89%8D%E6%B2%BF_%E8%AF%A6%E8%A7%A3%E8%AE%B2%E4%B9%89.pdf")

SCREEN_CSS = """
<style>
@media screen {
  html { background: #eef1f6; }
  body { max-width: 860px; margin: 0 auto; padding: 24px 28px 60px; background: #fff;
         box-shadow: 0 0 18px rgba(0,0,0,.06); font-size: 16px; }
  .cover { height: auto; min-height: 70vh; margin: 0 0 20px; padding: 40px 16px; }
  .chapter-break { height: 1px; margin: 48px 0 24px; border-top: 1px dashed #c9d4e6; }
  figure img { max-height: none; }
  .math-display { overflow-x: auto; overflow-y: hidden; }
  .topbar { position: sticky; top: 0; z-index: 10; background: rgba(255,255,255,.95); backdrop-filter: blur(4px);
            border-bottom: 1px solid #dde3ec; margin: -24px -28px 16px; padding: 8px 18px; font-size: 14px;
            display: flex; gap: 18px; align-items: center; }
  .topbar b { color: #1f4e9c; margin-right: auto; }
  table { display: block; overflow-x: auto; }
  html, body { overflow-x: hidden; }
  body { box-sizing: border-box; width: 100%; }
  .mermaid-wrap, .katex-display, pre, .admonition { max-width: 100%; overflow-x: auto; }
  pre.mermaid { display: block; white-space: normal; }
  .topbar { flex-wrap: wrap; }
}
@media screen and (max-width: 640px) {
  body { padding: 14px 12px 40px; font-size: 15px; }
  .topbar { margin: -14px -12px 12px; }
  .cover .t1 { font-size: 26pt; }
  h1 { font-size: 18pt; padding: 12px 14px; }
}
::-webkit-scrollbar { display: initial; }
</style>
"""

TOPBAR = (f'<div class="topbar"><b>大模型知识编辑 · 详解讲义</b>'
          f'<a href="#toc">目录</a><a href="{PDF_URL}">下载 PDF</a>'
          f'<a href="https://github.com/VanGong1999/scalable-model-editing">GitHub</a></div>')


def main():
    if SITE.exists():
        for p in SITE.iterdir():
            if p.name == ".git":
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    SITE.mkdir(parents=True, exist_ok=True)
    html = (BUILD / "guide.html").read_text()

    slides = sorted(set(re.findall(r'\.\./slides/([A-Z]+)/(p\d{3})\.jpg', html)))
    for key, page in slides:
        src = BASE / "slides" / key / f"{page}.jpg"
        dst = SITE / "slides" / key / f"{page}.jpg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        pix = pymupdf.Pixmap(str(src))
        if pix.width > 1100:
            pix = pymupdf.Pixmap(pix, 1100, int(pix.height * 1100 / pix.width))
        pix.save(str(dst), jpg_quality=72)
    html = html.replace("../slides/", "slides/")

    imgs = set(re.findall(r'\.\./\.\./KnowledgeEditingPapers/img/([^"\')]+)', html))
    (SITE / "img").mkdir(exist_ok=True)
    for name in imgs:
        shutil.copy(PAPERS_IMG / name, SITE / "img" / name)
    html = html.replace("../../KnowledgeEditingPapers/img/", "img/")

    katex = BASE / "node_modules/katex/dist"
    (SITE / "assets/katex").mkdir(parents=True)
    shutil.copy(katex / "katex.min.css", SITE / "assets/katex/katex.min.css")
    shutil.copytree(katex / "fonts", SITE / "assets/katex/fonts")
    shutil.copy(BASE / "node_modules/mermaid/dist/mermaid.min.js", SITE / "assets/mermaid.min.js")
    html = html.replace("../node_modules/katex/dist/katex.min.css", "assets/katex/katex.min.css")
    html = html.replace("../node_modules/mermaid/dist/mermaid.min.js", "assets/mermaid.min.js")

    html = html.replace("<head>", '<head>\n<meta name="viewport" content="width=device-width, initial-scale=1">', 1)
    html = html.replace("</head>", SCREEN_CSS + "</head>", 1)
    html = html.replace("<body>", "<body>\n" + TOPBAR, 1)
    html = html.replace('<nav class="toc">', '<nav class="toc" id="toc">', 1)
    html = html.replace('document.title = "DONE";', "")

    (SITE / "index.html").write_text(html)
    (SITE / ".nojekyll").write_text("")
    size = sum(p.stat().st_size for p in SITE.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"slides={len(slides)} imgs={len(imgs)} size={size/1e6:.1f}MB -> {SITE}")


if __name__ == "__main__":
    main()
