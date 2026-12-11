import fitz, pathlib, re, json

ROOT = pathlib.Path("/Users/gongfan/scalable-model-editing/KnowledgeEditingPapers")
OUT = pathlib.Path("/Users/gongfan/scalable-model-editing/KnowledgeEditingGuide/extract")
(OUT / "tutorials").mkdir(parents=True, exist_ok=True)
(OUT / "papers").mkdir(parents=True, exist_ok=True)

for pdf in sorted(ROOT.glob("*.pdf")):
    doc = fitz.open(pdf)
    parts = []
    for i, page in enumerate(doc):
        t = page.get_text().strip()
        t = re.sub(r"\n{2,}", "\n", t)
        parts.append(f"--- page {i+1} ---\n{t}")
    (OUT / "tutorials" / (pdf.stem + ".txt")).write_text("\n".join(parts))
    print(pdf.name, len(doc))

index = []
for pdf in sorted((ROOT / "papers").rglob("*.pdf")):
    try:
        doc = fitz.open(pdf)
    except Exception as e:
        print("FAIL", pdf, e)
        continue
    text = ""
    for page in doc[:3]:
        text += page.get_text()
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"abstract", text, re.I)
    start = m.start() if m else 0
    snippet = text[start:start + 6000]
    cat = pdf.parent.name
    (OUT / "papers" / cat).mkdir(exist_ok=True)
    (OUT / "papers" / cat / (pdf.stem[:80] + ".txt")).write_text(snippet)
    index.append({"cat": cat, "file": pdf.name, "pages": len(doc)})
(OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
print(len(index))
