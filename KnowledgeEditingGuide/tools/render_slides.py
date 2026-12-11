import fitz, pathlib

ROOT = pathlib.Path("/Users/gongfan/scalable-model-editing/KnowledgeEditingPapers")
OUT = pathlib.Path("/Users/gongfan/scalable-model-editing/KnowledgeEditingGuide/slides")

KEYS = {
    "AAAI": "AAAI2024@Tutorial_Knowledge Editing for LLMs.pdf",
    "AACL": "AACL2023@Tutorial_Editing LLMs.pdf",
    "CCL": "CCL2024@大模型知识机理、融合与编辑.pdf",
    "COLING": "COLING2024@Tutorial_Knowledge Editing for LLMs.pdf",
    "IJCAI": "IJCAI2024@Tutorial_Knowledge Editing for LLMsl.pdf",
    "NLPCC": "NLPCC2024@Tutorial_Knowledge Mechanism, Fusion, Editing for LLMs.pdf",
    "VALSE": "VALSE2024@Tutorial_Knowledge Mechanism and Editing for LLMs.pdf",
    "TALK": "Editing Large Language Models Advancing Machine Understanding and Control.pdf",
}

for key, name in KEYS.items():
    d = OUT / key
    d.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(ROOT / name)
    for i, page in enumerate(doc):
        target = d / f"p{i+1:03d}.jpg"
        if target.exists():
            continue
        zoom = 1400 / page.rect.width
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        pix.save(target, jpg_quality=80)
    print(key, len(doc))
