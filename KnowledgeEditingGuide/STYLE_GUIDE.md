# 《大模型知识编辑：从第一性原理到前沿》讲义写作规范

## 目标读者与目标
读者：懂一点 Python 和高中/大一数学（向量、矩阵乘法、求导、概率）的中文读者，**没有读过任何知识编辑论文**。
目标：读者只看这份讲义，不看原始 PDF，也能完整掌握 `KnowledgeEditingPapers` 目录中 8 份 tutorial 幻灯片和 172 篇论文的全部核心知识点。

## 写作原则（必须遵守）
1. **全部用中文**写，专业术语首次出现时给出英文原名，例如"知识神经元（Knowledge Neuron, KN）"。
2. **第一性原理**：每个方法都按"它要解决什么问题 → 最朴素的做法为什么不行 → 关键洞察 → 具体怎么做（含公式）→ 效果与局限"的顺序讲。不要只罗列结论。
3. **先直觉后公式**：先用生活类比或小例子讲清楚，再给公式；公式里每个符号都要解释含义和形状（维度）。重要推导要一步一步写出来（如 ROME 的闭式解、MEND 的秩一梯度）。
4. **具体例子贯穿**：尽量使用统一的跑例，例如编辑"美国总统是谁 → 拜登"、"埃菲尔铁塔位于 → 罗马（反事实编辑）"、"梅西赢得过几次世界杯"。
5. **每一节结尾**用一个"一句话总结"框收尾；遇到常见误解用"误区"框。
6. 准确性第一：数字/结论以论文和幻灯片为准；不确定的具体数字不要编造，宁可定性描述。
7. 篇幅：宁可详细，不要省略。每个主要方法至少 400–1500 字。

## Markdown 约定（渲染器依赖这些约定，务必严格遵守）
- 每个文件只用一个一级标题 `# 第X章 标题`；节用 `##`，小节用 `###`，再下一级用 `####`。不要手写编号以外的奇怪符号。
- **数学公式**：行内用 `$...$`，独立公式用单独成行的 `$$ ... $$`（`$$` 各自独占一行或与公式同一行均可，但公式块前后要空一行）。使用 KaTeX 支持的语法：多行用 `\begin{aligned} ... \end{aligned}`，不要用 `align`/`equation` 环境，不要用 `\label`、`\tag` 之外的不常见宏。不要在 `$...$` 中放中文以外的特殊 HTML 字符；中文请用 `\text{中文}`。
- **流程图/结构图**：用 mermaid 代码块：
  ````
  ```mermaid
  flowchart LR
    A["输入 x"] --> B["范围分类器"]
  ```
  ````
  规则：节点文字一律放在双引号里；不要在节点文字中使用双引号、`<br>` 以外的 HTML；换行用 `<br/>`；只使用 `flowchart`、`sequenceDiagram`、`graph`、`mindmap`、`timeline` 这几类；每个图控制在 25 个节点以内。
- **提示框**（admonition 语法，内容必须缩进 4 个空格，框内可写公式和列表）：
  ```
  !!! tip "直觉"
      这里写直觉解释。

  !!! note "一句话总结"
      这里写总结。

  !!! warning "误区"
      这里写常见误解。

  !!! example "例子"
      这里写具体例子。
  ```
- **幻灯片配图**：tutorial 的每一页已渲染为图片，存放在 `/Users/gongfan/scalable-model-editing/KnowledgeEditingGuide/slides/<KEY>/pNNN.jpg`（NNN 三位页码）。KEY 与文件对应：
  - `AAAI` = AAAI2024 Tutorial（192 页） `AACL` = AACL2023 Tutorial（201 页） `COLING` = COLING2024 Tutorial（193 页） `IJCAI` = IJCAI2024 Tutorial（197 页）
  - `CCL` = CCL2024 中文 tutorial《大模型知识机理、融合与编辑》（109 页） `NLPCC` = NLPCC2024（82 页） `VALSE` = VALSE2024（60 页） `TALK` = 特邀报告 Editing LLMs: Advancing Machine Understanding and Control（55 页）
  - 每份幻灯片的文字已抽取到 `/Users/gongfan/scalable-model-editing/KnowledgeEditingGuide/extract/tutorials/<KEY>.txt`，按 `--- page N ---` 分页。
  - 引用语法：`![图注（中文，说明这张图要看什么）](slide:AAAI:88)`，渲染器会自动替换为图片。
  - **插图前必须用 Read 工具打开对应 jpg 亲眼确认图片内容合适**。只挑选真正有图（架构图、实验曲线、示意图）的页，不要选纯文字页。每章 8–20 张为宜。图注要解释图中关键元素，让读者看懂。
- 表格用标准 Markdown 表格。
- 引用论文时写"论文名（会议 年份）"，例如"ROME（Locating and Editing Factual Associations in GPT, NeurIPS 2022）"。

## 资料位置
- 论文 PDF：`/Users/gongfan/scalable-model-editing/KnowledgeEditingPapers/papers/<类别>/<编号>_<标题> [arXiv号].pdf`
- 论文摘要+引言文字（已抽取前 3 页约 6000 字符）：`/Users/gongfan/scalable-model-editing/KnowledgeEditingGuide/extract/papers/<类别>/*.txt`
- 如需论文更多细节（方法公式、实验结果），可用 python3 + pymupdf 读取全文，例如：
  `python3 -c "import pymupdf;d=pymupdf.open('路径');print(''.join(p.get_text() for p in d[2:6]))"`
- 论文清单与分类：`/Users/gongfan/scalable-model-editing/KnowledgeEditingPapers/README.md`
