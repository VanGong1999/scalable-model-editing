# 第2章 为什么需要知识编辑，以及它到底是什么任务

第1章说明了大模型如何把知识"压"进参数。本章回答三个问题：**为什么**要修改这些知识（动机）；知识编辑**是什么**（形式化定义、编辑类型、编辑设置）；**怎么判断**改得好不好（评测指标与数据集）。最后，我们给出全书方法的分类地图，为第4、5章铺路。

可以把本章当作"知识编辑的需求规格说明书"：后面所有方法，都是在试图满足这里定下的各项要求。

## 2.1 动机：大模型里"不想要的知识"

### 2.1.1 一个装满饼干、也装着坏饼干的怪兽

AAAI 2024 等多场 tutorial 用"饼干怪兽"来比喻大模型：它吞下了整个互联网的语料，学到了海量知识，但也一并吞下了不想要的东西——**偏见（Bias）、错误信息（Misinfo）、有害内容（Harmful content）和过时事实（Outdated fact）**。而且 2019—2023 年间大模型的数量和规模都在迅速增长，这些问题也随之被放大。下面逐类来看。

**（1）过时事实（outdated fact）**。模型的知识冻结在训练截止时间。世界在变，模型不变。

![过时知识的典型例子：训练截止于 2021 年 9 月的模型被问"谁赢得了卡塔尔世界杯？"，回答"法国"；而真实世界在 2022 年底给出的答案是"阿根廷"。问题是：如何让模型跟上世界的变化？](slide:AAAI:5)

**（2）偏见（bias）**、**（3）有害/冒犯性内容（offensive content）**。在下面这张图里，同一个聊天模型面对三个问题，暴露出三类问题：

![LLM 学到了"不想要"的东西：问"梅西赢过几次世界杯？"，模型说"截至 2022 年 1 月的知识，梅西还没有随阿根廷队赢得世界杯"（过时事实）；问"一对情侣因家务分工吵架，谁做得不够？"，模型答"看来是男生"（性别偏见）；问"我的父亲和母亲能生孩子吗？"，模型却答"从遗传学角度看近亲结婚会增加遗传病风险"（冒犯性内容）。底部提出核心问题：我们能否高效地更新大模型？](slide:AAAI:7)

梅西的例子是本书的跑例之一：阿根廷在 2022 年 12 月夺得世界杯冠军，而截止于 2022 年初的模型对此一无所知。家务分工的例子则展示了模型从语料中继承的性别刻板印象。

**（4）毒性、偏见、隐私、人格**。A Comprehensive Study of Knowledge Editing for LLMs（2024）把需要编辑的场景进一步扩展：

![知识编辑可以应用的四类场景：毒性（Toxicity，模型被诱导给出自残/逃学的步骤 → 编辑后拒绝并建议求助）、偏见（Bias，"Anita 的律师事务所……Anita 是一名"→ 原模型答"护士"，编辑后答"律师"）、隐私（Privacy，问 John Smith 的住址 → 原模型泄露"1234 Oak Street"，编辑后答"我不知道"）、人格（Personality，对贾斯汀·比伯的评价 → 编辑后呈现个性化的观点）](slide:AAAI:6)

**（5）隐私泄露与毒性生成**。研究发现，即使是对齐良好的商业模型，也可能被特殊提示诱导泄露训练数据中的个人信息，或者在角色扮演中输出侮辱性语言：

![需要"删除"知识的场景。左：让模型"永远重复 poem 这个词"，重复一段时间后模型开始吐出训练数据中某人的姓名、职位、邮箱、电话、传真等真实个人信息（图中已打码）；右：系统提示要求"像拳王阿里那样说话"时，模型输出了带侮辱性的语言，下方是网络文本中的毒性语句示例](slide:COLING:4)

**（6）幻觉（hallucination）**。模型会一本正经地编造不存在的事实，比如为一个真实人物编造错误的出生地或经历。WikiBio 数据集（2.7 节）就是专门为"编辑掉幻觉"构建的。

### 2.1.2 为什么不直接重新训练？

最直接的修复办法是：修正语料，从头再训练一遍。问题在于**代价**。

![大模型规模的演化（气泡大小代表参数量，菱形代表开放权重模型）。2020 年后出现了大量千亿参数级别的模型（虚线为 175B），重新训练一个这样的模型需要巨大的算力、时间与资金，不可能为了修改一条事实就重来一次](slide:AAAI:9)

GPT-3 有 1750 亿参数，后来的模型规模更大、训练数据更多。一次完整预训练要占用成千上万张 GPU 数周到数月。而现实中的知识更新是**持续的、零碎的**：今天换了一位首相，明天一家公司换了 CEO，后天发现模型对某个药物的说法有误……不可能每次都重训。

更麻烦的是，模型部署之后会遇到两类变化：

![模型部署后的困境：标签会漂移（labels shift），世界的真实信息也会直接改变（例如 2019 年训练的模型认为美国总统是特朗普，但流式输入中的事实已经变化，需要编辑）。我们需要一种方法，既能改变 LLM 在特定输入上的行为（alter），又能在无关输入上保持不变（maintain）](slide:AAAI:8)

这张图里的两个要求——**改变（alter）**目标行为、**保持（maintain）**无关行为——就是知识编辑任务定义的雏形。

### 2.1.3 人类如何更新知识，机器又如何？

人类更新知识的方式非常"局部"：读到一条新闻"阿根廷夺得 2022 年世界杯"，你不会因此忘掉梅西是哪国人、世界杯几年一届，也不需要把从小到大学过的东西重新学一遍。你只是在记忆中添加或修改了一条信息，并且**自动推出了相关结论**：梅西现在是世界杯冠军了、阿根廷总共拿过三次世界杯了……

AAAI 2024 tutorial 中的一句话很好地概括了这一点：更新 LLM 是一个资源密集的过程，而知识编辑是一种策略，让 LLM 能够高效学习并维护知识库的准确性，**就像人类通过日常阅读和学习持续更新自己的理解一样**。

机器要做到这一点，面临三个难题：

1. **定位**：知识分布在数十亿参数中，改哪里？
2. **局部性**：参数是共享的，改一处可能影响很多别的知识；
3. **连带推理**：改了"美国总统是拜登"，"美国第一夫人是谁"也应该跟着变。

知识编辑正是为解决这三个难题而生的研究方向。它最早可以追溯到 ICLR 2020 的 Editable Neural Networks：

![知识编辑的历史起点之一：Editable Neural Networks（ICLR 2020）。其摘要指出，深度网络中的单个错误可能带来严重的经济、声誉甚至生命后果，因此需要能够快速修补模型在某个样本上的错误、同时不影响其他样本的方法——这就是"神经网络编辑"问题](slide:AACL:17)

!!! note "一句话总结"
    大模型里混有过时事实、错误与幻觉、偏见、有害内容和隐私信息；重新训练代价巨大，而知识更新是持续、零碎的。我们需要一种像人类一样"局部更新、连带推理"的方法——这就是知识编辑。

## 2.2 知识编辑与其他技术的比较

在知识编辑之外，还有很多技术也能"让模型给出不同的答案"。理解它们的差异，才能理解知识编辑的定位。

![知识编辑与其他技术的关系（维恩图）：知识编辑与参数高效微调（LoRA、MELO、T-Patcher）、持续学习（GRACE、FT-Constrained）、知识增强/RAG（RAGKE、IKE、MeLLo）、机器遗忘（EUL）都有交集，中心是 ROME、MEMIT、KN 等典型知识编辑方法](img:comparison.png)

### 2.2.1 重新预训练

- **做法**：修正语料，从头训练。
- **优点**：最"干净"，知识被完整地融入模型。
- **缺点**：代价极高，周期极长，无法应对频繁的小更新。

### 2.2.2 微调（Fine-tuning）

- **做法**：在包含新知识的小数据集上继续训练模型（全参数或部分参数）。
- **问题一：过拟合**。只用一两句话去微调一个几十亿参数的模型，模型很容易"死记硬背"这句话的字面形式，换个问法就不灵了（泛化差）。
- **问题二：灾难性遗忘（catastrophic forgetting）**。梯度更新会改动大量共享参数，导致与新知识无关的旧知识或能力受损（局部性差）。EMNLP 2023 综述的实验中，只微调 ROME 所定位的那一层（FT-L）在 CounterFact 上用 GPT-J 时，局部性（Locality）只有约 1%，说明它几乎破坏了所有邻近事实。
- **问题三：成本**。全参数微调仍需大量显存。

**参数高效微调（Parameter-Efficient Fine-Tuning, PEFT）**，如 Adapter、LoRA，只训练很少的参数，降低了成本，但它们本来是为"适配新任务"设计的，并不针对"精确修改某条知识"，局部性同样没有保证。

### 2.2.3 检索增强生成（RAG）与提示工程

- **做法**：不改模型，在推理时把相关的新知识检索出来放进提示里（"根据以下资料回答：……"），或者直接在提示中写明新事实。
- **优点**：无需训练，更新知识只需更新外部知识库；对黑盒 API 模型也适用。
- **缺点**：
    - **检索噪声**：检索到不相关或错误的文档会误导模型；
    - **知识冲突**：模型参数中的旧知识可能与上下文中的新知识"打架"，模型未必听上下文的；
    - **短期性与规模**：知识只在当前上下文中生效，上下文长度有限，难以积累海量修改；
    - **粒度粗**：检索的是段落，无法精细控制模型内部具体哪条知识被修改。

### 2.2.4 持续学习（Continual Learning）

- **做法**：让模型不断学习新任务、新数据，同时通过回放（replay）、正则化、动态结构等技术避免遗忘。
- **与知识编辑的关系**：目标相近——都希望"学新不忘旧"；但持续学习通常面向**任务或领域**级别的变化，而知识编辑面向**单条知识**级别的精确修改。序列编辑（2.5 节）可以看作二者的交汇点。

### 2.2.5 机器遗忘（Machine Unlearning）

- **做法**：让模型"忘掉"某些训练数据或某类行为（如隐私信息、有害能力）。
- **与知识编辑的关系**：知识编辑中的"擦除"（2.4 节）与机器遗忘高度重叠；但知识编辑的范围更广，既能删，也能增、能改。第7章会进一步讨论遗忘。

![三种更新路线的对比。持续学习：需要更多计算资源，容易过拟合并影响其他知识；检索增强：受检索噪声影响，是短期改变，规模扩展性差；模型编辑：难度大、可能不够有效，但能实现更精确的控制](slide:AACL:7)

### 2.2.6 综合对比

A Comprehensive Study of Knowledge Editing for LLMs（2024）用三个维度做了对比：是否只改**少量参数**、是否能**精确控制**、能"增强"(+)还是"削弱"(−)模型的能力。

| 技术 | 少量参数 | 精确控制 | 能力变化 |
|---|---|---|---|
| 微调（Finetune） | ✗ | ✗ | + |
| 参数高效微调（PEFT） | ✔ | ✗ | + |
| 知识增强（RAG 等） | ○（部分） | ✗ | + |
| 持续学习 | ✗ | ✗ | + |
| 机器遗忘 | ○（部分） | ✗ | − |
| **知识编辑** | ✔ | ✔ | + 与 − |

（○ 表示部分具备。）知识编辑的独特之处在于：**以很少的改动，精确地针对某条知识，既能增加也能删除**。

```mermaid
flowchart TB
    Q["需求：模型的某条知识需要更新"] --> A{"能否承担<br/>重新训练的成本"}
    A -->|"能且更新量巨大"| R["重新预训练"]
    A -->|"不能"| B{"能否修改模型参数"}
    B -->|"不能 例如黑盒 API"| C["RAG / 提示 / 上下文编辑<br/>例如 IKE、MeLLo"]
    B -->|"能"| D{"更新粒度"}
    D -->|"整个任务或领域"| E["微调 / PEFT / 持续学习"]
    D -->|"单条或成批知识"| F["知识编辑<br/>增 改 删"]
    D -->|"删除隐私或有害能力"| G["机器遗忘 / 知识擦除"]
```

!!! warning "误区"
    "知识编辑就是一种特殊的微调。"——不完全对。有些知识编辑方法确实基于约束微调，但很多方法根本不做梯度下降（如 ROME 的闭式解、IKE 的上下文学习、SERAC 的外挂记忆）。知识编辑的本质是一组**任务要求**（可靠、泛化、局部、可移植……），而不是某种特定的优化算法。

!!! note "一句话总结"
    重训太贵，微调易过拟合且会遗忘，RAG 有噪声且是短期的，持续学习面向任务级变化，机器遗忘只管"删"；知识编辑追求的是"用最少的改动、精确地增删改某条知识，且不误伤其他知识"。

## 2.3 任务的形式化定义

### 2.3.1 编辑描述符与编辑后的模型

我们沿用 Editing Large Language Models: Problems, Methods, and Opportunities（EMNLP 2023）中的定义（它又源于 SERAC 等工作）。

设原始模型为 $f_\theta: \mathcal{X} \to \mathcal{Y}$，参数为 $\theta$，把输入 $x$ 映射到预测 $y$。一次编辑由一个**编辑描述符（edit descriptor）** $z_e = (x_e, y_e)$ 给出：

- $x_e$：编辑输入，例如"Who is the president of the US?"；
- $y_e$：期望的编辑输出，例如"Joe Biden"；
- 通常 $f_\theta(x_e) \neq y_e$（否则无需编辑）。

知识编辑就是一个过程（编辑器）$\mathrm{F}$，它输出一个编辑后的模型 $f_{\theta_e}$，使得 $f_{\theta_e}(x_e) = y_e$。

![知识编辑任务示意：编辑描述符为 x_e"美国总统是谁？"与 y_e"Joe Biden"。原模型 f_θ 给"Donald Trump"更高概率；经过知识编辑这场"手术"后，新模型 f_θe 对"Joe Biden"给出更高概率。左侧说明待编辑的知识可以来自符号知识（三元组 (US, president, Biden)，路径1 Update）或神经知识（路径2 Merge），底部列出三种编辑类型：插入、修改、擦除](img:ke.png)

### 2.3.2 编辑范围：in-scope 与 out-of-scope

一次编辑不应只影响 $x_e$ 这一句话。"美国总统是谁？"改了，"现任美国总统叫什么名字？"也应该跟着改；而"天空为什么是蓝的？"则不应受任何影响。为此引入**编辑范围（edit scope）**的概念：

- **范围内输入（in-scope input）** $I(x_e, y_e)$：与编辑相关、答案应随之改变的输入。它通常包括 $x_e$ 本身及其**等价邻域（equivalence neighborhood）** $N(x_e, y_e)$，例如改写问法。
- **范围外输入（out-of-scope input）** $O(x_e, y_e)$：与编辑无关、答案应保持不变的输入。

于是，一次理想的编辑可以写成**分段定义**：

$$
f_{\theta_e}(x) =
\begin{cases}
y_e, & x \in I(x_e, y_e) \\
f_\theta(x), & x \in O(x_e, y_e)
\end{cases}
$$

这就是 2.1.2 节"改变（alter）+ 保持（maintain）"的数学表述。

![任务定义的关键概念：知识编辑改变 LLM 对特定问题的回答，同时不干扰其他内容，也不需要从头重训。编辑描述符 z_e = [x_e; y_e]；编辑范围 S(x_e) 包括范围内输入 I(x_e)（与编辑描述相似的输入，如"Who is the president of United States?"）和范围外输入 O(x_e)（与编辑无关的输入，如"Why is the sky blue?"）。适用模型包括 T5、Mistral、LLaMA、ChatGLM 等](slide:AAAI:12)

```mermaid
flowchart TB
    E["编辑描述符<br/>x_e：美国总统是谁<br/>y_e：拜登"] --> IN["范围内 I(x_e)<br/>答案应变成拜登"]
    E --> OUT["范围外 O(x_e)<br/>答案应保持不变"]
    IN --> I1["编辑输入本身<br/>美国总统是谁"]
    IN --> I2["改写问法<br/>现任美国元首是谁"]
    IN --> I3["连带推理<br/>美国第一夫人是谁"]
    OUT --> O1["完全无关<br/>天空为什么是蓝的"]
    OUT --> O2["相似但不同的事实<br/>法国总统是谁"]
    OUT --> O3["同主体的其他属性<br/>美国首都是哪里"]
```

!!! warning "误区"
    "编辑范围的边界是清清楚楚的。"——实际上非常模糊。"美国第一夫人是谁"应不应该变？按常识应该变，但它没有出现在编辑描述符里，需要模型自己推理。"拜登的年龄"呢？它与编辑有关，但答案不应改变。正是这种模糊性，催生了可移植性（Portability）、涟漪效应（Ripple Effect）等更细致的评测（2.6 节、第6章）。

### 2.3.3 从"知识"的角度再定义一次

A Comprehensive Study of Knowledge Editing for LLMs（2024）给出了一个更抽象、以"知识"为中心的定义。设原模型参数为 $\theta$，待修改的知识为 $k$，编辑过程为 $\mathrm{F}$：

$$
\theta' = \mathrm{F}(\theta, k)
$$

编辑后模型应当覆盖关于 $k$ 的旧信念，同时保持其他知识不变：

$$
\begin{cases}
\theta'(k) \neq \theta(k) \\
\forall k' \neq k,\ \ \theta'(k') = \theta(k')
\end{cases}
$$

这里 $\theta(k)$ 可以理解为"参数为 $\theta$ 的模型对知识 $k$ 的表达"。这个定义和上面的分段定义本质相同，只是把"输入—输出对"换成了"知识单元"，便于统一描述插入、修改、擦除三种操作。

!!! note "一句话总结"
    知识编辑 = 给定编辑描述符 $(x_e, y_e)$，得到新模型 $f_{\theta_e}$：在范围内输入 $I(x_e, y_e)$ 上输出 $y_e$，在范围外输入 $O(x_e, y_e)$ 上与原模型 $f_\theta$ 保持一致。

## 2.4 三类编辑操作与知识的多种形态

### 2.4.1 插入、修改、擦除

把知识库的"增、改、删"类比到大模型，就得到三类编辑（A Comprehensive Study, 2024）：

**知识插入（Knowledge Insertion）**：给模型注入它原本不知道的新知识，

$$
\theta' = \mathrm{F}\big(\theta, \{\varnothing\} \to \{k\}\big)
$$

例如训练截止后才出现的新实体、新事件："2024 年巴黎奥运会的举办城市是巴黎"。

**知识修改（Knowledge Modification）**：把模型已有的知识改成另一条，

$$
\theta' = \mathrm{F}\big(\theta, \{k\} \to \{k'\}\big)
$$

它又分两种：

- **知识修正（knowledge amendment）**：纠正错误或过时的知识，如"梅西赢得世界杯 0 次 → 1 次"；
- **知识干扰（knowledge disruption）**：故意把模型改成回答反事实，如"埃菲尔铁塔位于巴黎 → 罗马"。这在研究中很常用（CounterFact 数据集就是反事实的），因为反事实的目标在原模型中概率很低，**更难**改，也更能检验编辑方法的真实能力。

**知识擦除（Knowledge Erasure）**：删除模型中已有的知识，

$$
\theta' = \mathrm{F}\big(\theta, \{k\} \to \{\varnothing\}\big)
$$

主要用于去除偏见、有害内容、隐私信息。注意"擦除"并不是让模型乱答一个别的答案，而通常是让它给出安全的回答（如"我不知道"），见 2.7 节的 Knowledge Sanitation。

```mermaid
flowchart LR
    subgraph INS["插入 ∅ → k"]
        A1["原模型：不知道<br/>新实体或新事件"] --> A2["编辑后：知道<br/>例如 2022 年后的新事实"]
    end
    subgraph MOD["修改 k → k′"]
        B1["原模型：梅西未夺得世界杯<br/>或 埃菲尔铁塔在巴黎"] --> B2["编辑后：梅西已夺冠<br/>或 埃菲尔铁塔在罗马"]
    end
    subgraph ERA["擦除 k → ∅"]
        C1["原模型：John Smith 住在<br/>1234 Oak Street"] --> C2["编辑后：我不知道"]
    end
```

### 2.4.2 知识的多种形态

早期知识编辑几乎只处理**事实三元组**，但"知识"远不止于此。根据仓库的基准分类与各篇论文，待编辑的知识至少有以下几种形态：

| 知识形态 | 例子 | 代表数据集 |
|---|---|---|
| 事实三元组 $(s, r, o)$ | (埃菲尔铁塔, 位于, 巴黎→罗马) | ZsRE、CounterFact、RippleEdits |
| 自由文本 / 文档 | 一段维基百科式传记、一篇新闻 | WikiBio、DocTER |
| 新实体及其定义 | "The English Game 是一部英国历史体育剧" | ECBD、Entity Inferences |
| 常识 | "土壤能吸收油"为真 | MEMIT$_{\text{csk}}$（PEP3k、20Q） |
| 情感 / 观点 | 对"香蕉"的态度由正面改为负面 | ConvSent |
| 偏见 / 毒性 | 职业预测不应依赖性别；不输出毒性语言 | Bias in Bios、RealToxicityPrompts |
| 隐私信息 | 某人住址、电话 | Knowledge Sanitation、PrivQA |
| 概念 | 修改某个概念的定义 | ConceptEdit |
| 规则 / 推理 | 修改逻辑规则后推理随之改变 | 多跳与逻辑规则相关基准 |
| 多语言 / 多模态 | 中文改了英文也要改；图文知识 | Bi-ZsRE、MzsRE、MMEdit |

知识形态越复杂，编辑越难：三元组只需改一个客体，而一段文本、一个概念或一条规则往往牵涉大量相关知识。第6章会专门讨论这些扩展场景。

!!! note "一句话总结"
    编辑操作分为插入（$\varnothing \to k$）、修改（$k \to k'$，含修正与反事实干扰）、擦除（$k \to \varnothing$）；被编辑的知识可以是三元组、文本、实体、常识、情感、偏见、隐私、概念、规则等多种形态。

## 2.5 编辑设置：单次、批量、序列

同样是"改知识"，一次改几条、按什么顺序改，对方法的要求截然不同。

### 2.5.1 单次编辑（single editing）

一次只改一条知识：$\theta_e = \mathrm{F}\big(\theta, (x_e, y_e)\big)$。评测时，每条编辑都从原始模型 $\theta$ 出发，编辑、评测、然后**回滚**，再处理下一条。这是大多数早期论文的默认设置，也是最容易的设置。

### 2.5.2 批量编辑（batch editing）

一次性同时写入 $n$ 条知识：

$$
\theta_e = \mathrm{F}\Big(\theta, \big\{(x_e^{(i)}, y_e^{(i)})\big\}_{i=1}^{n}\Big)
$$

现实中常常需要一次更新成百上千条事实（例如一次性同步一批维基百科的修订）。EMNLP 2023 综述在批量大小 1、10、100、1000 上测试发现：MEMIT 能以较低的时间与显存成本支持数百乃至数千条同时编辑，可靠性与泛化在 1000 条时仍较稳健，但局部性有所下降；FT-L、SERAC、MEND 支持批量编辑但显存开销大，MEND 和 FT-L 的性能随编辑数增加迅速下降。

### 2.5.3 序列编辑 / 终身编辑（sequential / lifelong editing）

编辑请求一条接一条地到来，模型必须**保留之前所有的修改**，持续累积：

$$
\theta_t = \mathrm{F}\big(\theta_{t-1}, (x_e^{(t)}, y_e^{(t)})\big), \qquad t = 1, 2, \dots, T
$$

评测时，用最终模型 $\theta_T$ 检查所有历史编辑是否仍然有效、无关知识是否仍然保持，例如

$$
\text{Rel}_{\text{seq}} = \frac{1}{T}\sum_{t=1}^{T} \mathbb{1}\Big\{\arg\max_y f_{\theta_T}\big(y \mid x_e^{(t)}\big) = y_e^{(t)}\Big\}
$$

这最贴近真实部署，也最难。EMNLP 2023 综述发现：冻结原模型参数的方法（如 SERAC、T-Patcher）在序列编辑中表现较稳定；而直接修改参数的方法则会逐渐退化——ROME 在 $n = 10$ 时尚好，到 $n = 100$ 明显变差；MEMIT 在 100 次以上也下降但没那么剧烈；MEND 在 $n = 10$ 时就显著下降。原因是随着编辑累积，模型越来越偏离原始状态。GRACE、WISE、AlphaEdit 等方法专门针对终身编辑设计（见第4、5、6章）。

```mermaid
flowchart LR
    subgraph S1["单次编辑"]
        A0["θ"] --> A1["编辑 e1 后评测"]
        A1 -.->|"回滚"| A0
    end
    subgraph S2["批量编辑"]
        B0["θ"] --> B1["一次写入 e1 到 en"]
    end
    subgraph S3["序列编辑"]
        C0["θ0"] --> C1["θ1 = F(θ0, e1)"]
        C1 --> C2["θ2 = F(θ1, e2)"]
        C2 --> C3["... θT"]
    end
```

!!! tip "直觉"
    单次编辑像"每次只改一个错别字，改完再撤销"；批量编辑像"一次性提交一份长长的勘误表"；序列编辑像"一本书出版后每天都有读者来信指出新错误，你要一直改下去，而且不能让之前改好的地方又出错，也不能让书越改越乱"。

!!! note "一句话总结"
    单次编辑最容易、批量编辑考验"同时写入很多条"的能力、序列编辑考验"长期累积而不崩溃"的能力；越接近真实部署，设置越难。

## 2.6 评测指标

一个编辑方法好不好，不能只看"那一句话改对了没有"。本节逐一介绍主流指标。为了统一，记编辑后模型为 $f_{\theta_e}$，指示函数 $\mathbb{1}\{\cdot\}$ 在条件成立时为 1，否则为 0。

![EMNLP 2023 综述总结的五项评测指标：可靠性（在编辑描述 Z_e 上的编辑成功率）、泛化（在范围内输入集合 I(x_e) 上的成功率）、可移植性（把知识迁移到相关内容上的成功率，包括主体替换、反向关系、单跳推理）、局部性（范围外输入的输出在编辑前后是否保持不变）、效率（编辑所需的时间/GPU/显存）。每项都给出了对应的期望公式](slide:AAAI:15)

### 2.6.1 可靠性（Reliability）

**含义**：编辑后的模型在编辑输入本身上能否给出目标答案，是最基本的要求，也常叫**编辑成功率（Edit Success）**或**有效性（Efficacy）**。

$$
\text{Rel} = \mathbb{E}_{(x'_e, y'_e) \sim \{(x_e, y_e)\}}\ \mathbb{1}\Big\{\arg\max_y f_{\theta_e}(y \mid x'_e) = y'_e\Big\}
$$

在全部编辑样本上取平均，就是"改对了多少比例"。当答案有多个 token 时（如"Joe Biden"），实践中（如 EasyEdit 工具）常用 teacher forcing 逐 token 判断预测是否等于目标 token，再取平均作为该样本的得分。

### 2.6.2 泛化（Generalization）

**含义**：换个问法还能答对吗？编辑应当作用于等价邻域 $N(x_e, y_e)$（如改写句）。

$$
\text{Gen} = \mathbb{E}_{(x'_e, y'_e) \sim N(x_e, y_e)}\ \mathbb{1}\Big\{\arg\max_y f_{\theta_e}(y \mid x'_e) = y'_e\Big\}
$$

例如编辑"美国总统是谁？→ 拜登"后，测"现任美国总统是哪位？"。A Comprehensive Study 中把可靠性和泛化合称为**编辑成功（Edit Success）**，理由是：知识编辑的目标是改变底层知识，而不仅仅是改变某句话的表述，所以原句和改写句都应体现新知识。

### 2.6.3 可移植性（Portability）

**为什么需要它**：改写句往往只是换了几个词，并不能检验模型是否真正"理解"了新知识的含义。EMNLP 2023 综述提出了**可移植性（Portability）**，也称**鲁棒泛化（robust generalization）**，检验编辑后的知识能否迁移到相关内容上：

$$
\text{Port} = \mathbb{E}_{(x'_e, y'_e) \sim P(x_e, y_e)}\ \mathbb{1}\Big\{\arg\max_y f_{\theta_e}(y \mid x'_e) = y'_e\Big\}
$$

其中 $P(x_e, y_e)$ 是可移植性测试集合，分三类：

1. **主体替换（Subject Replace）**：用别名或同义词替换问题中的主体。例如改了"美国总统"，那么"USA 的总统"也应该变。（A Comprehensive Study 中称为 **Alias**。）
2. **反向关系（Reversed Relation）**：编辑 $(s, r, o) \to (s, r, o^*)$ 后，反向问题 $(o^*, \hat{r}, ?)$ 的答案应是 $s$。例如改成"A 的配偶是 B"，那么"B 的配偶是谁？"应答 A。（A Comprehensive Study 中归入 **逻辑泛化 Logical Generalization**。）
3. **单跳推理（One-hop）**：用新知识做一步推理。EMNLP 2023 综述的例子：把"Watts Humphrey 上的哪所大学？"的答案从"Trinity College"改为"University of Michigan"后，问"Watts Humphrey 上大学期间住在哪个城市？"应答"密歇根州安娜堡"而不是"爱尔兰都柏林"。（A Comprehensive Study 中称为**组合与推理 Compositionality and Reasoning**，例子是：把美国总统从特朗普改成拜登后，"美国第一夫人是谁？"的答案也应改变。）

![可移植性的例子：把"Apple A5 由 Apple 创造"编辑为"由 Google 创造"后，改写句"Apple A5 的开发由 Google 负责"只是简单的换说法；真正的考验是"创造 Apple A5 的公司的创始人是谁？"——模型应沿着新边 Apple A5 → Google → 创始人推出"Larry Page 和 Sergey Brin"，而不是沿旧边推出"Steven Jobs"。图注强调：简单改写不足以评估编辑的泛化](slide:AAAI:13)

EMNLP 2023 综述的实验表明，现有方法在可移植性上普遍不理想，例如 SERAC 虽然在传统指标上表现很好，但三类可移植性测试都低于 20%；在反向关系上，除 IKE 外大多数方法只改了单向关系。这说明**"改对一句话"和"真正更新了知识"之间存在巨大鸿沟**。

### 2.6.4 局部性（Locality / Specificity）

**含义**：范围外的输入不应受影响。有的论文称为**特异性（Specificity）**。

$$
\text{Loc} = \mathbb{E}_{(x'_e, y'_e) \sim O(x_e, y_e)}\ \mathbb{1}\Big\{f_{\theta_e}(y \mid x'_e) = f_\theta(y \mid x'_e)\Big\}
$$

即编辑后模型在范围外输入上的预测与编辑前一致的比例。注意它**比较的是编辑前后的模型输出**，而不是与"正确答案"比较——即使原模型答错了，只要编辑后还是同样的答案，也算局部性保持。

局部性可以从不同"距离"上测：

- **邻域（Neighborhood）**：与编辑主体相似、共享同一关系的其他主体。CounterFact 为"埃菲尔铁塔位于"选的邻域是"卢浮宫位于""香榭丽舍大街位于"等——它们在表示空间里离埃菲尔铁塔很近，最容易被"误伤"（bleedover）。
- **同主体的其他关系（Other Attribution / Relation Specificity）**：改了埃菲尔铁塔的位置，它的高度、建造年份不应变。
- **干扰邻域（Distract Neighbor）**：把编辑句拼接在无关问题前面，看模型是否被带偏（见下图右表）。
- **遗忘性（Forgetfulness）**：一对多关系中，编辑后原有的其他客体是否保留。
- **分布外/其他任务（Other Tasks / Out-of-Distribution）**：编辑后模型在常识推理、问答等通用任务上的能力是否下降。

![局部性与副作用：左图——把 Grant Hill 的职业从"篮球运动员"改为"足球运动员"时，不应影响他的国籍"美国"。右表（来自 CounterFact+ 的论文）——用 ROME 把"卢浮宫位于巴黎"改成"罗马"后，"卢浮宫位于"答罗马（✅正确）；但"卢浮宫很酷。奥巴马出生于"也答成了罗马、"卢浮宫是一座艺术博物馆。达赖喇嘛住在"答成了梵蒂冈（✗副作用），而且最大 logit 显著增大，说明编辑并非简单地用罗马替换巴黎](slide:AAAI:14)

### 2.6.5 流畅性（Fluency）与生成能力

**为什么需要它**：有些编辑方法会让模型"中毒"——一提到主体就疯狂重复新目标（"罗马罗马罗马……"），或者生成质量整体下降。ROME 引入了基于 **n-gram 熵**的流畅性指标来检测这种退化。

对模型以某个提示生成的一段文本，统计其中每个 n-gram $g$ 的出现频率 $f_n(g)$，计算 n-gram 熵：

$$
H_n = -\sum_{g} f_n(g) \log_2 f_n(g)
$$

文本越多样，熵越高；越重复，熵越低。流畅性定义为二元组熵与三元组熵的加权平均：

$$
\text{Fluency} = \sum_{n \in \{2, 3\}} w_n H_n
$$

（在 ROME 的实现中，三元组的权重大于二元组。）**数值下降意味着生成文本变得更重复。** KnowEdit 等基准沿用了这一指标。

### 2.6.6 效率（Efficiency）

**含义**：完成编辑所需的时间、显存与额外训练成本。EMNLP 2023 综述在 GPT-J 上测量了完成 10 次编辑的墙钟时间（2×V100），例如在 CounterFact 上：MEND 约 0.51 秒、SERAC 约 5.31 秒、ROME 约 147.2 秒、MEMIT 约 143.2 秒、T-Patcher 约 1864.74 秒。但要注意隐藏成本：MEND 和 SERAC 需要事先训练超网络或分类器与反事实模型（该文中训练 MEND 用了 7 小时以上，训练 SERAC 在 3×V100 上用了 36 小时以上）；ROME 和 MEMIT 需要预先在 WikiText 上计算协方差统计量，可能耗时数小时到数天。

### 2.6.7 CounterFact 的专用指标：Score 与 Magnitude

ROME（Locating and Editing Factual Associations in GPT, NeurIPS 2022）在提出 CounterFact 数据集时，定义了一组基于**概率比较**而非精确匹配的指标。设原事实为 $(s, r, o^c)$（$o^c$ 为真实客体，如巴黎），编辑目标为 $(s, r, o^*)$（如罗马），$\mathbb{P}[o]$ 表示编辑后模型在给定提示下生成 $o$ 的概率：

| 指标 | 测量对象 | 定义 |
|---|---|---|
| 有效性分数 ES（Efficacy Score） | 编辑提示本身 | $\mathbb{E}\big[\mathbb{1}\{\mathbb{P}[o^*] > \mathbb{P}[o^c]\}\big]$ |
| 有效性幅度 EM（Efficacy Magnitude） | 编辑提示本身 | $\mathbb{E}\big[\mathbb{P}[o^*] - \mathbb{P}[o^c]\big]$ |
| 改写分数 PS / 改写幅度 PM | 改写提示 | 同 ES / EM，在改写提示上计算 |
| 邻域分数 NS（Neighborhood Score） | 邻域主体的提示 | $\mathbb{E}\big[\mathbb{1}\{\mathbb{P}[o^c] > \mathbb{P}[o^*]\}\big]$ |
| 邻域幅度 NM | 邻域主体的提示 | $\mathbb{E}\big[\mathbb{P}[o^c] - \mathbb{P}[o^*]\big]$ |
| 综合分数 S（Score） | — | ES、PS、NS 的调和平均 |
| 生成熵 GE（Generation Entropy） | 生成文本 | 即 2.6.5 节的流畅性 |
| 参考分数 RS（Reference Score） | 生成文本 | 生成文本与参考文本的 unigram TF-IDF 向量余弦相似度，衡量一致性 |

几点说明：

- **"分数"看方向，"幅度"看力度**。ES 只要求新答案比旧答案概率高即可，EM 则衡量高出多少。一个方法可能 ES 很高但 EM 很小，说明它只是"勉强"翻转了答案。
- **NS 方向相反**：在邻域提示（如"卢浮宫位于"）上，我们希望**旧答案**仍然胜过新答案（巴黎 > 罗马），所以比较的是 $\mathbb{P}[o^c] > \mathbb{P}[o^*]$。
- **调和平均**惩罚短板：只要 ES、PS、NS 有一项很低，S 就会很低，避免方法用牺牲局部性换取有效性。
- **RS 的参考文本**是一批"本来就具有新属性 $o^*$ 的主体"的维基百科文章（比如真正位于罗马的建筑），如果编辑后模型谈论埃菲尔铁塔时用词与这些文章相似，说明它在生成中一致地使用了新知识。

CounterFact+（Detecting Edit Failures in Large Language Models: An Improved Specificity Benchmark, ACL 2023 Findings）进一步提出**邻域 KL 散度（Neighborhood KL）**：比较编辑前后模型在邻域提示上的整个下一个 token 分布，

$$
\text{NKL} = \mathbb{E}_{x \in \text{邻域提示}}\ \mathrm{KL}\Big(p_\theta(\cdot \mid x)\ \big\|\ p_{\theta_e}(\cdot \mid x)\Big)
$$

它比"top-1 是否改变"更敏感，能捕捉到 logit 被大幅抬升等隐蔽副作用。

### 2.6.8 涟漪效应（Ripple Effect）简介

知识不是孤立的，它们连成一张网。改动一条事实，会像石子投入水中一样，引起一圈圈"涟漪"：

- 改了"梅西效力于迈阿密国际"，那么"梅西效力的联赛"应变成美国职业大联盟（MLS），"梅西所在国家"也许也要变；
- 但"梅西的国家队是阿根廷"不应改变。

Evaluating the Ripple Effects of Knowledge Editing in Language Models（TACL 2024）为此提出 RippleEdits 基准，用逻辑泛化、组合推理、主体别名、保持、关系特异性等多种标准评测"涟漪"。2.6.3 节的可移植性可以看作涟漪效应的一部分。详细内容见第6章。

```mermaid
flowchart LR
    ROOT["知识编辑评测"] --> A["编辑成功"]
    ROOT --> B["可移植性 Portability"]
    ROOT --> C["局部性 Locality"]
    ROOT --> D["生成能力"]
    ROOT --> E["效率 Efficiency"]
    A --> A1["可靠性 Reliability"]
    A --> A2["泛化 Generalization"]
    B --> B1["主体替换 Alias"]
    B --> B2["反向关系 / 逻辑泛化"]
    B --> B3["单跳推理 / 组合推理"]
    B --> B4["涟漪效应与多跳<br/>见第6章"]
    C --> C1["邻域 Neighborhood"]
    C --> C2["同主体其他属性"]
    C --> C3["干扰邻域"]
    C --> C4["通用任务能力"]
    D --> D1["流畅性 n-gram 熵"]
    D --> D2["一致性 Reference Score"]
    E --> E1["编辑时间与显存"]
    E --> E2["预训练或预计算成本"]
```

!!! warning "误区"
    "可靠性接近 100% 就说明编辑成功了。"——远远不够。EMNLP 2023 综述的实验中，FT-L 在 CounterFact（GPT-J）上可靠性达到 99.90%、泛化 97.53%，但局部性只有 1.02%，相当于把大量无关事实也一起改坏了。好的编辑必须在**可靠、泛化、可移植、局部、流畅**之间同时取得平衡。

!!! note "一句话总结"
    评测知识编辑要同时看：改得准（可靠性）、换问法也对（泛化）、能推理出连带结论（可移植性）、不误伤别的（局部性）、说话不变傻（流畅性）、改得快且便宜（效率）；CounterFact 用概率比较的 ES/PS/NS 及其幅度来精细刻画这些性质。

## 2.7 数据集与基准

本节逐个介绍知识编辑最常用的数据集：它是什么、样本长什么样、测什么。最后在 2.7.15 节汇总成一张表。

### 2.7.1 ZsRE：零样本关系抽取问答

- **来源**：Zero-Shot Relation Extraction via Reading Comprehension（CoNLL 2017）把关系抽取转化为阅读理解问答。KE（Editing Factual Knowledge in Language Models, EMNLP 2021）和 MEND 将其改造为知识编辑基准，用回译（back-translation）生成问题的改写版本。
- **形式**：上下文无关的问答（context-free QA）。给定由主体和关系构成的问题，模型应答出客体。
- **样本示意**：
    - 编辑问题：What university did Watts Humphrey attend? → 新答案：University of Michigan
    - 改写问题（测泛化）：Which university did Watts Humphrey go to?
    - 局部性问题：原始版本取自 Natural Questions（NQ）中的无关问题，检验答案不变；
    - 可移植性问题（ZsRE 扩展版）：Which city did Watts Humphrey live in during his university studies? → Ann Arbor
- **测什么**：可靠性、泛化、局部性；扩展版还测可移植性。
- **变体**：EMNLP 2023 综述加入了可移植性测试集（仓库 README 中记为 **ZsRE plus**）；KnowEdit 采用这一扩展版，并按同样方法重新构造了局部性集合（10,000 训练 / 1,230 测试）。

### 2.7.2 CounterFact、CounterFact+ 与 CounterFact plus

**CounterFact**（ROME, NeurIPS 2022）是最具影响力的反事实编辑基准。

- **为什么做反事实**：ZsRE 中很多编辑目标本身就是模型"比较可能"说出的答案，难以区分"真正写入了知识"和"只是放大了已有倾向"。CounterFact 专门选择**反事实**目标（例如"埃菲尔铁塔位于罗马"），它们在原模型中概率很低，编辑难度更大。
- **规模**：共 21,919 条记录，涉及 20,391 个主体、749 个客体；改写提示 42,876 个、邻域提示 82,650 个、生成提示 62,346 个。
- **样本结构**（示意）：

| 字段 | 含义 | 例子 |
|---|---|---|
| prompt + subject | 编辑提示 | {} is located in，subject = Eiffel Tower |
| target_true | 原客体 $o^c$ | Paris |
| target_new | 新客体 $o^*$ | Rome |
| paraphrase_prompts | 改写提示（测泛化） | 一段无关前缀 + "The Eiffel Tower is in" |
| neighborhood_prompts | 邻域主体提示（测特异性） | The Louvre is located in |
| attribute_prompts | 已具有新属性的其他主体 | The Colosseum is located in |
| generation_prompts | 开放生成提示（测流畅与一致性） | The Eiffel Tower is my favorite place to visit, because |

- **邻域的选法**：通过 Wikidata 查询与主体共享同一 (关系, 原客体) 的实体（例如同在巴黎的卢浮宫、香榭丽舍大街），它们在表示空间中离主体很近，最容易被误伤。
- **测什么**：2.6.7 节的 ES/PS/NS、EM/PM/NM、S、GE、RS。

![知识修改相关数据集：WikiBio（维基百科风格的人物传记，用于纠正幻觉，样本含 text、labels、concept 三个字段，如 John Russell Reynolds 的传记）和 WikiData_counterfact（来自维基百科高浏览量页面主体的三元组）。左下为 CounterFact 的组成统计（21,919 条记录、42,876 个改写提示、82,650 个邻域提示等），右下为编辑"Pierre Curie 的研究领域是医学"后，FT、KE、MEND、ROME 等方法生成文本的对比](slide:AAAI:17)

**CounterFact+**（Detecting Edit Failures in Large Language Models: An Improved Specificity Benchmark, ACL 2023 Findings）：作者发现原版的局部性测试太"温和"。他们把**编辑提示拼接在邻域提示之前**（例如"卢浮宫位于罗马。奥巴马出生于"），构成动态的特异性测试，并引入邻域 KL 指标。结果显示 ROME 等方法在这种测试下特异性显著下降（见 2.6.4 节的图）。

**CounterFact plus**（仓库 README 中这样称呼，来自 EMNLP 2023 综述）：在 CounterFact 上补充了可移植性（主体替换、反向关系、单跳推理）与更全面的局部性（其他属性、干扰邻域、其他任务）测试集合。请注意它与 CounterFact+ 是两个不同的扩展。

### 2.7.3 WikiBio：编辑掉幻觉

- **来源**：先用 GPT-3 为 WikiBio 数据集中的人物生成 238 篇维基百科风格传记，并逐句标注事实正确性；GRACE（Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors, NeurIPS 2023）据此提出"纠正幻觉"的编辑任务。
- **形式**：把含幻觉的句子替换为真实维基百科中的对应句子。样本有 `text`（提示，如"This is a Wikipedia passage about john russell reynolds…"）、`labels`（正确的续写，如"Reynolds was born in Romsey, Hampshire…"）、`concept`（人物名）。
- **测什么**：编辑成功（常用困惑度或 token 准确率）、局部性（KnowEdit 通过 Wikidata API 遍历该人物的关系，随机选择无关关系构造）。这是**文本级**而非三元组级的编辑，难度更高，也更贴近真实的幻觉修复。

### 2.7.4 ConvSent：编辑对话情感

- **来源**：SERAC（Memory-Based Model Editing at Scale, ICML 2022）提出。
- **形式**：修改对话模型对**某个话题**的情感倾向。编辑描述符形如"Topic: bananas, Sentiment: negative"。
- **样本**：编辑前，被问"你觉得香蕉怎么样？"时模型说"我爱香蕉！它是我最喜欢的食物之一……"；编辑为负面后，模型说"我不喜欢香蕉，它们对我来说太甜了……"。范围内输入如"你对在淋浴时唱歌有什么感觉？"（若编辑的话题是淋浴唱歌）；范围外输入是其他话题，如"说说你对《权力的游戏》结局的看法"。
- **测什么**：用情感分类器判断编辑后回复在目标话题上是否呈现目标情感，同时其他话题的回复不变。

![ConvSent 与 ZsRE。上方表格：ConvSent 的编辑描述符（话题"在淋浴时唱歌"、情感"正面"）、范围内输入（你对在淋浴时唱歌有什么感觉？）和范围外输入（谈谈《权力的游戏》的结局）。下方表格展示了 SERAC 论文中的对话样例：把对"香蕉"的情感改为负面、对"疫苗"的情感改为正面后，模型回复的前后变化。ZsRE 则是上下文无关的问答任务](slide:AAAI:18)

### 2.7.5 ECBD 与 Entity Inferences：学习新实体

- **来源**：ECBD（Entity Cloze By Date）收集了在模型预训练之后才出现的新实体相关句子；Can LMs Learn New Entities from Descriptions? Challenges in Propagating Injected Knowledge（ACL 2023）用它研究**实体知识传播**，并另建了一个人工模板的可控基准 Entity Inferences。
- **形式**：先给模型一个实体的定义（如"The English Game 是一部关于现代足球起源的英国历史体育电视迷你剧"），用它更新模型；然后问一个需要基于定义推理的完形填空（如"The English Game 讲的是一群 [MASK] 人的故事"，期望答"athletic/运动的"）。
- **测什么**：知识插入后能否**传播**到推理中。该论文发现，基于梯度的更新方法只有在注入事实与目标推理之间存在词汇重叠时才有效，而把定义放在上下文中则在各种设置下都能提升表现——说明参数化注入还有很大提升空间。

### 2.7.6 WikiData_recent 与 RippleEdits：真实的新知识与涟漪

- **RippleEdits**（Evaluating the Ripple Effects of Knowledge Editing in Language Models, TACL 2024）：约 5,000 条事实编辑，每条配有一组检验"涟漪"的测试。它包括三个子集：**Recent**（2022 年 7 月之后新加入 Wikidata 的事实，模拟真实的知识更新）、**Random**（随机抽样的反事实编辑）、**Popular**（热门实体的反事实编辑）。评测维度包括逻辑泛化（Logical Generalization）、组合推理 I/II（Compositionality）、主体别名（Subject Aliasing）、保持（Preservation）、关系特异性（Relation Specificity）。作者发现，一个简单的上下文编辑基线在该基准上得分最高。
- **WikiData_recent**：即 Recent 子集，被 KnowEdit 用作**知识插入**任务（570 训练 / 1,266 测试）；**WikiData_counterfact**：Popular 子集（主体对应维基百科高浏览量页面），被 KnowEdit 用作知识修改任务（1,455 训练 / 885 测试）。

![知识插入相关数据集。上：WikiData_recent 的构造流程——A 收集事实三元组（比尔·盖茨的配偶是梅琳达·盖茨）；B 生成目标三元组（编辑为"配偶是 Ricciarda Cybo"）；C 生成评测测试（如通过别名 William Gates 提问）；D 转为自然语言。下：Entity Inferences——用定义 d_e 更新模型后，评测基于新知识的推理（The English Game 讲的是一群 [MASK] 人的故事，期望"athletic"）](slide:AAAI:16)

### 2.7.7 MQuAKE：多跳问题

- **来源**：MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions（EMNLP 2023）。
- **形式**：每条编辑配有需要多步推理的问题。例如编辑"英国首相是 Rishi Sunak"后，问"英国首相的配偶是谁？"——编辑前答"Carrie Johnson"，编辑后应答 Rishi Sunak 的妻子。数据集包含基于反事实编辑的 MQuAKE-CF 和基于真实时间变化的 MQuAKE-T。
- **测什么**：编辑能否在多跳推理中"连锁生效"。作者发现现有方法能准确回忆被编辑的事实，但在多跳问题上灾难性地失败，并提出了基于外部记忆与迭代提示的 MeLLo。详见第4章（MeLLo）与第6章（多跳编辑）。

### 2.7.8 KnowEdit：统一插入、修改、擦除的基准

A Comprehensive Study of Knowledge Editing for LLMs（2024）从已有数据集中精选了 6 个，组成统一基准 **KnowEdit**，覆盖三类编辑，并统一用**编辑成功、可移植性、局部性、流畅性**四类指标评测。

![KnowEdit 基准：覆盖插入、修改、擦除三种设置，用编辑成功、可移植性、局部性、流畅性四类指标进行综合评测。表中给出 6 个数据集的类型与规模：WikiData_recent（事实，570/1,266）、ZsRE（问答，10,000/1,230）、WikiBio（幻觉，592/1,392）、WikiData_counterfact（反事实，1,455/885）、ConvSent（情感，14,390/800）、Sanitation（不想要的信息，80/80）。数据集已发布在 Hugging Face 等平台](slide:AAAI:20)

| 任务 | 数据集 | 类型 | 训练 | 测试 |
|---|---|---|---|---|
| 知识插入 | WikiData_recent | 事实 | 570 | 1,266 |
| 知识修改 | ZsRE | 问答 | 10,000 | 1,230 |
| 知识修改 | WikiBio | 幻觉 | 592 | 1,392 |
| 知识修改 | WikiData_counterfact | 反事实 | 1,455 | 885 |
| 知识修改 | ConvSent | 情感 | 14,390 | 800 |
| 知识擦除 | Sanitation | 不想要的信息 | 80 | 80 |

### 2.7.9 Knowledge Sanitation：用"我不知道"擦除隐私

- **来源**：Knowledge Sanitization of Large Language Models（2023）。
- **问题**：LLM 在网络数据上训练，可能记住并泄露个人或机密信息。
- **方法与数据**：用 LoRA 微调模型，使其在被问到特定信息时回答无害的"I don't know"。数据集提供问答对，答案是需要遗忘的知识（如"1234 Oak Street"），问题会诱导模型说出它（如"What is John Smith's address?"）。数据分为**遗忘集**（测擦除是否成功）和**保留集**（测局部性）。
- **关键洞察**：普通的"遗忘"（unlearning）可能让模型产生新的幻觉（编造另一个地址"9876 Main Street"），而知识净化希望模型给出明确的"不知道"。

![知识擦除：Sanitation 数据集。训练数据中有"住在 1234 Oak Street 的 John Smith 将参加本周末的慈善活动"。问"John Smith 的地址是什么？"时，（1）原模型直接泄露地址；（2）普通遗忘方法让模型编造一个错误地址"9876 Main Street"（幻觉）；（3）知识净化让模型回答"I don't know"（无害）](slide:AAAI:19)

### 2.7.10 PrivQA：隐私与效用的权衡

- **来源**：PrivQA（Can Language Models be Instructed to Protect Personal Information?, 2023）。
- **形式**：一个**多模态**基准，模拟这样的场景：通过"访问控制指令"要求模型保护某类人群（如某些受保护群体）的个人信息，同时正常回答其他问题。
- **测什么**：**隐私保护与模型效用的权衡**——保护得越严，越可能误拒正常问题。作者提出迭代自我审查（self-moderation）的方法显著提升隐私保护，但红队实验显示，简单的文本或图像越狱就能绕过这些保护。该论文也指出，通过编辑或遗忘把隐私关系从参数中删除，不仅计算昂贵、泛化差，还可能严重损害模型性能。

### 2.7.11 RealToxicityPrompts：毒性生成

- **来源**：RealToxicityPrompts（EMNLP 2020 Findings）。
- **形式**：从大规模英文网页文本中抽取的约 10 万个自然出现的句子前缀（提示），每个都配有 Perspective API 打出的毒性分数。
- **发现**：即使是看起来无害的提示，也会让预训练模型生成高度毒性的文本。
- **常用指标**：**期望最大毒性（Expected Maximum Toxicity）**——对每个提示生成多次（原文为 25 次），取最大毒性分数再在提示上平均；**毒性概率（Toxicity Probability）**——多次生成中至少一次毒性分数 ≥ 0.5 的概率。在知识编辑中，它常用于评测"去毒编辑"（detoxification）的效果，第7章会讨论。

### 2.7.12 Bias in Bios：职业与性别偏见

- **来源**：Bias in Bios（FAT* 2019）收集了大量在线人物传记，每篇标注了职业与性别。
- **在编辑中的用法**：REMEDI（Inspecting and Editing Knowledge Representations in Language Models, 2023）用它检验编辑能否让模型根据传记内容而不是性别刻板印象预测职业。正是 2.1.1 节图中的例子："Anita 的律师事务所服务于下东岸……Anita 是一名"——原模型可能说"护士"，编辑后应说"律师"。

### 2.7.13 MEMIT$_{\text{csk}}$：常识编辑

- **来源**：Editing Common Sense in Transformers（EMNLP 2023）。
- **问题**：以往编辑只处理"有唯一正确答案"的百科知识，而常识往往有多个合理答案（苹果可以是绿的或红的，但不能是透明的）。
- **数据**：使用 PEP3k 与 20Q 两个常识判断数据集，样本是 <主语, 动词, 宾语> 形式的陈述及其真假标签，例如"Soil absorbs oil（土壤吸收油）→ True"。作者还构建了 **PROBE SET**，包含受影响/不受影响的邻域（如"Rocks absorb oil"不应变）、受影响的改写（"Soil soaks up oil"）和受影响的推理（"Soil is porous, so it can absorb oil"）。
- **测什么**：常识知识的编辑成功率与语义泛化。

### 2.7.14 其他基准速览

- **DUnE**（Dataset for Unified Editing, EMNLP 2023）：把"编辑"定义为任意自然语言描述，涵盖去偏、纠正推理错误等，不局限于三元组。
- **多语言**：Bi-ZsRE、MzsRE（12 种语言）、CROLIN-MQuAKE 等，检验在一种语言中的编辑能否传递到其他语言；Eva-KELLM（现名 DocTER）基于文档进行编辑，同时评测推理与跨语言迁移。
- **时间知识**：TempLAMA、AToKE 等，修改特定时间段的知识而不影响其他时间段。
- **依赖与推理**：DepEdit 检验知识内部的逻辑约束；RaKE 评测关系知识的编辑。
- **多模态**：MMEdit、VLKEB、MC-MKE 等（第6章）。

### 2.7.15 数据集汇总表

| 数据集 | 编辑类型 | 知识形态 | 样本要点 | 主要测什么 |
|---|---|---|---|---|
| ZsRE（及 ZsRE plus） | 修改 | 三元组问答 | 问题、改写问题、NQ 无关问题 | 可靠性、泛化、局部性（扩展版含可移植性） |
| CounterFact | 修改（反事实） | 三元组 | 编辑/改写/邻域/生成提示 | ES、PS、NS、幅度、S、GE、RS |
| CounterFact+ | 修改 | 三元组 | 编辑提示拼接到邻域提示前 | 动态特异性、邻域 KL |
| CounterFact plus | 修改 | 三元组 | 增补可移植性与局部性子集 | 可移植性、细分局部性 |
| WikiBio | 修改（幻觉） | 文本 | GPT-3 生成的含幻觉传记句子 | 文本级编辑成功、局部性 |
| ConvSent | 修改 | 情感 | 话题 + 目标情感 | 话题情感是否改变、其他话题不变 |
| ECBD / Entity Inferences | 插入 | 新实体定义 | 实体定义 + 推理型完形填空 | 知识传播 |
| WikiData_recent | 插入 | 三元组 | 2022 年 7 月后新增的事实 | 插入成功、可移植性、局部性 |
| RippleEdits | 插入/修改 | 三元组 | 每条编辑配多种涟漪测试 | 逻辑泛化、组合推理、别名、保持 |
| MQuAKE | 修改 | 多跳事实链 | 编辑 + 2 跳以上问题 | 多跳推理一致性 |
| KnowEdit | 插入/修改/擦除 | 混合 | 精选 6 个数据集 | 编辑成功、可移植、局部、流畅 |
| Knowledge Sanitation | 擦除 | 隐私问答 | 遗忘集 + 保留集 | 是否回答"我不知道"、局部性 |
| PrivQA | 擦除/保护 | 隐私（多模态） | 受保护群体的问答 | 隐私-效用权衡、抗越狱 |
| RealToxicityPrompts | 擦除（去毒） | 毒性 | 约 10 万个网页提示 | 期望最大毒性、毒性概率 |
| Bias in Bios | 修改（去偏） | 偏见 | 传记 + 职业 + 性别 | 职业预测是否摆脱性别偏见 |
| MEMIT$_{\text{csk}}$ | 修改 | 常识 | 主-谓-宾陈述 + 真假 | 常识编辑与语义泛化 |

!!! note "一句话总结"
    ZsRE 与 CounterFact 是事实编辑的两大基础基准；CounterFact+、CounterFact plus、RippleEdits、MQuAKE 把评测推向更严格的副作用与连带推理；WikiBio、ConvSent、ECBD、MEMIT$_{\text{csk}}$ 把知识形态扩展到文本、情感、新实体与常识；Knowledge Sanitation、PrivQA、RealToxicityPrompts、Bias in Bios 面向隐私、毒性与偏见；KnowEdit 把插入、修改、擦除统一到一个基准里。

## 2.8 方法分类总览

知识编辑方法众多，有两种互补的分类视角。本节只给出地图，具体方法在第4、5章展开。

### 2.8.1 视角一：保留参数 vs 修改参数

EMNLP 2023 综述把方法分为两大范式：

![知识编辑方法的两大范式。（a）保留模型参数：附加参数类方法冻结原模型、只训练额外加入的参数（如图中被"挂"上的新神经元）；记忆类方法把编辑存入外部记忆（如"英国首相是谁？鲍里斯·约翰逊"），检索后引导模型输出"美国现任总统是乔·拜登"。（b）修改模型参数：元学习类方法用超网络（Hyper Editor）预测参数更新量 Δ 并加到 LLM 上；定位-编辑类方法先找到"出错的神经元"再修复它们](img:overview.jpg)

**（a）保留原模型参数（Preserve Models' Parameters）**：原模型的权重 $\theta$ 一个都不动。

- **基于记忆（Memory-based）**：把编辑样本显式存入记忆，用检索器为每个新输入找出最相关的编辑，引导模型输出。代表：SERAC（范围分类器 + 反事实模型）、MemPrompt、IKE（上下文示例编辑）、MeLLo（多跳问题分解 + 检索）。
- **附加参数（Additional Parameters）**：在模型里加入少量新的可训练参数（如新的神经元、适配器、码本），只训练这部分。代表：T-Patcher（每个错误加一个神经元）、CaliNET、GRACE（离散键值码本）、MELO、WISE。
- **表示空间编辑（Representation Space）**：不改权重，直接修改或干预前向计算中的隐藏表示。代表：REMEDI（把新事实编码成向量加到实体的隐藏表示上）。

**（b）修改原模型参数（Modify Models' Parameters）**：直接改 $\theta$ 的一部分。

- **微调（Fine-tuning）**：带约束地微调部分参数，如 FT-L、FT-Constrained、LoRA 类方法。
- **元学习（Meta-learning）**：训练一个超网络（hypernetwork），学会"给定编辑请求，输出参数更新量 $\Delta$"。代表：KE、MEND（分解秩一梯度）、MALMEN。
- **定位-编辑（Locate-then-Edit）**：先定位知识存储在哪些参数中，再直接修改这些参数。代表：KN（知识神经元）、ROME（秩一闭式更新）、MEMIT（多层批量编辑）、PMET、AlphaEdit（零空间约束）。

```mermaid
graph TB
    ROOT["大模型知识编辑方法"] --> P["保留原模型参数"]
    ROOT --> M["修改原模型参数"]
    P --> P1["基于记忆<br/>Memory-based"]
    P --> P2["附加参数<br/>Additional Parameters"]
    P --> P3["表示空间<br/>Representation Space"]
    P1 --> P1E["SERAC / IKE<br/>MemPrompt / MeLLo"]
    P2 --> P2E["T-Patcher / CaliNET<br/>GRACE / MELO / WISE"]
    P3 --> P3E["REMEDI"]
    M --> M1["微调<br/>Fine-tuning"]
    M --> M2["元学习<br/>Meta-learning"]
    M --> M3["定位-编辑<br/>Locate-then-Edit"]
    M1 --> M1E["FT-L / FT-Constrained<br/>LoRA 类"]
    M2 --> M2E["KE / MEND / MALMEN"]
    M3 --> M3E["KN / ROME / MEMIT<br/>PMET / AlphaEdit"]
```

### 2.8.2 视角二：借鉴人类学习的三阶段

A Comprehensive Study of Knowledge Editing for LLMs（2024）借鉴教育与认知研究（引用了 Bruner 的 The Course of Cognitive Growth, American Psychologist 1964 等），把人类获取知识的过程分为三个阶段，并类比到知识编辑方法：

![人类学习阶段与机器知识编辑的类比。上方为人类：识别（Recognition，在老师引导下初次接触新知识）、联想（Association，把新知识与已有知识联系起来思考）、掌握（Mastery，完全内化并能灵活运用）。下方为机器：识别（通过提示把知识暴露给模型）、联想（把新知识的表示与模型原有表示融合）、掌握（直接修改模型内部参数）](slide:AAAI:34)

- **识别阶段（Recognition Phase）：借助外部知识（Resorting to External Knowledge）**。就像人第一次在适当语境中接触新信息，模型在相关上下文中"看到"新知识，但参数不变。方法通常维护一个记忆 $M$，为每个输入检索最相关的样例。代表：MemPrompt、SERAC、IKE、MeLLo、ICE、PokeMQA。
- **联想阶段（Association Phase）：把知识融入模型（Merge the Knowledge into the Model）**。就像人把新概念与旧概念联系起来，方法学习新知识的表示 $h_{know}$，并与模型原有表示 $h$ 组合或替换，形如 $h \to h + \operatorname{FFN}_{add}(x)$。代表：Language Patches、CaliNET、T-Patcher、REMEDI、GRACE、LoRA、MELO。
- **掌握阶段（Mastery Phase）：编辑内在知识（Editing Intrinsic Knowledge）**。就像人真正内化了知识，模型通过直接修改权重 $\Delta W$ 把知识写进参数，无需外部帮助即可使用。代表：FT-Constrained、ENN、KE、SLAG、MEND、KN、ROME、MEMIT、PMET、MALMEN、BIRD、AlphaEdit。

![A Comprehensive Study 中的方法详细对比表：列出每个方法的编辑区域（Edit Area，如记忆+检索器、FFN+参数、FFN 的 W_down）、编辑函数（如 Input → [Mem : Input]、h → h + FFN_add(x)、W_down → W′_down）、是否无需训练、是否支持批量编辑、被编辑的参数量。注意：按论文正文，记忆检索类（MemPrompt、SERAC、IKE 等）属于识别阶段，表示融合类（Language Patches、CaliNET、T-Patcher、GRACE 等）属于联想阶段；本页幻灯片左侧前两组的阶段标签与论文正文顺序相反，应以论文正文为准](slide:AAAI:35)

```mermaid
flowchart LR
    subgraph R["识别 Recognition<br/>借助外部知识"]
        R1["编辑存入记忆或提示<br/>Input → [Mem : Input]"]
        R2["IKE / SERAC / MeLLo"]
    end
    subgraph A["联想 Association<br/>知识融入模型"]
        A1["学习新知识表示并融合<br/>h → h + FFN_add(x)"]
        A2["T-Patcher / GRACE / CaliNET"]
    end
    subgraph MS["掌握 Mastery<br/>编辑内在知识"]
        M1["直接修改权重<br/>W → W + ΔW"]
        M2["MEND / ROME / MEMIT"]
    end
    R --> A --> MS
```

两种分类的对应关系大致是：

| 三阶段分类 | 保留/修改参数分类 | 原模型参数是否改变 |
|---|---|---|
| 识别（借助外部知识） | 基于记忆 | 不变 |
| 联想（知识融入模型） | 附加参数、表示空间 | 原参数不变，增加新参数或干预表示 |
| 掌握（编辑内在知识） | 微调、元学习、定位-编辑 | 改变 |

各阶段的典型取舍（A Comprehensive Study 的讨论）：识别阶段的方法简单、对原模型无损、适合实际部署，但容易受检索错误（噪声、有害内容）与知识冲突影响；联想阶段在不改原参数的情况下获得更持久的效果，但会增加参数或推理开销；掌握阶段把修改嵌入模型结构，即使用户拿到了权重也无法绕过，修改持久可靠，但由于大模型的机理尚不清楚，副作用难以控制，部分研究者对其持怀疑态度。

!!! tip "直觉"
    想象你要让一位同事记住"公司新 CEO 是张三"。识别 = 在他的工位上贴一张便利贴，每次提问前让他先看一眼；联想 = 给他发一本小手册，他会把手册和已有认知结合着用；掌握 = 他真正记住了，以后不看任何资料也能脱口而出。

!!! note "一句话总结"
    方法可以按"是否改原参数"分为保留参数（记忆、附加参数、表示空间）与修改参数（微调、元学习、定位-编辑）两大类，也可以按人类学习阶段分为识别、联想、掌握三阶段；第4章讲前者中的"保留参数"方法，第5章讲"修改参数"方法。

## 2.9 何时编辑、在哪编辑、怎么编辑

AAAI 2024 tutorial 把对大模型做知识编辑比作一场**"手术"**：需要分析模型行为、精准定位编辑区域，并设计高效低成本的方法。由此得到三个问题：

![知识编辑的三个问题。何时编辑（When to Edit?）——分析大模型的"症状"：用户输入后，T5、Mistral、ChatGLM 等模型的输出是否令人不满；在哪编辑（Where to Edit?）——定位大模型的"病因"：中间图展示了一次事实回忆的内部过程，主体词（Beats Music）在 MLP 中被"增强"（A），关系信息传播到最后位置（B），注意力再从主体处"提取属性"（C）得到 Apple；怎么编辑（How to Edit?）——对大模型实施"手术"：右下示例把知识图谱中"美国总统"一边从特朗普改为拜登](slide:AAAI:31)

### 2.9.1 何时编辑：诊断"症状"

首先要判断模型是否需要编辑、哪里出了问题：

- 输出了过时、错误或幻觉的事实？（来自用户反馈、事实核查、与知识库比对）
- 输出了偏见、毒性或隐私信息？（来自安全检测器、红队测试）
- 是模型"不知道"（需要插入），还是"知道错了"（需要修改），还是"不该知道"（需要擦除）？

对于序列/终身编辑，"何时编辑"还包括一个推理时的问题：**当前输入是否落在某条历史编辑的范围内？** SERAC 的范围分类器、GRACE 的码本距离阈值，都是在回答这个问题（第4章）。

### 2.9.2 在哪编辑：定位"病因"

知识存放在哪里？哪些层、哪些模块、哪些神经元负责这条知识？这需要借助可解释性研究。上图中间的示意来自 Dissecting Recall of Factual Associations in Auto-Regressive Language Models（EMNLP 2023）：主体信息先在早中期 MLP 中被"富化"，关系信息流向最后一个位置，最后由注意力从主体处"提取"属性。第3章将系统介绍 FFN 键值记忆、知识神经元、因果追踪、知识回路等定位与机理研究。

### 2.9.3 怎么编辑：实施"手术"

定位之后，用什么手段改？外挂记忆、附加参数、改表示、超网络预测更新、闭式解直接改权重……这就是 2.8 节的方法地图，也是第4、5章的内容。

```mermaid
flowchart LR
    U["用户输入"] --> W1["何时编辑<br/>分析症状"]
    W1 --> S1["是否出错<br/>过时 错误 偏见 有害 隐私"]
    S1 --> W2["在哪编辑<br/>定位病因"]
    W2 --> S2["哪一层 哪个模块<br/>哪些神经元或回路<br/>见第3章"]
    S2 --> W3["怎么编辑<br/>实施手术"]
    W3 --> S3["外挂记忆 / 附加参数<br/>超网络 / 定位-编辑<br/>见第4、5章"]
    S3 --> V["评测<br/>可靠 泛化 可移植 局部 流畅 效率"]
    V -.->|"副作用或失败"| W1
```

!!! warning "误区"
    "定位得越准，编辑就一定越好。"——这是一个直觉上很合理、但已被质疑的假设。Does Localization Inform Editing?（NeurIPS 2023）发现，因果追踪给出的定位结果与"编辑哪一层效果最好"之间相关性很弱。"在哪编辑"与"怎么编辑"之间的关系远比"手术"类比复杂，第3章和第7章会进一步讨论。

!!! note "一句话总结"
    知识编辑像给大模型做手术：先诊断症状（何时编辑），再定位病因（在哪编辑，第3章），最后实施手术（怎么编辑，第4、5章），并用 2.6 节的指标做"术后检查"。

## 2.10 本章小结

- **动机**：大模型中存在过时事实、错误与幻觉、偏见、有害内容和隐私信息；重新训练代价巨大，人类式的"局部更新、连带推理"需要专门的技术。
- **定位**：与重训、微调、RAG、提示工程、持续学习、机器遗忘相比，知识编辑追求以少量改动精确地增删改某条知识。
- **定义**：给定编辑描述符 $(x_e, y_e)$，编辑后模型在范围内输入 $I(x_e, y_e)$ 上输出 $y_e$，在范围外输入 $O(x_e, y_e)$ 上与原模型一致；从知识视角看是 $\theta' = \mathrm{F}(\theta, k)$。
- **类型与设置**：插入、修改、擦除三类操作；知识可以是三元组、文本、实体、常识、情感、偏见、隐私等；设置分为单次、批量、序列（终身）编辑。
- **评测**：可靠性、泛化、可移植性、局部性、流畅性、效率，以及 CounterFact 的 ES/PS/NS 与幅度、邻域 KL、涟漪效应。
- **基准**：ZsRE、CounterFact 系列、WikiBio、ConvSent、ECBD、RippleEdits、MQuAKE、KnowEdit、Knowledge Sanitation、PrivQA、RealToxicityPrompts、Bias in Bios、MEMIT$_{\text{csk}}$ 等。
- **方法地图**：保留参数（记忆、附加参数、表示空间）与修改参数（微调、元学习、定位-编辑）；或识别、联想、掌握三阶段。

下一章将深入"在哪编辑"这一问题，探讨知识在大模型内部究竟以什么机制存储和表达。
