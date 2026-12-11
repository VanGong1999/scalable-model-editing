# 第5章 直接修改参数的编辑方法：微调、元学习与定位-编辑

## 本章导读：给模型做一台"精准手术"

第4章介绍的方法有一个共同点：**原模型的权重一根头发都不碰**，新知识要么放在外部记忆里，要么放在新增的小模块里。这样做安全、可回滚，但也有代价：推理时多一道检索或路由，新知识和模型原有的推理能力"隔着一层"。本章换一条路：**直接改写模型自己的参数 $\theta$**，让新知识真正"长进"模型里。

用 AAAI 2024 教程里的比喻来说，这就像脑外科手术：医生必须对大脑结构了如指掌，下刀要准，否则会伤到健康组织。改参数同样面临两个核心难题：

1. **改哪里（Which area to edit）？** 一个 70 亿参数的模型，知识到底存在哪几层、哪几个矩阵里？
2. **怎么改（How to effectively edit）？** 找到位置之后，改多少、朝哪个方向改，才能既写进新知识，又不破坏旧知识？

围绕这两个问题，研究者发展出三条技术路线，正好构成本章的三大部分：

```mermaid
flowchart TD
    A["直接修改参数的知识编辑"] --> B["微调类<br/>Fine-tuning"]
    A --> C["元学习 / 超网络类<br/>Meta-learning"]
    A --> D["定位-编辑类<br/>Locate-then-Edit"]
    B --> B1["朴素全量微调 FT"]
    B --> B2["约束微调 FT-L"]
    B --> B3["PPA / LoRA 插件"]
    B --> B4["F-Learning / LLM Surgery"]
    B --> B5["标准微调 + 数据增强"]
    C --> C1["ENN：让模型易于编辑"]
    C --> C2["KE：超网络预测增量"]
    C --> C3["MEND：秩一梯度分解"]
    C --> C4["MALMEN：正规方程聚合"]
    D --> D1["KN：知识神经元"]
    D --> D2["ROME：秩一闭式更新"]
    D --> D3["MEMIT：多层批量更新"]
    D --> D4["PMET / EMMET / BIRD 等改进"]
    D --> D5["去毒 / 去偏 / 隐私 / 多模态"]
```

三条路线的"哲学"截然不同：

- **微调类**：不问知识在哪，直接用梯度下降去拟合新事实，再想办法加约束防止"改过头"。它最通用，但最容易出问题。
- **元学习类**：既然手工设计"怎么改"很难，那就**训练一个小网络（编辑器）去学会怎么改**。编辑器看一眼原始梯度，就输出一个更聪明的参数更新。
- **定位-编辑类**：先用第3章的因果追踪等工具找到知识所在的位置（通常是中间层 FFN），再把这个位置当作"键值存储器"，用**线性代数的闭式解**精确写入新知识。这是本章的重头戏，ROME 和 MEMIT 的推导将一步一步展开。

在"认知三阶段"（识别 Recognition、关联 Association、掌握 Mastery）的框架中，本章属于**掌握（Mastery）**阶段：编辑后的知识不再是外挂的"提示"或"补丁"，而是真正成为模型参数的一部分。

全章使用统一的跑例：

!!! example "本章跑例"
    - **反事实编辑**：把"埃菲尔铁塔位于 → 巴黎"改为"埃菲尔铁塔位于 → 罗马"。三元组记为 $(s, r, o) \to (s, r, o^*)$，其中主语 $s$ = 埃菲尔铁塔，关系 $r$ = 位于，旧宾语 $o$ = 巴黎，新宾语 $o^*$ = 罗马。
    - **知识更新**：把"美国总统是 → 特朗普"更新为"美国总统是 → 拜登"。
    - **数值事实**：问"梅西赢得过几次世界杯"，希望模型回答"1 次"。

!!! note "一句话总结"
    直接修改参数的方法要同时回答"改哪里"和"怎么改"：微调类靠约束、元学习类靠学习、定位-编辑类靠定位加闭式解。

## 微调类方法：最朴素的路线及其改良

### 朴素全量微调为什么会失败

最直接的想法是：既然模型说错了，就拿正确答案去训练它。设模型参数为 $\theta$，编辑请求为输入 $x_e$（"埃菲尔铁塔位于"）和目标输出 $y_e$（"罗马"），那就最小化负对数似然：

$$
\theta' = \arg\min_{\theta} \; -\log p_\theta(y_e \mid x_e)
$$

用梯度下降跑几步，模型确实会在 $x_e$ 上输出"罗马"。问题出在别处：

**问题一：对单个样本严重过拟合。** 训练数据只有一条（或寥寥几条），而模型有数十亿参数。梯度下降会找到"最省力"的方式降低这条样本的损失——往往是记住这句话的表面形式，而不是更新"埃菲尔铁塔在哪"这个概念。结果是换个问法（"埃菲尔铁塔坐落在哪个城市？"）模型仍答"巴黎"，即**泛化性（Generalization）差**。

**问题二：灾难性遗忘（Catastrophic Forgetting）。** 全量微调会让所有参数都动一点。这些参数同时承载着成千上万条其他知识，一起被扰动的结果是："卢浮宫位于"可能也变成了"罗马"，甚至模型的语言流畅度下降。这就是**局部性（Locality）差**。

**问题三：效果不稳定。** 学习率大了，模型被"带偏"；学习率小了，新知识写不进去。在 ROME 论文的 CounterFact 实验里，朴素微调 FT 的编辑成功率（Efficacy）接近 100%，但特异性（Neighborhood Score，衡量邻近事实是否被误伤）大幅下降，在 GPT-J 上只有 10.3，远低于未编辑模型的 83.0（见后文 ROME 结果表）。

!!! tip "直觉"
    想象你要在一本已经印好的百科全书里改一个词。朴素微调相当于把整本书泡进水里再晾干，希望那个词自己变过来——它可能变了，但别的页也皱了。我们需要的是一支"修正笔"，只改那一个词。

```mermaid
flowchart LR
    A["编辑请求<br/>埃菲尔铁塔位于 → 罗马"] --> B["朴素全量微调<br/>所有参数一起更新"]
    B --> C["原句答对：罗马"]
    B --> D["换个问法仍答巴黎<br/>泛化失败"]
    B --> E["卢浮宫也变成罗马<br/>局部性失败"]
    B --> F["其他能力退化<br/>灾难性遗忘"]
```

后续所有微调类改进，本质上都是在给这支"修正笔"加限制：**限制改动幅度**（FT-L）、**限制改动位置**（只改某一层或低秩插件）、**先擦再写**（F-Learning）、**同时优化保持项**（LLM Surgery），或者**改进训练数据和目标**（标准微调 + 数据增强）。

!!! note "一句话总结"
    朴素微调在单样本上会过拟合表面形式、误伤无关知识，既不泛化也不局部，因此需要各种约束。

### 约束微调 FT-L：给参数改动套上"缰绳"

**论文**：Modifying Memories in Transformer Models（Zhu et al., arXiv 2020）。这是最早系统研究"显式修改 Transformer 中事实知识"的工作之一，它提出了这个任务本身，并给出了后来被大量论文用作基线的 **FT-L（Fine-Tuning with $\ell_\infty$ constraint）**。

**动机。** 作者把知识修改形式化为一个**约束优化问题**：我们希望在被修改的事实集合 $\mathcal{D}_M$ 上损失尽量小，同时在未修改的事实集合 $\mathcal{D}_F$ 上损失几乎不变。但 $\mathcal{D}_F$ 太大，直接把它写进约束不可行。作者的关键近似是：**如果参数离原值 $\theta_0$ 不远，那么在未修改事实上的损失也不会变太多**（损失函数在 $\theta_0$ 附近是光滑的）。于是约束可以换成参数空间里的一个"小球"：

$$
\min_{\theta \in \Theta} \; \frac{1}{m}\sum_{x \in \mathcal{D}_M} L(x;\theta) \quad \text{s.t.} \quad \lVert \theta - \theta_0 \rVert \le \delta
$$

其中 $m = |\mathcal{D}_M|$ 是要修改的事实数，$\delta$ 是允许的最大改动半径。

**范数的选择。** 作者试了 $\ell_2$ 和 $\ell_\infty$ 两种范数，发现 $\ell_\infty$ 更稳定。$\ell_\infty$ 范数约束 $\lVert \theta - \theta_0 \rVert_\infty \le \delta$ 的含义是：**每一个参数**的改动量都不超过 $\delta$。它不允许"少数参数大改"，只允许"大家都小改"。

**怎么求解？** 用投影梯度下降（Projected Gradient Descent）：每做一步普通梯度更新后，把参数"夹"回 $[\theta_0 - \delta, \theta_0 + \delta]$ 的区间里：

$$
\theta \leftarrow \mathrm{clip}\big(\theta - \eta \nabla_\theta L,\; \theta_0 - \delta,\; \theta_0 + \delta\big)
$$

这里 $\eta$ 是学习率，clip 是逐元素截断。实现上只需在优化器的每一步后加一行代码。

**只调特定层。** 论文的第二个发现是：与其在全模型上做约束微调，不如**只微调某一个 Transformer 块**，其余冻结。作者发现微调靠近输入的初始块和靠近输出的最终块效果更好。这启发了后续 ROME 论文中的 FT-L 基线设置：在 GPT-2 XL 上只调第 0 层，$\epsilon = 5\times 10^{-4}$；在 GPT-J 上 $\epsilon = 5\times 10^{-5}$。

**效果与局限。** FT-L 比朴素微调的局部性好得多，但泛化性也随之下降——在 ROME 的 CounterFact 表格里，GPT-2 XL 上 FT-L 的改写成功率 ES 很高（99.1），但"换个问法"的泛化分数 PS 只有 48.7。原因在于：参数空间里的"小球"约束与函数空间里的"行为不变"并不等价。KE 论文（见后文）就明确指出，参数空间的约束并不总能转化为有用的函数空间约束。这也促使后来的方法转向 KL 散度这种**直接约束输出分布**的正则项。

!!! warning "误区"
    "参数改得少 = 副作用小"并不总成立。一个参数微小的改动，如果落在敏感方向上，也可能大幅改变输出；反之，有些方向改很多也几乎不影响行为。这正是 ROME 引入键协方差 $C$（衡量哪些方向"常用"）的深层原因。

!!! note "一句话总结"
    FT-L 用 $\ell_\infty$ 小球限制每个参数的改动幅度并只调单层，局部性显著提升，但参数空间约束不等于行为约束，泛化较弱。

### LoRA 原理补充：低秩更新为什么够用

很多编辑方法（PPA、F-Learning、MELO 等）都借用了 **LoRA（Low-Rank Adaptation，低秩适配）**，这里先把原理讲清。

**核心假设**：微调时权重的变化量 $\Delta W$ 虽然是个大矩阵，但它的"有效维度"很低，可以近似写成两个瘦长矩阵的乘积。对一个形状为 $d \times k$ 的权重 $W_0$：

$$
W = W_0 + \Delta W = W_0 + B A, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d,k)
$$

前向计算变为 $h = W_0 x + B A x$。训练时**冻结 $W_0$**，只训练 $A$ 和 $B$。初始化时 $A$ 随机、$B$ 置零，所以一开始 $BA = 0$，模型行为与原模型完全一致。

**参数量对比**：以 $d = k = 4096$、$r = 8$ 为例，全量更新一个矩阵需要 $4096^2 \approx 1678$ 万个参数，LoRA 只需 $2 \times 4096 \times 8 = 65536$ 个，约为 0.4%。

**和知识编辑的关系**：一方面，低秩结构天然限制了改动的"自由度"，起到正则作用；另一方面，$BA$ 可以单独存储、随时拔插（"插件"），便于回滚。而本章后面会看到，ROME 的更新是**秩一（rank-one）**的，MEND 利用的梯度也是秩一的——"低秩"这个主题贯穿整个参数编辑领域。

!!! note "一句话总结"
    LoRA 把权重变化写成 $BA$ 的低秩乘积，只训练少量参数且可拔插；低秩性是参数编辑的共同主题。

### PPA：可插拔的 LoRA 插件与持续更新问答

**论文**：Plug-and-Play Adaptation for Continuously-updated QA（Lee et al., ACL 2022 Findings）。

**动机。** 现实中的知识更新不是一次一条，而是**周期性的大批量更新**——每个月都有一批新事实需要加入、一批旧事实需要修正。作者为此提出了新任务 **CuQA（Continuously-updated QA）**：对语言模型进行多轮大规模更新，同时衡量"新增知识成功率""更新知识成功率"和"保留原有知识的程度"。

**朴素做法的问题。** 作者比较了几类基线：

- **直接微调**：在新知识 $K_t$ 上训练，新知识学得好，但参数偏离原值导致遗忘。
- **正则化微调（RecAdam）**：在损失中加入 $R = \lVert \theta - \theta_{old}\rVert_p$ 的惩罚，并用退火系数 $\lambda(t)$ 在微调损失与正则项之间切换。遗忘减轻，但学新知识也变难。
- **适配器（K-adapter、LoRA）**：冻结原参数、新增参数学习新知识。问题是新增模块对**所有输入**都生效，同样会改变旧知识的输出。

**核心思想：插件 + 开关。** PPA 把每个 Transformer 层的函数 $f$（自注意力或 FFN）扩充为原函数 $f$ 加一个 LoRA 插件 $g$，并加一个**选择器（selector）** $\sigma(q)$ 决定插件是否启用：

$$
h = f(x) + \sigma(q)\cdot g(x), \qquad \sigma(q) \in \{0, 1\}
$$

其中 $q$ 是输入问题。选择器的实现非常简单：把所有新知识问题的嵌入存进一个记忆矩阵 $M \in \mathbb{R}^{N \times d}$，推理时计算输入问题与记忆中**最近邻**的相似度，超过阈值 $\delta$ 就启用 LoRA，否则只用原模型。

**效果。** 在 zsRE 和 NQ 数据集上，PPA 的"更新数/遗忘数"比值是微调基线的约 4 倍。

**局限与定位。** PPA 名义上属于"微调类"（它确实训练了参数），但它的"开关"机制与第4章的 SERAC、GRACE 等"范围分类器"思想同源：本质是**把新知识隔离到插件里，只在相关输入上启用**。它也因此继承了这类方法的问题——相似度阈值难调，换个说法的问题可能匹配不上。

!!! note "一句话总结"
    PPA 用"LoRA 插件 + 最近邻开关"处理持续大批量更新：相关问题走插件、无关问题走原模型，减少遗忘。

### F-Learning：先遗忘，再学习

**论文**：Forgetting before Learning: Utilizing Parametric Arithmetic for Knowledge Updating in Large Language Models（Ni et al., ACL 2024）。注意：本仓库 `05_Finetuning/03` 文件名误写为 "Modifying Memories in Transformer Models"，但 arXiv 号 2311.08011 对应的正是 F-Learning。

**动机：新旧知识打架。** 作者观察到，直接用新知识微调效果不好的一个重要原因是**新旧知识冲突**：模型已经牢牢记住"埃菲尔铁塔位于巴黎"，你再教它"位于罗马"，它会"抗拒"。作者打了个比方：一个人从小被教育"地球是平的"，长大后再接受"地球是圆的"就很困难；如果他先忘掉错误认知，再学正确知识，就容易得多。就像往杯子里倒新水之前，最好先把旧水倒掉。

![F-Learning 示意：左侧"倒掉旧水再倒新水"的比喻（Old Knowledge → Forget → Empty → Learn → New Knowledge），右侧五个案例分别展示原模型、仅做遗忘、完整 F-Learning 三个阶段的输出：遗忘后模型开始输出无关内容，F-Learning 后输出目标答案（也有失败案例，如第 3 例）](slide:IJCAI:118)

**核心思想：参数算术。** F-Learning 受任务算术（Task Arithmetic，后文详讲）启发：如果"在某数据上微调带来的参数变化"代表了"这部分知识"，那么**减去**这个变化就能让模型遗忘这部分知识。

**算法（两阶段）。**

第一步，计算"旧知识参数"。用包含旧知识的数据集 $K_{old}$ 对原模型微调，得到参数增量：

$$
\theta^{old}_{\triangle} = \mathrm{FT}\{\theta, K_{old}\} - \theta
$$

这里 $\mathrm{FT}\{\theta, K\}$ 表示从 $\theta$ 出发在 $K$ 上做监督微调后得到的参数。$\theta^{old}_{\triangle}$ 与 $\theta$ 形状相同，可以理解为"指向旧知识的方向"。

第二步，遗忘旧知识。沿反方向减去：

$$
\theta' = \theta - \lambda\, \theta^{old}_{\triangle}
$$

$\lambda$ 是遗忘率超参数。$\lambda$ 越大忘得越多，但过大会破坏模型的通用能力。

第三步，学习新知识。在遗忘后的模型上用新知识数据 $K_{new}$ 微调：

$$
\theta^* = \mathrm{FT}\{\theta', K_{new}\}
$$

**为什么"先微调旧知识再减掉"能遗忘？** 直觉上，模型本来就"知道"旧知识，再在旧知识上微调会**强化**这部分知识，强化的方向 $\theta^{old}_{\triangle}$ 恰好指明了"旧知识存放在哪些参数、朝哪个方向"。沿反方向走，就是削弱它。论文也强调：这一步只在模型确实已学会旧知识时才有意义，否则减法只会造成破坏。

**LoRA 版本。** 作者发现减去全量微调的增量有时会"毁掉"模型的核心功能，于是提出折中方案：**用 LoRA 遗忘、用全量微调学习**：

$$
\theta^{old}_{\triangle} = \mathrm{LoRA}\{\theta, K_{old}\} - \theta,\qquad \theta' = \theta - \lambda\,\theta^{old}_{\triangle},\qquad \theta^* = \mathrm{FT}\{\theta', K_{new}\}
$$

LoRA 增量对参数的扰动小得多（论文中各层欧氏距离都小于 1），因此遗忘更"温和"。

**实验结论。** 在 zsRE 和 CounterFact 上，F-Learning 对全量微调和 LoRA 微调都有提升。以 BLOOM-7B 在 zsRE 上的结果为例：全量微调的可靠性 44.60、局部性 63.74；F-Learning（全量）分别为 44.79 和 69.26，局部性提升明显。参数分析显示，全量微调遗忘时 MLP 层的参数变化比注意力层更显著，与"知识主要存在 MLP 中"的观点一致。

**局限。** 需要旧知识数据集 $K_{old}$（实际中不一定方便获得）；$\lambda$ 敏感；额外的一轮微调成本不低；减法对模型通用能力的影响难以精确控制。

```mermaid
flowchart LR
    A["原模型 θ"] --> B["在旧知识 K_old 上微调<br/>得到 θ + Δ_old"]
    B --> C["计算旧知识方向<br/>Δ_old"]
    A --> D["遗忘：θ' = θ − λ·Δ_old"]
    C --> D
    D --> E["在新知识 K_new 上微调"]
    E --> F["更新后模型 θ*"]
```

!!! note "一句话总结"
    F-Learning 先在旧知识上微调得到"旧知识方向"，用参数减法遗忘，再学新知识，缓解新旧知识冲突。

### LLM Surgery：遗忘、更新、保持三目标联合优化

**论文**：LLM Surgery: Efficient Knowledge Unlearning and Editing in Large Language Models（Veldanda et al., arXiv 2024）。

**动机。** 现实中我们往往同时面对三件事：(1) 有些内容必须**遗忘**（版权材料、隐私、过时信息）；(2) 有些新信息必须**写入**；(3) 模型的通用能力必须**保持**。把它们分成三个独立步骤，会互相干扰；从头重训又太贵（文中举例 Llama-3 预训练需要 770 万 GPU 小时）。

**核心思想。** 准备三个数据集：遗忘集 $\mathcal{D}_{unl}$、更新集 $\mathcal{D}_{upd}$、保持集 $\mathcal{D}_{rtn}$（未改变文本的一个小子集），在一个目标函数里同时优化三项：

1. **遗忘项**：在 $\mathcal{D}_{unl}$ 上做**反向梯度**（梯度上升），把这些内容的似然压下去；
2. **更新项**：在 $\mathcal{D}_{upd}$ 上做常规梯度下降，学习新信息；
3. **保持项**：在 $\mathcal{D}_{rtn}$ 上最小化修改后模型与原模型输出分布之间的 KL 散度。

写成一个可直接最小化的形式（逐 token 平均，$\ell$ 为交叉熵）：

$$
\mathcal{L} = -\,\ell_{unl}(\theta) + \ell_{upd}(\theta) + \mathbb{E}_{x \in \mathcal{D}_{rtn}}\Big[\mathrm{KL}\big(P(\cdot \mid x_{<t};\theta)\,\Vert\, P(\cdot \mid x_{<t};\theta_{pre})\big)\Big]
$$

其中 $\ell_{unl}$、$\ell_{upd}$ 分别是遗忘集和更新集上的平均交叉熵，$\theta_{pre}$ 是原模型参数。第一项前面的负号意味着"让遗忘集上的损失变大"。

**实验。** 作者自建了包含遗忘、更新、保持三部分的数据集和评测基准。在 Llama2-7B 上，LLM Surgery 在遗忘集上实现了显著遗忘，在更新集上准确率提升约 20%，同时保持集上的表现基本不变。

**局限。** 梯度上升项不加控制容易让模型"崩溃"（损失无界增大），需要谨慎设置步数和权重；它工作在持续预训练范式下，粒度较粗，并不针对单条事实的精确编辑。

!!! note "一句话总结"
    LLM Surgery 用"遗忘集梯度上升 + 更新集梯度下降 + 保持集 KL"三项联合目标，一次完成遗忘、更新和保持。

### 标准微调也能行：条件似然 + 数据增强

**论文**：Model Editing by Standard Fine-Tuning（Gangadhar & Stratos, ACL 2024 Findings；本仓库位于 `09_Analysis/37`）。

**动机。** 学界普遍认为标准微调不如专门的编辑器（MEND、ROME、MEMIT）。但标准微调有很多独特优点：**与模型结构无关**、不需要额外训练编辑器、可以直接复用 PEFT 等成熟训练技术。作者想知道：微调输掉，究竟是方法本身不行，还是"用法不对"？

![标准微调与专用编辑器对比：左侧表格比较各编辑器是否用标准模型、是否支持批量、是否需要额外训练、是否有效；右侧为 ZsRE 与 CounterFact 上的结果，逐步加入 Mask（条件似然）、Para（复述增强）、Rand（随机未编辑事实）后，FT 的综合分数在 CounterFact 上达到 86.5，与 MEMIT（85.8）相当](slide:TALK:42)

**两个小改动。**

**改动一：优化条件似然而非全似然。** 朴素做法把"提示 + 答案"整句当作训练文本，最小化整句的负对数似然 $-\log p_\theta(x_e, y_e)$；这样模型会花力气去拟合提示本身。正确的做法是只在答案 token 上计算损失（对提示部分做 mask）：

$$
\mathcal{L}_{cond} = -\log p_\theta(y_e \mid x_e) = -\sum_{t=1}^{|y_e|}\log p_\theta\big(y_{e,t}\mid x_e, y_{e,<t}\big)
$$

表中的 "Mask" 指的就是这一改动。

**改动二：数据增强。** 除了常规的**随机复述**编辑提示（"Para"，提升泛化）外，还加入**随机的或相似的未编辑事实**（"Rand"，提升局部性），让模型在学新知识的同时"复习"不该变的知识，标签取原模型自己的预测。

**实验结论。** 在 GPT-J 上（IJCAI 2024 教程第 116 页的表格），FT + Mask + Para + Rand 在 ZsRE 上综合分 62.0（MEMIT 为 50.7），在 CounterFact 上为 86.5（MEMIT 为 85.8）。也就是说，**仅凭两处简单改动，标准微调就能追平甚至超过高度专门化的编辑器**。

**意义与局限。** 这篇工作是一个重要的"反思"：很多编辑方法论文里的 FT 基线可能被"做弱了"。不过，它的局部性（CounterFact 上 72.0）仍略低于 MEMIT（73.7），并且需要为每批编辑构造增强数据。它也提醒我们：评价编辑方法时，**基线是否调好**本身就是一个需要警惕的问题。

!!! note "一句话总结"
    只在答案上算损失、再加复述与无关事实增强，标准微调就能与 MEMIT 等专用编辑器竞争。

## 元学习与超网络：训练一个"会改模型的模型"

### 从"怎么改"到"学会怎么改"

微调类方法的共同困境是：**梯度本身并不是一个好的编辑方向**。单条样本的梯度只告诉你"怎样让这一句的损失下降"，不告诉你"怎样让所有复述都改对、同时别的都不变"。元学习（Meta-learning）的思路是：**在大量编辑样例上训练一个编辑器**，让它从经验中学到"好的编辑方向长什么样"。

这类方法通常有两个阶段：

1. **元训练阶段（离线、耗时）**：准备一个编辑训练集，每条样例包含编辑对 $(x_e, y_e)$、等价复述 $(x_e', y_e')$ 和无关样本 $x_{loc}$。编辑器根据 $(x_e, y_e)$ 产生参数更新，然后用"复述上是否改对"和"无关样本上是否不变"两个指标来训练编辑器。
2. **编辑阶段（在线、快速）**：来了新的编辑请求，编辑器一次前向就给出参数更新，几乎瞬时完成。

本节依次讲四个代表方法：ENN（让被编辑模型本身更"易编辑"）、KE（超网络预测参数增量）、MEND（利用梯度的秩一结构把超网络做小）、MALMEN（用正规方程把单条编辑聚合成大批量编辑）。

!!! note "一句话总结"
    元学习方法把"如何编辑"本身当作学习任务：离线训练编辑器，在线一次前向完成编辑。

### ENN：用元学习让模型"易于编辑"

**论文**：Editable Neural Networks（Sinitsin et al., ICLR 2020）。

**动机。** 在自动驾驶、人脸识别、机器翻译等场景，一个错误可能代价巨大，需要**快速修正**。但神经网络的每个预测都依赖全部参数，直接改会牵一发动全身。作者的思路很独特：**不改编辑方法，而是改被编辑的模型**——在训练时就让模型具备"容易被少量梯度步修正"的性质。

**核心思想：可编辑训练（Editable Training）。** 定义编辑器为"最多 $k$ 步梯度下降"：

$$
\hat\theta = \mathrm{Edit}^k_\alpha(\theta, l_e), \qquad \theta \leftarrow \theta - \alpha \nabla_\theta l_e(\theta)\ \text{（重复至多 } k \text{ 次，直到约束满足）}
$$

其中 $l_e$ 是编辑约束（例如"这张图必须分类为 X"），满足时 $l_e \le 0$。由于梯度下降对 $\theta$ 可微（MAML 的经典观察），可以**通过编辑过程反向传播**，优化如下目标：

$$
\mathrm{Obj}(\theta, l_e) = \mathcal{L}_{base}(\theta) + c_{edit}\,\mathcal{L}_{edit}(\theta) + c_{loc}\,\mathcal{L}_{loc}(\theta)
$$

$$
\mathcal{L}_{edit}(\theta) = \max\big(0,\, l_e(\mathrm{Edit}^k_\alpha(\theta, l_e))\big), \qquad \mathcal{L}_{loc}(\theta) = \mathbb{E}_{x}\, D_{KL}\big(p(y\mid x,\theta)\,\Vert\, p(y\mid x, \mathrm{Edit}^k_\alpha(\theta, l_e))\big)
$$

三项分别负责：原任务性能、编辑能在 $k$ 步内成功（可靠且高效）、编辑后其他输入的预测分布不变（局部性）。

**效果与局限。** ENN 在大规模图像分类和机器翻译上验证有效，MEND 论文的表格中 ENN 在小模型上的编辑成功率也很高（如 FEVER 上 0.99）。但它有一个致命缺点：**需要重新训练（至少继续训练）被编辑模型本身**，而且训练时要保留一份原模型副本来计算 KL，还要计算二阶梯度。对于几十亿参数、预训练成本巨大的 LLM，这几乎不可行。这也是 MEND 明确要避免的地方。

!!! note "一句话总结"
    ENN 通过"穿过 $k$ 步梯度编辑反向传播"的可编辑训练，让模型天生易于修正，但需要重训被编辑模型，难以用于大模型。

### KnowledgeEditor（KE）：超网络预测参数增量

**论文**：Editing Factual Knowledge in Language Models（De Cao et al., EMNLP 2021）。

**动机。** KE 想要一个**不需要改动预训练过程**的编辑器（与 ENN 相对）：给定已训练好的模型，单独训练一个超网络（hyper-network）$g$，输入编辑请求，输出参数增量。

![KnowledgeEditor 框架：常规预测为 x 经参数 θ 的模型 f 得到 y；编辑器 g 接收输入 x、原预测 y 和目标答案 a，输出新参数 θ'；更新后模型对 x 输出 a，同时对其他所有输入 x' 保持原有预测 y'](slide:AAAI:73)

**核心思想。** 编辑后参数为 $\theta' = \theta + g(x, y, a; \phi)$，其中 $x$ 是输入，$y$ 是模型原来的预测，$a$ 是期望的新答案，$\phi$ 是超网络参数。

**超网络结构：避免参数爆炸。** 如果 $g$ 直接输出一个 $n \times m$ 的矩阵增量，参数量会是被编辑参数量的平方级。KE 的技巧是：先用双向 LSTM 编码拼接后的 $\langle x, y, a\rangle$，得到条件向量 $h$；再用 5 个小前馈网络从 $h$ 预测向量 $\alpha, \beta \in \mathbb{R}^m$、$\gamma, \delta \in \mathbb{R}^n$ 和标量 $\eta$，然后构造：

$$
\Delta W = \sigma(\eta)\cdot\big(\hat\alpha \odot \nabla_W \mathcal{L}(W; x, a) + \hat\beta\big), \qquad \hat\alpha = \hat\sigma(\alpha)\gamma^\top,\quad \hat\beta = \hat\sigma(\beta)\delta^\top
$$

各符号含义：$\nabla_W \mathcal{L}(W;x,a)$ 是"让模型输出 $a$"的原始梯度（与 $W$ 同形）；$\hat\sigma$ 是 Softmax，$\sigma$ 是 Sigmoid；$\hat\alpha$ 和 $\hat\beta$ 都是外积构成的**秩一矩阵**（这里按 $W$ 的形状排列外积，使其与 $W$ 同形）；$\odot$ 是逐元素乘法。直观地说：$\Delta W$ 是"**被门控缩放过的梯度** + **一个偏置项**"，缩放和偏置都用外积参数化，因此超网络参数只随 $\theta$ 的规模线性增长。

**训练目标：约束优化。** 我们希望 $\theta'$ 在 $x$ 的所有复述集合 $\mathcal{P}^x$ 上都输出 $a$，同时在其他输入 $\mathcal{O}^x$ 上的预测分布不变：

$$
\min_\phi \sum_{\hat x \in \mathcal{P}^x} \mathcal{L}(\theta'; \hat x, a) \quad \text{s.t.}\quad \mathcal{C}(\theta, \theta', f; \mathcal{O}^x) \le m
$$

约束 $\mathcal{C}$ 取 KL 散度形式：

$$
\mathcal{C}_{KL}(\theta,\theta',f;\mathcal{O}^x) = \sum_{x' \in \mathcal{O}^x}\sum_{c \in \mathcal{Y}} p_{Y\mid X}(c\mid x',\theta)\log\frac{p_{Y\mid X}(c\mid x',\theta)}{p_{Y\mid X}(c\mid x',\theta')}
$$

非线性约束优化难解，KE 用**拉格朗日松弛**把约束变为惩罚项，并用蒙特卡洛采样近似 KL；对于 seq2seq 模型，输出空间无界，就在束搜索得到的子集上近似计算。

![KE 训练目标：上方为 θ' = θ + g(x, y, a; φ) 与 ΔW 的门控梯度参数化；中间为"复述集上损失最小、约束 C ≤ m"的约束优化；下方为 KL 形式的局部性约束](slide:AAAI:74)

**为什么用 KL 而不是参数距离？** 这是 KE 的一个重要论点：参数空间的约束（如 FT-L 的 $\ell_\infty$ 小球）并不总能转化为函数空间（输出分布）的约束；直接在输出分布上约束更"对症"。作者也做了对比：用 $\ell_2$ 参数距离作约束（表中 $\mathcal{C}_{L_2}$）时，保持准确率（Retain acc）只有约 45%，远低于 KL 约束的 98%。

![KE 在 BERT（事实核查）与 BART（问答）上的结果：KnowledgeEditor 在成功率、保持准确率、等价准确率上取得较好平衡；而只微调某一层或全部层要么保持率低、要么等价（复述）准确率低。底部指出问题：超网络参数量巨大，一个解决方案是 MEND](slide:AAAI:75)

**结果与局限。** KE 在 BERT 和 BART 上表现良好（如事实核查任务上成功率 98.8、保持率 98.14），且加入自动生成的复述训练（$+\mathcal{P}^x$）能进一步提升等价准确率。但在更大模型上它几乎失效：MEND 论文中 KE 在 GPT-J（6B）上的编辑成功率只有 0.01（见后文 MEND 表格）。原因是：(1) 超网络虽是线性规模，但对大模型仍然很大；(2) 它需要编码整句文本，规模扩展困难。

!!! note "一句话总结"
    KE 训练 LSTM 超网络输出"门控梯度 + 偏置"形式的参数增量，以 KL 约束保证局部性，在 BERT/BART 上有效但难以扩展到大模型。

### MEND：利用梯度的秩一结构，把超网络做小

**论文**：Fast Model Editing at Scale（Mitchell et al., ICLR 2022）。MEND 全称 Model Editor Networks with Gradient Decomposition（基于梯度分解的模型编辑网络），是元学习编辑的里程碑。

#### 动机：全量超网络为什么会参数爆炸

MEND 的编辑器 $g_\ell$ 以第 $\ell$ 层的微调梯度 $\nabla_{W_\ell} l_e(x_e, y_e)$ 为输入，输出该层的参数编辑 $\tilde\nabla_{W_\ell}$。对一个 $d \times d$ 的权重矩阵：

- 输入、输出都是 $d^2$ 维。一个**最简单的全连接线性映射**就需要 $d^2 \times d^2 = d^4$ 个参数。
- 即使限制输出只能是秩一矩阵（$d+d$ 维），线性网络也需要 $d^2(d+d) = 2d^3$ 个参数。
- 即使用秩为 $r$ 的低秩线性参数化，也需要 $r(d^2 + 2d)$ 个参数。

对 $d \approx 10^4$ 的模型（如 T5-XXL），$d^2 = 10^8$，即便 $r$ 很小，参数量也不可接受。

![MEND 总览：预训练模型对"英国首相是谁"给出 Theresa May；用目标"Boris Johnson"计算各层梯度 ∇W1…∇Wk，经 MEND 的小网络 g1…gk 变换成新梯度，得到编辑后模型，在复述"Who is the UK PM?"上也输出 Boris Johnson。底部指出关键：从 O(d²)→O(d²) 的映射降为 O(d)→O(d)](slide:AAAI:76)

#### 关键洞察：单样本梯度是秩一外积

MEND 的全部魔法来自一个简单的线性代数事实。考虑一个线性层（偏置省略）：

$$
z_{\ell+1} = W_\ell\, u_\ell, \qquad W_\ell \in \mathbb{R}^{d_{out}\times d_{in}},\; u_\ell \in \mathbb{R}^{d_{in}},\; z_{\ell+1}\in\mathbb{R}^{d_{out}}
$$

$u_\ell$ 是该层的输入（激活），$z_{\ell+1}$ 是下一层的预激活。设损失为 $L$，定义反向传播得到的"输出梯度"

$$
\delta_{\ell+1} \triangleq \frac{\partial L}{\partial z_{\ell+1}} \in \mathbb{R}^{d_{out}}
$$

**一步一步推导 $\nabla_{W_\ell} L$。** 由链式法则，对矩阵的第 $(i,j)$ 个元素：

$$
\frac{\partial L}{\partial W_\ell^{ij}} = \sum_{k}\frac{\partial L}{\partial z^k_{\ell+1}}\,\frac{\partial z^k_{\ell+1}}{\partial W^{ij}_\ell}
$$

因为 $z^k_{\ell+1} = \sum_j W^{kj}_\ell u^j_\ell$，只有当 $k = i$ 时 $z^k_{\ell+1}$ 才依赖 $W^{ij}_\ell$，且 $\frac{\partial z^i_{\ell+1}}{\partial W^{ij}_\ell} = u^j_\ell$。所以求和只剩一项：

$$
\frac{\partial L}{\partial W_\ell^{ij}} = \frac{\partial L}{\partial z^i_{\ell+1}}\, u^j_\ell = \delta^i_{\ell+1}\, u^j_\ell
$$

写成矩阵形式：

$$
\nabla_{W_\ell} L = \delta_{\ell+1}\, u_\ell^\top \quad \in \mathbb{R}^{d_{out}\times d_{in}}
$$

这是一个**列向量乘行向量的外积**，秩为 1！对一个 batch（或一个序列的多个 token），梯度是各元素外积之和：$\nabla_{W_\ell} L = \sum_{i=1}^{B}\delta^i_{\ell+1} u^{i\top}_\ell$。

!!! tip "直觉"
    一个 $d_{out}\times d_{in}$ 的梯度矩阵看起来有 $d_{out}d_{in}$ 个数，但对单个样本，它完全由两个向量决定：$u$（"这一层看到了什么"）和 $\delta$（"输出应该往哪改"）。所以编辑器根本不需要处理整个矩阵，只需处理这 $d_{in}+d_{out}$ 个数。

#### 核心设计：分别变换 $u$ 与 $\delta$

既然梯度由 $(u_\ell, \delta_{\ell+1})$ 决定，MEND 让编辑器 $g_\ell$ 直接作用在这两个向量上，输出"伪激活"$\tilde u_\ell$ 和"伪梯度"$\tilde\delta_{\ell+1}$：

$$
(\tilde u_\ell,\ \tilde\delta_{\ell+1}) = g_\ell(u_\ell,\ \delta_{\ell+1}), \qquad \tilde\nabla_{W_\ell} = \sum_{i=1}^{B}\tilde\delta^{i}_{\ell+1}\,\tilde u^{i\top}_\ell
$$

最终的编辑为 $\tilde W_\ell = W_\ell - \alpha_\ell\,\tilde\nabla_{W_\ell}$，其中 $\alpha_\ell$ 是每层可学习的标量步长。这样编辑器的输入只有 $d_{in}+d_{out}$ 维，参数量降为 $O(d)$。

**网络结构。** 设 $z_\ell = \mathrm{concat}(\bar u_\ell, \bar\delta_{\ell+1}) \in \mathbb{R}^{d_{in}+d_{out}}$（$\bar{\cdot}$ 表示归一化，见下文），MEND 是一个带残差连接、单隐层、低秩权重的 MLP：

$$
h_\ell = z_\ell + \sigma\big(s^1_\ell \odot (U_1 V_1 z_\ell + b) + o^1_\ell\big), \qquad g(z_\ell) = h_\ell + \sigma\big(s^2_\ell \odot U_2V_2 h_\ell + o^2_\ell\big)
$$

- $V_j \in \mathbb{R}^{r\times(d_{in}+d_{out})}$、$U_j \in \mathbb{R}^{(d_{in}+d_{out})\times r}$ 是低秩分解（图中隐层维度标为 $\mathbb{R}^d$，表示远小于输入维度），总参数量 $O(d)$；
- $\sigma$ 是 ReLU（需满足 $\sigma(0)=0$）；
- $s_\ell, o_\ell$ 是**每层专属**的缩放与偏移（类似 FiLM 层），让共享的编辑器网络对不同层有所区分；
- 输出向量再切分为 $\tilde u_\ell$ 和 $\tilde\delta_{\ell+1}$。

**参数共享。** 形状相同的权重矩阵共享同一套编辑器参数。编辑所有 MLP 层时只需要两套参数：一套给 FFN 第一层（升维矩阵），一套给第二层（降维矩阵）。

![MEND 结构：梯度 ∇W 被拆成 u 与 δ 两部分，归一化后拼接，经过两个"低秩矩阵 V（Xavier 初始化）→ U（零初始化）→ ReLU → 残差相加"的模块，输出伪激活 ũ 与伪梯度 δ̃，再组成新的梯度；下方为带 FiLM 缩放偏移的公式](slide:AAAI:77)

**两个关键工程细节**（论文消融显示都很重要）：

1. **恒等初始化**：$U_1, U_2$ 初始化为零，$V_1, V_2$ 用 Xavier 初始化。加上残差连接，初始时 $g(z) = z$，即编辑器一开始**输出原始梯度**。这保留了"原始微调梯度是个不错的起点"这一先验。
2. **输入归一化**：$u_\ell$ 和 $\delta_{\ell+1}$ 的数值量级可能相差好几个数量级，导致训练缓慢、效果差。MEND 对两者的每一维做标准化（零均值、单位方差，统计量在编辑训练集和序列位置上计算）。

**维度示例。** 以 GPT-J 的 FFN 第一层为例：$W \in \mathbb{R}^{16384\times 4096}$，矩阵有约 6700 万个元素；而 MEND 的输入只有 $4096 + 16384 = 20480$ 维。

#### 训练目标

元训练时，每步从编辑训练集采样编辑对 $(x_e, y_e)$、等价样本 $(x_e', y_e')$ 和无关样本 $x_{loc}$。用 $(x_e,y_e)$ 算原始梯度并经 MEND 得到 $\tilde{\mathcal{W}}$，再计算两个损失：

$$
L_e = -\log p_{\theta_{\tilde{\mathcal{W}}}}(y_e' \mid x_e'), \qquad L_{loc} = \mathrm{KL}\big(p_{\theta_{\mathcal{W}}}(\cdot\mid x_{loc})\,\Vert\, p_{\theta_{\tilde{\mathcal{W}}}}(\cdot\mid x_{loc})\big)
$$

$L_e$ 衡量编辑是否泛化到复述（注意是在 $x_e'$ 上而不是 $x_e$ 上），$L_{loc}$ 衡量无关输入上的输出分布是否保持。总损失为

$$
L_{MEND} = c_{e}\, L_e + L_{loc}
$$

论文中 $c_e = 0.1$。也有教材写成 $L_e + c_{loc}L_{loc}$，两者只差一个整体缩放，等价。用 Adam 更新编辑器参数 $\phi$。**注意：不需要计算任何高阶梯度**，因为被编辑模型的预编辑参数不被优化——这正是 MEND 相比 ENN 的巨大优势。

![MEND 训练与编辑：上方为两个损失 L_e（复述上的负对数似然）与 L_loc（无关输入上的 KL）；左侧算法 1 为训练循环，右侧算法 2 为编辑过程：缓存每层输入 u，计算输出梯度 δ，经 g 得到 ũ、δ̃，执行 W̃ = W − δ̃ũᵀ](slide:AAAI:78)

```mermaid
flowchart LR
    A["编辑对 x_e, y_e"] --> B["前向：缓存各层输入 u"]
    B --> C["反向：得到各层输出梯度 δ"]
    C --> D["归一化后拼接 u 与 δ"]
    D --> E["MEND 小网络 g<br/>低秩 MLP + 残差"]
    E --> F["伪激活 ũ 与伪梯度 δ̃"]
    F --> G["W̃ = W − α·δ̃·ũᵀ"]
    G --> H["元训练时：在复述上算 L_e<br/>在无关样本上算 L_loc"]
    H --> I["反传更新编辑器 g"]
```

#### 编辑哪些层与实验结论

对 BART/T5，MEND 编辑**最后 2 个编码器块和最后 2 个解码器块**的 MLP；对 GPT/BERT，编辑**最后 3 个块**的 MLP。作者也试了编辑注意力层（Q/K/V/O 矩阵），效果普遍不如编辑 MLP 层，与"MLP 存储知识"的观点一致。

![MEND 在小模型上的结果：BERT-base（FEVER）、BART-base（zsRE）、distilGPT-2（Wikitext）上，MEND 的编辑成功率（ES）与 ENN 相当或更好，且下游性能下降（DD）很小；顶部注明各模型编辑的层](slide:AAAI:79)

![MEND 在大模型上的结果：GPT-Neo（2.7B）、GPT-J（6B）、T5-XL（2.8B）、T5-XXL（11B）上，MEND 的 ES 分别约为 0.81、0.88、0.88、0.89，而 KE 几乎失效（ES 约 0.00–0.04），FT+KL 的 ES 也明显更低](slide:AAAI:80)

关键结论：

- MEND 是当时**唯一能扩展到 100 亿参数以上**且效果稳定的编辑器：在单张 GPU 上一天内即可训练好 10B+ 模型的编辑器；训练好之后编辑几乎是瞬时的。
- 在 GPT-J 上，MEND 的编辑成功率 0.88，困惑度下降仅 0.031，而 KE 的成功率只有 0.01。

#### 局限

1. **需要额外的元训练**：要准备编辑训练集，训练耗时数小时到数天；编辑器与特定模型绑定，换模型要重训。
2. **批量编辑能力有限**：多条编辑时 MEND 直接把各条的参数更新**相加**，编辑数一多就互相抵消、性能骤降（MEMIT 论文中 10000 条编辑时 MEND 的综合分仅 23.1，接近未编辑模型）。
3. **序列编辑会崩溃**：编辑器是在"原模型"上训练的，连续编辑后模型参数漂移，编辑器的"经验"逐渐失效（详见第6章）。
4. 在 CounterFact 这类反事实数据上，MEND 的泛化与特异性也不如 ROME（见后文 ROME 结果表）。

!!! warning "误区"
    "MEND 只能编辑一个秩一更新"是错的。单个 token 的梯度是秩一的，但一个序列有多个 token、一个 batch 有多个样本，MEND 输出的是多个秩一矩阵之和，总秩可以大于 1。

!!! note "一句话总结"
    MEND 抓住"单样本梯度 $=\delta u^\top$ 是秩一外积"这一事实，只用低秩 MLP 变换 $u$ 与 $\delta$，把编辑器参数从 $O(d^2)$ 以上降到 $O(d)$，首次实现百亿级模型的快速编辑。

### MALMEN：用正规方程把编辑"聚合"起来

**论文**：Massive Editing for Large Language Model via Meta Learning（Tan et al., ICLR 2024）。MALMEN 全称 MAssive Language Model Editing Network。

**动机。** MEND 在批量编辑时把每条编辑（更准确地说，每个 token）产生的参数偏移直接相加：$\tilde W \leftarrow W + \sum_{j=1}^n S_j$。作者指出两个问题：

1. **求和缺乏统计意义，且有抵消效应**。梯度累积之所以可以相加，是因为每个 batch 的梯度是期望梯度的无偏估计；但超网络产生的参数偏移不是这样的估计量，对应不同键的偏移可能幅度很大且相互抵消。
2. **显存瓶颈**。要同时编辑上千条事实，超网络需要一次性处理所有缓存的（键，值梯度）对，传统做法把超网络串接在语言模型后面一起反传，中间变量全都要缓存，显存爆炸。

![MALMEN 框架：（i）编辑元组输入语言模型并缓存各层键 u；（ii）反传标准微调损失，缓存值梯度 ∇vL；（iii）超网络 g 根据缓存生成更新后的参数 W̃；（iv）（v）在等价与无关样本上计算元损失；（vi）（vii）再次运行超网络并反传代理损失。核心思想：把参数偏移聚合写成最小二乘问题，并把超网络与语言模型的计算分开](slide:AAAI:104)

#### 第一步：把参数偏移聚合写成最小二乘

借鉴 ROME/MEMIT 的视角，把线性层看作键值存储器。考虑权重 $W \in \mathbb{R}^{d'\times d}$，它把键 $u \in \mathbb{R}^d$ 映射为值 $v = Wu \in \mathbb{R}^{d'}$。一个参数偏移 $S$ 作用在键 $u$ 上的"效果"是把值从 $Wu$ 变成 $Wu + Su$，即**值的变化量为 $Su$**。

现在有 $n$ 个 token 的键 $U = (u_1,\dots,u_n) \in \mathbb{R}^{d\times n}$，超网络（与 MEND 同构）为每个 token 生成偏移 $S_j = g_\theta(u_j, \nabla_{v_j}L) \in \mathbb{R}^{d'\times d}$。每个偏移对自己的键产生的值变化为

$$
d_j = S_j u_j \in \mathbb{R}^{d'}, \qquad D = (d_1,\dots,d_n)\in\mathbb{R}^{d'\times n}
$$

我们要找**一个**偏移 $S$，使它对每个键 $u_j$ 产生的效果都接近 $d_j$——这就是一个带正则的最小二乘问题：

$$
\min_{S\in\mathbb{R}^{d'\times d}} \; \lVert SU - D\rVert_F^2 + \lambda \lVert S\rVert_F^2
$$

**推导正规方程。** 目标函数对 $S$ 求导：

$$
\frac{\partial}{\partial S}\Big[\mathrm{tr}\big((SU-D)(SU-D)^\top\big) + \lambda\,\mathrm{tr}(SS^\top)\Big] = 2(SU - D)U^\top + 2\lambda S
$$

令其为零：$SUU^\top - DU^\top + \lambda S = 0$，即 $S(UU^\top + \lambda I) = DU^\top$。由于 $UU^\top + \lambda I$ 对 $\lambda > 0$ 正定可逆：

$$
S^* = D\,U^\top\,(UU^\top + \lambda I)^{-1}
$$

维度检查：$D \in \mathbb{R}^{d'\times n}$，$U^\top \in \mathbb{R}^{n\times d}$，$(UU^\top+\lambda I)^{-1}\in\mathbb{R}^{d\times d}$，结果 $S^* \in \mathbb{R}^{d'\times d}$，与 $W$ 同形。正则项 $\lambda\lVert S\rVert^2$ 保证当 $U$ 不是行满秩（$n < d$ 或键线性相关）时数值稳定，并且 $\lambda$ 是**可学习参数**。

![MALMEN 的推理：参数偏移 (S1,…,Sn) 关于键矩阵 U 的聚合被写成带正则的最小二乘 min‖SU − D‖² + λ‖S‖²，其正规方程解为 S* = DUᵀ(UUᵀ + λI)⁻¹；右侧算法 1 中红色行是 MEND 的直接求和，蓝色行是 MALMEN 特有的正规方程步骤](slide:AAAI:106)

!!! tip "直觉"
    MEND 的做法像是"每个人各写一张修改单，最后把所有修改单叠在一起"；MALMEN 则说："我们关心的不是修改单本身，而是每张修改单想达成的效果 $d_j$。那就找一张统一的修改单，用最小二乘尽量同时达成所有效果。"这与后文 MEMIT 的公式 $\Delta = RK^\top(C + KK^\top)^{-1}$ 几乎同构，只是 MEMIT 的正则来自"保持旧知识"的协方差 $C$，而 MALMEN 用的是 $\lambda I$。

#### 第二步：超网络与语言模型的计算解耦

元训练的损失与 MEND 类似：

$$
L_{gen}(\theta) = -\mathbb{E}_{(x^e,y^e)}\big[\log p_{\tilde{\mathcal{W}}}(y^e\mid x^e)\big],\quad L_{loc}(\theta) = \mathbb{E}_{(x^u,y^u)}\big[D_{KL}(p_{\mathcal{W}}(\cdot\mid x^u)\Vert p_{\tilde{\mathcal{W}}}(\cdot\mid x^u))\big]
$$

$$
L_{meta}(\theta) = L_{gen}(\theta) + \lambda_{loc}L_{loc}(\theta)
$$

传统做法是把超网络与语言模型串起来端到端反传，需要缓存超网络中所有中间变量，缓存的（键，值梯度）对数量等于"被编辑层数 × token 数"，编辑上千条事实时显存不够。MALMEN 的技巧是**把反传拆成两段**：

**第一段：只在语言模型上反传。** 把等价样本和无关样本分批送入编辑后的模型，累积得到每个被编辑层的梯度 $G_\ell \triangleq \nabla_{\tilde W_\ell} L_{meta}$。它的大小和 $W_\ell$ 相同，**与编辑数量无关**。

**第二段：手动把梯度传到 $D$，再分批反传进超网络。** 因为 $\tilde W_\ell = W_\ell + S^*_\ell$，而 $S^*_\ell = D_\ell A_\ell$，其中 $A_\ell = U_\ell^\top(U_\ell U_\ell^\top + \lambda_\ell I)^{-1}\in\mathbb{R}^{n\times d}$ 不依赖超网络参数。由 $\mathrm{d}L = \mathrm{tr}(G_\ell^\top\,\mathrm{d}D_\ell\,A_\ell)$ 可得

$$
\nabla_{D_\ell} L_{meta} = G_\ell A_\ell^\top = \underbrace{G_\ell\,(U_\ell U_\ell^\top + \lambda_\ell I)^{-1}}_{M_\ell}\,U_\ell
$$

于是每个 token 的值变化 $d_{\ell,j}$ 的梯度为 $\nabla_{d_{\ell,j}}L_{meta} = M_\ell u_{\ell,j}$。接下来构造一个**代理损失**

$$
\tilde L = \sum_{\ell}\sum_{j}\big(\nabla_{d_{\ell,j}}L_{meta}\big)^\top d_{\ell,j}
$$

它对超网络参数 $\theta$ 的梯度与真实元梯度完全相同（因为 $\nabla_{d}L_{meta}$ 被当作常数），而 $\tilde L$ 可以**按 token 分批**计算并累积梯度。正则系数 $\lambda_\ell$ 的梯度也可手动求得：$\frac{\mathrm{d}L_{meta}}{\mathrm{d}\lambda_\ell} = -\mathrm{tr}(M_\ell S^{*\top}_\ell)$。

这样，语言模型和超网络两边都可以用任意大小的 batch 处理，计算量与传统方法相同，显存却大幅降低。

![MALMEN 训练：元损失 = 泛化损失 + λ_loc·局部性损失；左侧算法 2 展示两段式反传：先在语言模型上反传得到 ∇W̃ L_meta，再计算 M = ∇W̃ L_meta·(UUᵀ + λI)⁻¹、∇D L_meta = MU，最后反传代理损失 L̃；右侧示意元梯度沿红色箭头从语言模型传回超网络](slide:AAAI:105)

```mermaid
flowchart TD
    A["m 条编辑请求"] --> B["LM 前向 + 反传微调损失<br/>缓存键 u 与值梯度 ∇vL"]
    B --> C["超网络 g 生成每个 token 的 S_j<br/>计算 d_j = S_j·u_j"]
    C --> D["正规方程聚合<br/>S* = D·Uᵀ·(UUᵀ + λI)⁻¹"]
    D --> E["W̃ = W + S*"]
    E --> F["第一段反传：仅在 LM 上<br/>得到 G = ∇W̃ L_meta"]
    F --> G["手动计算 ∇D = G·(UUᵀ + λI)⁻¹·U"]
    G --> H["第二段反传：分批反传代理损失<br/>更新超网络 θ 与 λ"]
```

#### 实验结论与局限

MALMEN 在 BERT-base、GPT-2、T5-XL（2.8B）和 GPT-J（6B）上，在事实核查和问答等任务中编辑多达数千条事实。与架构完全相同的 MEND 相比，MEND 在几百到上千条编辑后成功率急剧下降，而 MALMEN 在上万条编辑规模下仍保持较高的编辑成功率和泛化成功率；在 GPT-J 上与 MEMIT 相比也有竞争力。

![MALMEN 结果：横轴为编辑数量（对数刻度），上排比较 FT、MEND、MALMEN，下排加入 MEMIT。MEND（橙色）的编辑成功率 ES 与泛化成功率 GS 随编辑数增加迅速下降，MALMEN（绿色/红色）在上千乃至上万条编辑时仍维持高水平，局部性 LS 各方法相近](slide:AAAI:107)

局限：仍需元训练；正规方程中假设编辑多层时各层键不受前层修改影响（实际上会受影响，作者讨论认为这与标准微调中的情况类似、实践中未导致失败）；序列编辑问题依旧存在。

!!! note "一句话总结"
    MALMEN 把 MEND 的"偏移求和"换成"最小二乘正规方程聚合" $S^*=DU^\top(UU^\top+\lambda I)^{-1}$，并把超网络与语言模型的反传拆开以节省显存，使元学习编辑扩展到数千至上万条。

### KGEditor：编辑基于语言模型的知识图谱嵌入

**论文**：Editing Language Model-based Knowledge Graph Embeddings（Cheng et al., AAAI 2024）。

**动机。** 知识图谱嵌入（KG Embedding）把实体和关系表示为向量，用于链接预测等任务。近年流行用语言模型来做 KG 嵌入（如 KG-BERT 把三元组拼成文本做二分类，PKGC 用提示模板）。但这些嵌入一旦部署就是"静态"的，知识过时或出错时只能重训。作者提出新任务：**编辑基于语言模型的 KG 嵌入**，包括两个子任务：

- **EDIT**：修正错误三元组（如把错误的"总统"关系改正）；
- **ADD**：加入全新的知识（如"阿根廷获得 2022 世界杯冠军"）。

作者构建了 4 个数据集：E-FB15k237、A-FB15k237、E-WN18RR、A-WN18RR，评价指标包括编辑成功率 Succ@k、编辑后排名提升 ERroc，以及衡量其他知识是否保持的 RK@k、RKroc。

**方法。** KGEditor 结合了两类思路：像 CaliNET、K-Adapter 那样**增加额外的参数层**（一个小型 FFN），又像 KE 那样**用超网络生成这些额外层的参数更新**（采用与 KE 相同的门控梯度参数化 $\Delta W = \sigma(\eta)(\hat\alpha\odot\nabla_W\mathcal{L} + \hat\beta)$）。也就是说，它只编辑新增层而不动原有 KG 嵌入模型，从而更好地保护原有知识。

**结果。** 在 E-FB15k237 上，KGEditor 的 Succ@1 为 0.866，高于 MEND（0.828）和 KE（0.702），且参数量（38.9M）小于 KE（88.9M）和 MEND（59.1M）。作者也发现，现有编辑方法在 KG 嵌入这一新场景中普遍表现吃力。

!!! note "一句话总结"
    KGEditor 把知识编辑扩展到基于语言模型的知识图谱嵌入，用超网络编辑新增参数层，兼顾编辑成功率与知识保持。

### 小结：元学习编辑的得与失

!!! note "一句话总结"
    元学习路线从 ENN 的"改造模型"、KE 的"超网络"、MEND 的"秩一分解"走到 MALMEN 的"正规方程聚合"，换来了极快的在线编辑速度，代价是离线元训练和对模型的绑定；而 MALMEN 借用的键值最小二乘视角，正是下一部分定位-编辑方法的核心。

## 定位-编辑（一）：从知识神经元到 ROME

### 回顾：FFN 是键值存储器

定位-编辑方法的理论基础在第3章已详细讲过，这里只回顾本章要用到的结论（相关论文都在本仓库 `07_Locate-and-Edit` 目录中）：

- **Transformer Feed-Forward Layers Are Key-Value Memories（Geva et al., EMNLP 2021）**：FFN 占 Transformer 约三分之二的参数。把 FFN 写成 $\mathrm{FFN}(x) = f(x K^\top)V$，第一层矩阵 $K$ 的每一行是一个"键"，检测输入中的某种文本模式（低层偏浅层模式，高层偏语义模式）；第二层矩阵 $V$ 的每一行是一个"值"，在词表上诱导一个输出分布。FFN 的输出是多个记忆的加权组合，再经残差连接逐层精炼。
- **Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space（Geva et al., EMNLP 2022）**：每个 FFN 的输出可以分解为若干"子更新"，每个子更新对应一个值向量，在词表空间中"推高"一组人类可理解的概念。作者据此直接**操纵少数值向量的激活**来控制生成，例如让 GPT-2 的毒性降低近 50%——这本身就是一种"定位-编辑"。
- **因果追踪（第3章）**：在 GPT 类模型中，事实回忆的关键计算发生在**中间层 MLP**、在**主语最后一个 token** 上；高层注意力再把信息搬运到最后一个 token 用于预测。

![ROME 的视角：把中间层 MLP 看作线性联想记忆。左图（a）在主语最后一个 token（Space Needle 中的 "le"）处固定键 k*，（b）通过优化让输出目标宾语 Paris 得到值 v*；右图（c）（d）（e）展示 MLP 内部：输入经 W_fc 和非线性得到键 k*（维度 D），再经 W_proj 得到值 v*（维度 H），（f）编辑方式为给 W_proj 加上 Λ(C⁻¹k*)ᵀ](slide:AAAI:91)

!!! note "一句话总结"
    定位-编辑的出发点是：FFN 第一层产生"键"、第二层把键映射为"值"，事实存储在中间层 MLP 的主语末 token 处，因此可以把 FFN 第二层当作可以精确改写的键值表。

### KN 编辑：直接修改知识神经元的值向量

**论文**：Knowledge Neurons in Pretrained Transformers（Dai et al., ACL 2022）。第3章已讲过它如何用积分梯度（Integrated Gradients）定位"知识神经元"，这里只讲**怎么改**。

回顾定位结果：对 BERT 的完形填空式事实（如"埃菲尔铁塔位于 [MASK]"），积分梯度归因分数高的少数 FFN 中间神经元被称为该事实的知识神经元。第 $i$ 个神经元对应 FFN 第二层的一行，即值向量 $\mathrm{FFN}^{(val)}_i$。

**更新事实** $\langle h, r, t\rangle \to \langle h, r, t'\rangle$（例如把"巴黎"改成"罗马"）：对每个知识神经元的值向量做

$$
\mathrm{FFN}^{(val)}_i \leftarrow \mathrm{FFN}^{(val)}_i - \lambda_1 \mathbf{t} + \lambda_2 \mathbf{t}'
$$

其中 $\mathbf{t}$、$\mathbf{t}'$ 分别是旧答案和新答案的**词嵌入**，$\lambda_1,\lambda_2$ 是超参数。直觉：值向量被加到残差流里，再与输出词嵌入做内积得到 logit；减去 $\mathbf{t}$ 会降低"巴黎"的 logit，加上 $\mathbf{t}'$ 会提高"罗马"的 logit。

**擦除关系**：把某一关系（如"出生地"）所有事实对应的知识神经元的值向量**置零**。

![KN 的编辑方式与结果：更新事实时用 FFN 值向量减去旧答案嵌入、加上新答案嵌入；擦除关系时把对应值槽置零。右上表显示知识神经元的改变率 48.5%、成功率 34.4%，远高于随机神经元；下表显示擦除四种关系后，被擦除关系的困惑度大幅上升，其他关系的困惑度只小幅上升](slide:AAAI:85)

**结果与局限。** 在 BERT 上更新事实的成功率为 34.4%（随机神经元为 0%）；擦除关系后，被擦除关系的困惑度上升 36.7%–141.2%，其他关系仅上升 1.1%–10.1%。这证明知识神经元确实与事实相关，但作为编辑方法它并不强：成功率低、仅在 BERT 完形填空上验证。在 ROME 论文的 CounterFact 测试里，KN 在 GPT-2 XL 上的综合分只有 35.6，比未编辑模型（30.5）好不了多少。后续 Hase 等人也质疑定位结果与编辑效果之间的关系（详见第3章、第7章）。

!!! note "一句话总结"
    KN 编辑在知识神经元的值向量上"减旧答案嵌入、加新答案嵌入"或直接置零，证明了定位的意义，但编辑成功率有限。

### ROME：秩一模型编辑

**论文**：Locating and Editing Factual Associations in GPT（Meng et al., NeurIPS 2022）。ROME 全称 Rank-One Model Editing（秩一模型编辑），是本章最重要的方法之一。它的"定位"部分（因果追踪）第3章已讲，这里聚焦"编辑"部分，并把推导完整写出。

#### 动机：从"定位到了"到"精确改写"

因果追踪告诉我们：对"Space Needle 位于西雅图"这类事实，GPT-2 XL 在**中间层 MLP**、**主语最后一个 token** 上完成了"由主语召回属性"的计算。如果这个假设成立，那么只改这一层 MLP 的权重，就应该能改写事实，而且改写结果应当**泛化**（换个问法也生效，因为召回发生在主语处，与后面怎么问无关）并且**特异**（只影响这个主语）。ROME 就是对这个假设的检验。

#### 第一步：把 FFN 第二层看作线性联想记忆

在第 $l^*$ 层，MLP 计算如下（$i$ 表示主语最后一个 token 的位置）：

$$
k = \sigma\big(W_{fc}^{(l^*)}\,\gamma(a_i^{(l^*)} + h_i^{(l^*-1)})\big) \in \mathbb{R}^{D}, \qquad v = W_{proj}^{(l^*)}\,k \in \mathbb{R}^{H}
$$

- $h_i^{(l^*-1)} \in \mathbb{R}^H$ 是上一层输出的隐状态，$a_i^{(l^*)}$ 是本层注意力输出，$\gamma$ 是 LayerNorm；
- $W_{fc}\in\mathbb{R}^{D\times H}$ 是升维矩阵，$\sigma$ 是非线性，得到的 $k$ 称为**键**（key）；
- $W_{proj}\in\mathbb{R}^{H\times D}$ 是降维矩阵，输出 $v$ 称为**值**（value），被加进残差流。

以 GPT-2 XL 为例，$H = 1600$，$D = 4H = 6400$。

ROME 把 $W \triangleq W_{proj}^{(l^*)}$ 视为一个**线性联想记忆**（linear associative memory，Kohonen 和 Anderson 在 1972 年提出的经典模型）：它存储了一组键值对 $\{(k_j, v_j)\}$，满足 $Wk_j \approx v_j$。把所有键排成矩阵 $K = [k_1 \mid \cdots \mid k_N] \in \mathbb{R}^{D\times N}$，值排成 $V = [v_1\mid\cdots\mid v_N]\in\mathbb{R}^{H\times N}$，则

$$
WK \approx V
$$

**原权重是最小二乘解。** 假设预训练得到的 $W$ 是这组键值对的最佳线性拟合：

$$
W = \arg\min_{\hat W}\lVert \hat WK - V\rVert_F^2
$$

对 $\hat W$ 求导并令其为零：$2(\hat WK - V)K^\top = 0$，即正规方程

$$
WKK^\top = VK^\top \quad\Longrightarrow\quad W = VK^\top(KK^\top)^{-1}
$$

#### 第二步：带约束的最小二乘，推出秩一闭式解

现在要插入新的键值对 $(k_*, v_*)$——$k_*$ 代表主语"埃菲尔铁塔"，$v_*$ 代表"位于罗马"这个属性。我们希望新权重 $\hat W$：(1) 精确存下新事实；(2) 对旧键值对的拟合尽量不变。写成约束优化：

$$
\min_{\hat W}\ \lVert \hat WK - V\rVert_F^2 \quad \text{s.t.}\quad \hat W k_* = v_*
$$

**构造拉格朗日函数。** 约束 $\hat Wk_* = v_*$ 是一个 $H$ 维向量方程，所以拉格朗日乘子 $\Lambda\in\mathbb{R}^H$ 也是向量：

$$
\begin{aligned}
L(\hat W,\Lambda) &= \tfrac{1}{2}\lVert \hat WK - V\rVert_F^2 - \Lambda^\top(\hat Wk_* - v_*)\\
&= \tfrac{1}{2}(\hat WK)(\hat WK)^\top - V(\hat WK)^\top + \tfrac{1}{2}VV^\top - \Lambda^\top(\hat Wk_* - v_*)
\end{aligned}
$$

（第二行是把 Frobenius 范数展开为迹的简写。）

**对 $\hat W$ 求导并令其为零。** 利用 $\frac{\partial}{\partial \hat W}\tfrac12\mathrm{tr}(\hat WKK^\top\hat W^\top) = \hat WKK^\top$、$\frac{\partial}{\partial\hat W}\mathrm{tr}(V K^\top\hat W^\top) = VK^\top$、$\frac{\partial}{\partial \hat W}\Lambda^\top\hat Wk_* = \Lambda k_*^\top$：

$$
0 = \frac{\partial L}{\partial \hat W} = \hat W(KK^\top) - VK^\top - \Lambda k_*^\top
\quad\Longrightarrow\quad
\hat WKK^\top = VK^\top + \Lambda k_*^\top
$$

**与原正规方程相减。** 原权重满足 $WKK^\top = VK^\top$，两式相减，$VK^\top$ 被消掉：

$$
(\hat W - W)\,KK^\top = \Lambda k_*^\top
$$

记 $C \triangleq KK^\top\in\mathbb{R}^{D\times D}$（键的未中心化二阶矩，对称正定），两边右乘 $C^{-1}$：

$$
\hat W = W + \Lambda k_*^\top C^{-1} = W + \Lambda\,(C^{-1}k_*)^\top
$$

（用到了 $C^{-1}$ 对称，故 $k_*^\top C^{-1} = (C^{-1}k_*)^\top$。）

**用约束求出 $\Lambda$。** 把 $\hat W$ 代入 $\hat Wk_* = v_*$：

$$
Wk_* + \Lambda\,(C^{-1}k_*)^\top k_* = v_* \quad\Longrightarrow\quad \Lambda = \frac{v_* - Wk_*}{(C^{-1}k_*)^\top k_*}
$$

分母 $(C^{-1}k_*)^\top k_* = k_*^\top C^{-1}k_*$ 是一个正标量，分子 $v_* - Wk_*\in\mathbb{R}^H$ 是**新值与旧权重给出的值之间的残差**。

**最终的 ROME 更新公式：**

$$
\boxed{\hat W = W + \Lambda\,(C^{-1}k_*)^\top,\qquad \Lambda = \frac{v_* - Wk_*}{(C^{-1}k_*)^\top k_*},\qquad C = KK^\top}
$$

维度检查：$\Lambda\in\mathbb{R}^{H\times 1}$，$(C^{-1}k_*)^\top\in\mathbb{R}^{1\times D}$，外积为 $H\times D$，与 $W$ 同形。**这是一个秩一矩阵**——这就是"秩一模型编辑"名字的由来。

![ROME 插入事实的推导：约束最小二乘 minimize ‖ŴK − V‖ s.t. Ŵk* = v*；原权重满足 WKKᵀ = VKᵀ（式 6）；构造拉格朗日函数并求导得 ŴKKᵀ = VKᵀ + Λk*ᵀ（式 11）；两式相减得 (Ŵ − W)KKᵀ = Λk*ᵀ，令 C = KKᵀ，得 Ŵ = W + Λ(C⁻¹k*)ᵀ](slide:AAAI:93)

#### 对闭式解的几点理解

**理解一：它等价于"最小化对旧键输出的改变"。** 记 $\Delta = \hat W - W$，则

$$
\lVert\hat WK - V\rVert_F^2 = \lVert \Delta K + (WK - V)\rVert_F^2 = \lVert\Delta K\rVert_F^2 + 2\,\mathrm{tr}\big(\Delta K(WK-V)^\top\big) + \lVert WK - V\rVert_F^2
$$

由正规方程 $(WK - V)K^\top = 0$，交叉项 $\mathrm{tr}(\Delta K(WK-V)^\top) = \mathrm{tr}(\Delta\,[(WK-V)K^\top]^\top) = 0$。最后一项是常数。所以 ROME 实际上在求解

$$
\min_\Delta \lVert \Delta K\rVert_F^2 = \min_\Delta \mathrm{tr}(\Delta C\Delta^\top)\quad\text{s.t.}\quad (W+\Delta)k_* = v_*
$$

即：在写入新事实的前提下，**让所有旧键经过 $\Delta$ 后的输出改变量（平方和）最小**。这正是后文 EMMET 论文所说的"保持-记忆（preservation-memorization）目标"。

**理解二：$C^{-1}$ 决定了"往哪个方向改"。** 更新只改变 $W$ 在 $C^{-1}k_*$ 方向上的作用。对任意键 $k$，输出改变量为 $\Delta k = \Lambda\,(k_*^\top C^{-1}k)$。在 $C^{-1}$ 度量下与 $k_*$ "正交"的键完全不受影响；而 $C$ 中方差大的方向（常用的键方向）在 $C^{-1}$ 中被压低，因此编辑会**尽量避开常用方向**，减少对其他知识的干扰。如果把 $C$ 换成单位阵，更新会退化为 $\Delta = \frac{(v_*-Wk_*)k_*^\top}{k_*^\top k_*}$，即普通的"最小范数"修改，副作用会大得多。

**理解三：$C$ 的整体缩放不影响结果。** 若 $C$ 换成 $cC$，则 $C^{-1}k_*$ 变为原来的 $1/c$，$\Lambda$ 变为原来的 $c$ 倍，乘积不变。所以实际中只需估计 $C \propto \mathbb{E}[kk^\top]$。ROME 用 **10 万个**从维基百科文本中采样的 token 在该层的键向量估计（所有 token 都计入，不只是主语），以 float32 精度计算。

!!! tip "直觉"
    把 $W$ 想象成一张巨大的"键→值"查找表，只不过键是连续向量、查找是矩阵乘法。ROME 要往表里插一条新记录"埃菲尔铁塔→位于罗马"，同时保证其他所有记录（按它们的出现频率加权）的查找结果尽量不变。最省事的办法就是只沿着"埃菲尔铁塔这个键独有的方向"加一个修正——这个修正恰好是秩一的。

#### 第三步：如何求键 $k_*$

$k_*$ 应当代表"主语埃菲尔铁塔"，并且在各种上下文中都稳定。ROME 的做法是：在主语前拼接多个随机前缀 $x_j$，取**主语最后一个 token** 在第 $l^*$ 层 MLP 中的键，再取平均：

$$
k_* = \frac{1}{N}\sum_{j=1}^{N} k(x_j + s), \qquad k(x) = \sigma\Big(W_{fc}^{(l^*)}\,\gamma\big(a^{(l^*)}_{[x],i} + h^{(l^*-1)}_{[x],i}\big)\Big)
$$

其中 $x_j + s$ 表示"随机前缀 + 主语"拼接的文本，$[x], i$ 表示在该文本上运行模型时主语末 token 位置的激活。论文附录中，前缀由模型自己生成，共 20 条：10 条长度为 5、10 条长度为 10。用随机前缀平均的目的是让 $k_*$ 不依赖某个特定上下文，对复述更鲁棒。

#### 第四步：如何求值 $v_*$

$v_*$ 应当满足：把第 $l^*$ 层主语末 token 处的 MLP 输出替换为 $v_*$ 后，模型会预测新宾语"罗马"。ROME 直接对一个向量 $z$ 做梯度优化（**不改任何权重**）：

$$
v_* = \arg\min_z\ \underbrace{\frac{1}{N}\sum_{j=1}^{N} -\log \mathbb{P}_{G(m_i^{(l^*)}:=z)}\big[o^*\mid x_j + p\big]}_{\text{(a) 最大化新宾语概率}} \;+\; \underbrace{D_{KL}\Big(\mathbb{P}_{G(m_{i'}^{(l^*)}:=z)}[x\mid p']\,\Big\Vert\,\mathbb{P}_G[x\mid p']\Big)}_{\text{(b) 控制主语本质漂移}}
$$

- $G(m_i^{(l^*)} := z)$ 表示在模型 $G$ 运行时，把第 $l^*$ 层位置 $i$（主语末 token）的 MLP 输出强行替换为 $z$（即"挂钩子"hooking）；
- $p$ 是事实提示（"埃菲尔铁塔位于"），$x_j$ 是随机前缀，项 (a) 让模型在各种上下文中都输出 $o^*$ = 罗马；
- $p'$ 是形如"{主语} is a"的提示（"埃菲尔铁塔是一座"），项 (b) 让替换后模型对这个提示的预测分布与原模型保持一致，防止把"埃菲尔铁塔"的其他属性（是一座铁塔、是著名地标）也改掉。

实现上用 Adam 优化（学习率 0.5，最多 20 步，带权重衰减并早停）。整个 ROME 编辑在一张 A6000 上对 GPT-2 XL 约需 2 秒。

![ROME 的计算：k* 为多个随机前缀下主语末 token 的 MLP 键的平均；v* 通过优化得到，目标包括（a）最大化新宾语 o* 的概率，（b）在"{主语} is a"提示上的 KL 散度，用于控制主语本质的漂移](slide:AAAI:92)

得到 $(k_*, v_*)$ 之后，代入闭式公式即可一步完成编辑。整个流程如下：

```mermaid
flowchart TD
    A["编辑请求<br/>埃菲尔铁塔, 位于, 巴黎 → 罗马"] --> B["因果追踪选定层 l*<br/>GPT-2 XL 第17层 / GPT-J 第5层"]
    B --> C["求键 k*：20 个随机前缀 + 主语<br/>取主语末 token 的 MLP 键并平均"]
    B --> D["求值 v*：优化 z<br/>最大化 P(罗马) + 主语本质 KL 约束"]
    E["预先缓存 C ∝ E[kkᵀ]<br/>10 万个维基百科 token"] --> F
    C --> F["Λ = (v* − W·k*) / (C⁻¹k*)ᵀk*"]
    D --> F
    F --> G["Ŵ = W + Λ·(C⁻¹k*)ᵀ<br/>秩一更新，一步完成"]
```

#### 编辑哪一层

ROME 在 **GPT-2 XL 的第 17 层**、**GPT-J 的第 5 层**做编辑。这些层是由因果追踪中"MLP 在主语末 token 处间接效应最大"的位置确定的。论文的消融实验系统扫描了每一层和每个 token 位置：

![ROME 消融：在 GPT-2 XL 的每一层、四种 token 位置（主语首 token、主语末 token、主语后第一个 token、最后一个 token）上分别执行 ROME。效果（EM）、泛化（PM）、特异性（NM）和综合分（S）显示：在中间层、主语末 token（红线）处编辑时综合表现最好，尤其泛化性在中间层达到峰值](slide:AAAI:95)

这组曲线是 ROME 最有说服力的证据之一：**在主语最后一个 token、中间层 MLP 处编辑**，综合分最高；在最后一个 token 处编辑虽然也能在原句上成功，但泛化性差（只学会了句子表面）。

#### 实验：CounterFact 数据集与结果

为了检验"真正改写了知识"而不是"记住了一句话"，ROME 提出了 **CounterFact** 数据集：包含两万多条**反事实**编辑（如"埃菲尔铁塔位于罗马"），反事实保证了编辑效果不可能来自模型原有知识。评价指标（详见第2章）包括：

- **效果（Efficacy）**：ES（编辑后 $P(o^*) > P(o)$ 的比例）与 EM（概率差的幅度）；
- **泛化（Generalization）**：在复述提示上的 PS、PM；
- **特异性（Specificity）**：在邻近主语（如"卢浮宫位于"）上原答案是否保持，NS、NM；
- **流畅度（Fluency）**：生成文本的 n-gram 熵 GE；
- **一致性（Consistency）**：生成文本与目标主题参考文本的相似度 RS；
- **综合分 S**：ES、PS、NS 的调和平均。

![ROME 在 CounterFact 上的结果（GPT-2 XL 与 GPT-J）：FT 效果高但特异性极差；FT+L 特异性较好但泛化差；KN 几乎无效；KE、MEND 及其在 CounterFact 上训练的变体（-CF）特异性很差；ROME 在 GPT-2 XL 上综合分 89.2、在 GPT-J 上 91.5，在效果、泛化、特异性上同时取得高分](slide:AAAI:94)

要点：

- 其他方法都在"泛化"和"特异性"之间顾此失彼：FT 泛化尚可但特异性崩溃（GPT-J 上 NS 仅 10.3）；FT-L 特异性较好但泛化差；MEND、KE 的特异性都很差。
- **ROME 同时做到高泛化和高特异性**：GPT-2 XL 上 ES 100.0、PS 96.4、NS 75.4，综合分 89.2；GPT-J 上综合分 91.5。
- ROME 在 zsRE 上也与专门训练的编辑器（MEND、KE）有竞争力，而它**不需要任何额外训练**。

#### 局限

1. **一次只能编辑一条**：每条编辑都要重新求 $k_*, v_*$ 并做一次秩一更新。批量编辑只能顺序执行，而顺序编辑数一多就会崩溃（MEMIT 论文中，顺序 ROME 在 10000 条编辑后综合分降到 50.3，zsRE 上仅 2.6）。
2. **模型崩溃问题**：后续研究发现，ROME 偶尔会在单次编辑后就导致模型"崩溃"（输出大量重复文本）。Gupta 与 Anumanchipalli（2024）的 r-ROME（Rebuilding ROME，**不在本仓库论文列表中**）指出原因在于实现中计算更新时键向量的使用不一致（分子与分母中一处用前缀平均的键、一处用不带前缀的键），统一后可消除崩溃并改善泛化。
3. **只编辑主语相关的事实**：对关系型知识、逆向查询（"谁位于罗马？"）、多跳推理等，效果有限（见后文 BIRD、RETS 及第6章）。
4. **定位与编辑的关系存疑**：Hase 等人（NeurIPS 2023，第3章）发现因果追踪定位的层与编辑效果最好的层并不总是一致。

!!! warning "误区"
    "ROME 只改了一个神经元"是错误的。ROME 改的是整个 $W_{proj}$ 矩阵，只不过改动是秩一的——所有元素都可能变化，但变化量是两个向量的外积，只有一个"方向"。

!!! note "一句话总结"
    ROME 把中间层 FFN 第二层看作线性联想记忆，在"精确写入 $(k_*,v_*)$"的约束下最小化对旧键输出的改变，用拉格朗日乘子推出秩一闭式更新 $\hat W = W + \Lambda(C^{-1}k_*)^\top$，在 CounterFact 上首次同时实现高泛化与高特异性。

## 定位-编辑（二）：MEMIT 与大规模批量编辑

### MEMIT：一次写入上万条记忆

**论文**：Mass-Editing Memory in a Transformer（Meng et al., ICLR 2023）。MEMIT 是 ROME 的直接继任者。

#### 动机：ROME 为什么不能批量

现实需求往往是一次更新成百上千条事实（比如一个月内发生的所有人事变动）。ROME 的等式约束 $\hat Wk_* = v_*$ 一次只能处理一条；顺序执行 ROME，每次都把前一次的结果当作"原权重"，误差逐步累积，几百上千次后模型就崩了。MEMIT 要解决两个问题：

1. **如何在一个闭式解里同时写入多条记忆**；
2. **如何减小单层的改动幅度**——把改动平摊到多层上，提高鲁棒性（灵感来自 Zhu et al. 的观察：改动幅度越小，鲁棒性越好）。

![MEMIT 示意：对于"Michael Jordan now plays"这样的提示，MEMIT 在主语末 token 上找到一段关键 MLP 层范围 R（图中绿色路径），把新记忆分散存进这些层；右侧放大图展示每层 MLP 中 W_in 产生主语的键 k，W_out 输出记忆值 m，W_out 存储的是使 Σ‖W_out k_i − m_i‖² 最小的键值对](slide:AAAI:97)

#### 第一步：批量最小二乘的闭式解

沿用键值记忆视角，只是记号略有不同：MEMIT 把 FFN 输出记为 $m$（memorized value）。设某层权重 $W_0$（即 $W_{out}$）已存储 $n$ 条旧记忆 $\{(k_i, m_i)\}_{i=1}^n$，且它是这些记忆的最小二乘解：

$$
W_0 \triangleq \arg\min_{\hat W}\sum_{i=1}^{n}\lVert \hat Wk_i - m_i\rVert^2 \quad\Longrightarrow\quad W_0K_0K_0^\top = M_0K_0^\top
$$

其中 $K_0 = [k_1\mid\cdots\mid k_n]\in\mathbb{R}^{D\times n}$，$M_0 = [m_1\mid\cdots\mid m_n]\in\mathbb{R}^{H\times n}$。

现在要新增 $u$ 条记忆 $\{(k_i, m_i)\}_{i=n+1}^{n+u}$，记 $K_1\in\mathbb{R}^{D\times u}$、$M_1\in\mathbb{R}^{H\times u}$。与 ROME 不同，MEMIT **不要求精确满足**新记忆，而是把新旧记忆放进同一个最小二乘目标里：

$$
W_1 \triangleq \arg\min_{\hat W}\Big(\sum_{i=1}^{n}\lVert\hat Wk_i - m_i\rVert^2 + \sum_{i=n+1}^{n+u}\lVert\hat Wk_i - m_i\rVert^2\Big)
$$

**一步一步推导。** 这是对拼接后的键值矩阵做最小二乘，正规方程为

$$
W_1\,[K_0\ K_1]\,[K_0\ K_1]^\top = [M_0\ M_1]\,[K_0\ K_1]^\top
$$

把分块矩阵乘开，并令 $W_1 = W_0 + \Delta$：

$$
(W_0 + \Delta)(K_0K_0^\top + K_1K_1^\top) = M_0K_0^\top + M_1K_1^\top
$$

左边展开：

$$
W_0K_0K_0^\top + W_0K_1K_1^\top + \Delta K_0K_0^\top + \Delta K_1K_1^\top = M_0K_0^\top + M_1K_1^\top
$$

利用旧正规方程 $W_0K_0K_0^\top = M_0K_0^\top$，两边消去这一项：

$$
\Delta(K_0K_0^\top + K_1K_1^\top) = M_1K_1^\top - W_0K_1K_1^\top = (M_1 - W_0K_1)\,K_1^\top
$$

定义两个量：

$$
C_0 \triangleq K_0K_0^\top \in\mathbb{R}^{D\times D}\ \text{（旧键的未中心化协方差）},\qquad R \triangleq M_1 - W_0K_1\in\mathbb{R}^{H\times u}\ \text{（新记忆在旧权重下的残差）}
$$

得到 MEMIT 的核心公式：

$$
\boxed{\Delta = R\,K_1^\top\,(C_0 + K_1K_1^\top)^{-1}}
$$

维度检查：$R\in\mathbb{R}^{H\times u}$，$K_1^\top\in\mathbb{R}^{u\times D}$，$(C_0+K_1K_1^\top)^{-1}\in\mathbb{R}^{D\times D}$，所以 $\Delta\in\mathbb{R}^{H\times D}$。$\Delta$ 的秩不超过 $u$（编辑条数）。

![MEMIT 的推导：式 8 为原权重的最小二乘与正规方程；式 9 为新旧记忆联合最小二乘；式 10–13 展开并减去式 8，得到 Δ(K0K0ᵀ + K1K1ᵀ) = M1K1ᵀ − W0K1K1ᵀ；定义 C0 = K0K0ᵀ、R = M1 − W0K1，得 Δ = RK1ᵀ(C0 + K1K1ᵀ)⁻¹](slide:AAAI:98)

**如何得到 $C_0$？** 我们无法拿到预训练时存进去的所有键，于是假设旧键可以看作输入的随机样本，用经验二阶矩估计：

$$
C_0 = \lambda\cdot\mathbb{E}_k\big[kk^\top\big]
$$

$\lambda$ 是一个**平衡新旧记忆权重**的超参数，典型值 $\lambda = 1.5\times 10^4$（GPT-J 上取 15000）。与 ROME 不同，这里 $C_0$ 的整体缩放**会**影响结果，因为它与 $K_1K_1^\top$ 相加：$\lambda$ 越大，越重视保持旧记忆，新记忆写得越"轻"。与 ROME 一样，$\mathbb{E}[kk^\top]$ 用 10 万个 Wikitext 样本在 fp32 下估计。

#### 与 ROME 的关系：用 Sherman–Morrison 公式看一看

当只编辑一条（$u=1$，$K_1 = k$，$R = r$）时，由 Sherman–Morrison 公式 $(C_0 + kk^\top)^{-1} = C_0^{-1} - \frac{C_0^{-1}kk^\top C_0^{-1}}{1 + k^\top C_0^{-1}k}$，可得

$$
\Delta_{MEMIT} = r\,k^\top(C_0 + kk^\top)^{-1} = \frac{r\,(C_0^{-1}k)^\top}{1 + k^\top C_0^{-1}k}
$$

而 ROME 的更新为

$$
\Delta_{ROME} = \frac{r\,(C_0^{-1}k)^\top}{k^\top C_0^{-1}k}
$$

两者**方向完全相同**（都是 $r\,(C_0^{-1}k)^\top$），只差一个缩放：ROME 的分母是 $k^\top C_0^{-1}k$，保证精确满足约束；MEMIT 多了一个"$1+$"，所以新记忆只被"部分"写入，写入程度由 $\lambda$ 控制（$\lambda$ 越大，$k^\top C_0^{-1}k$ 越小，"1"越占主导，写入越少）。这正是"等式约束 vs 最小二乘"的区别，后文 EMMET 会把这一点系统化。

#### 第二步：把残差平摊到多个关键层

MEMIT 的第二个创新是**多层编辑**。因果追踪显示 GPT 类模型中存在一段连续的关键 MLP 层 $\mathcal{R}$ 共同完成事实召回（GPT-J 上取 $\mathcal{R} = \{3,4,5,6,7,8\}$）。MEMIT 定义目标层 $L \triangleq \max(\mathcal{R})$ 为最后一个关键层，新记忆应在这一层的残差流里"完全表达"。

**(i) 计算目标隐状态 $z_i$。** 对第 $i$ 条编辑 $(s_i, r_i, o_i)$，在第 $L$ 层主语末 token 处的隐状态 $h_i^L$ 上加一个残差向量 $\delta_i$，并优化它：

$$
z_i = h_i^L + \arg\min_{\delta_i}\frac{1}{P}\sum_{j=1}^{P} -\log\mathbb{P}_{G(h_i^L \mathrel{+}= \delta_i)}\big[o_i \mid x_j \oplus p(s_i, r_i)\big]
$$

$G(h_i^L \mathrel{+}= \delta_i)$ 表示运行模型时把 $h_i^L$ 加上 $\delta_i$；$x_j$ 是随机前缀，$p(s_i,r_i)$ 是模板化提示。注意与 ROME 的区别：ROME 优化的是**MLP 的输出** $m$，MEMIT 优化的是**整层的隐状态（残差流）**$h$。实现中还会把 $\delta_i$ 的 $\ell_2$ 范数限制在 $h_i^L$ 范数的 3/4 以内，优化 25 步。

**(ii) 逐层分摊残差。** 我们要找各层的 $\Delta^l$，使编辑后第 $L$ 层的隐状态 $\hat h_i^L$ 尽量接近 $z_i$。由于前面层的改动会影响后面层的激活，MEMIT **按层号从小到大依次处理**。对当前层 $l$：

1. 用**当前**（已包含前面层修改的）模型重新计算第 $l$ 层的键：$k_i^l = \frac{1}{P}\sum_{j=1}^P k(x_j + s_i)$，以及第 $L$ 层当前的隐状态 $h_i^L$；
2. 计算该层要承担的残差份额：

$$
r_i^l = \frac{z_i - h_i^L}{L - l + 1}
$$

3. 该层的目标值为 $m_i^l = W_{out}^l k_i^l + r_i^l$，于是 $R^l = [r_1^l\mid\cdots\mid r_u^l]$，代入闭式解：

$$
\Delta^l = R^l\,K^{l\top}\,(C^l + K^lK^{l\top})^{-1},\qquad W^l \leftarrow W^l + \Delta^l
$$

**为什么分母是 $L - l + 1$？** 它表示"包括当前层在内还剩几层"。以 6 个关键层为例：第一层承担剩余残差的 1/6；更新后重新计算，剩余残差约为原来的 5/6，第二层承担其中的 1/5（即原残差的 1/6）；依此类推，最后一层承担剩下的全部。最终效果是**每层大约承担 1/6 的改动**——平摊而不是集中，单层改动幅度更小。

![MEMIT 的多层分摊：（i）对每条记忆在最后关键层 L 优化得到目标 z_i；（ii）从前往后逐层更新，第 L−2 层的 m 加上 (z_i − h_i^L)/3，第 L−1 层加上 1/2，第 L 层加上剩余的全部，每次更新后重新收集后续层的激活](slide:AAAI:99)

![MEMIT 算法：第 1–4 行为每条记忆计算目标 z_i；第 5–15 行逐层处理：运行当前层、计算键 k_i^l、按 (z_i − h_i^L)/(L − l + 1) 分配残差、用 Δ^l = R^l K^lᵀ(C^l + K^l K^lᵀ)⁻¹ 更新该层权重](slide:AAAI:100)

```mermaid
flowchart TD
    A["u 条编辑请求 s_i, r_i, o_i"] --> B["在最后关键层 L 的主语末 token<br/>优化 δ_i，得目标 z_i = h_i^L + δ_i"]
    B --> C["l = 第一个关键层"]
    C --> D["用当前模型重算键 k_i^l<br/>与第 L 层隐状态 h_i^L"]
    D --> E["分配残差<br/>r_i^l = (z_i − h_i^L) / (L − l + 1)"]
    E --> F["闭式解<br/>Δ^l = R^l K^lᵀ (C^l + K^l K^lᵀ)⁻¹"]
    F --> G["W^l ← W^l + Δ^l"]
    G --> H{"还有下一关键层？"}
    H -->|是，l 加 1| D
    H -->|否| I["完成：u 条记忆分散写入多层"]
```

#### 实验结论

![MEMIT 在 CounterFact 上一次编辑 10000 条的结果：GPT-J 上 MEMIT 综合分 85.8，效果 98.9、泛化 88.6、特异性 73.7，流畅度与一致性也保持良好；FT-W 特异性和流畅度崩溃，MEND 几乎无效，顺序 ROME 效果、泛化与一致性大幅下降；MEMIT 在 GPT-NeoX（20B）上同样有效（综合分 82.0）](slide:AAAI:101)

- **zsRE 上 10000 条编辑（GPT-J）**：MEMIT 综合分 50.7（效果 96.7、复述 89.7、特异性 26.6），远超 FT-W（42.1）、MEND（20.0）和顺序 ROME（2.6）。
- **CounterFact 上 10000 条编辑**：GPT-J 上综合分 85.8；在 GPT-NeoX（20B）上为 82.0。
- 规模曲线显示，随着编辑数从几十增加到一万，MEMIT 的性能下降平缓，而其他方法迅速崩溃。
- 效率：MEMIT 一次性计算，平均到每条编辑远快于顺序 ROME。

#### 局限

1. **批量越大，特异性越难保持**：Yao 等（EMNLP 2023，AACL 教程第 96 页）的实验显示，当批量达到 1000 时 MEMIT 的局部性明显下降。
2. **序列编辑仍会崩溃**：MEMIT 解决的是"一次写入很多条"，而不是"连续写很多次"。多轮批量编辑后，模型同样会退化（第6章详述），这催生了 CoachHooK、WilKE、AlphaEdit 等工作。
3. **同主语多事实、长前缀等场景鲁棒性差**（见后文 EAMET）。
4. 超参数 $\lambda$ 和关键层范围需要针对模型调节；对 Llama 等新架构，层的选择不一定能从因果追踪直接得到。

!!! warning "误区"
    "MEMIT 就是批量版 ROME"只说对了一半。MEMIT 与 ROME 有两处不同：(1) 目标函数从等式约束换成最小二乘；(2) 增加了多层分摊算法。EMMET 论文指出这两者是可以分开的：ROME 也可以做多层分摊，MEMIT 也可以只编辑单层。

!!! note "一句话总结"
    MEMIT 把新旧记忆写进同一个最小二乘，推出 $\Delta = RK_1^\top(C_0 + K_1K_1^\top)^{-1}$，并把残差按 $\frac{1}{L-l+1}$ 平摊到多个关键层，实现一次上万条事实的编辑。

## 定位-编辑（三）：统一视角与精细化改进

### 统一框架：保持-记忆目标与 EMMET

**论文**：A Unified Framework for Model Editing（Gupta et al., arXiv 2024）。

**动机。** ROME 和 MEMIT 常被看作两种不同算法，主要区别是"能否批量"。作者指出，它们其实在优化**同一个目标**，只是用了不同的约束形式；"能否批量"并不是本质区别。

**保持-记忆（Preservation-Memorization, PM）目标。** 设 $K_0$ 为需要**保持**的旧键（其输出应不变），$k_e$ 为要**记忆**的新键，$v_e$ 为其目标值：

- **ROME 式（等式约束）**：

$$
\arg\min_{\hat W}\ \underbrace{\lVert\hat WK_0 - W_0K_0\rVert_F^2}_{\text{保持}}\quad\text{s.t.}\quad\underbrace{\hat Wk_e = v_e}_{\text{记忆}}
$$

解为

$$
\Delta = \frac{(v_e - W_0k_e)\,k_e^\top C_0^{-1}}{k_e^\top C_0^{-1}k_e},\qquad C_0 = K_0K_0^\top
$$

- **MEMIT 式（最小二乘松弛）**：

$$
\arg\min_{\hat W}\ \lambda\underbrace{\lVert\hat WK_0 - W_0K_0\rVert_F^2}_{\text{保持}} + \underbrace{\lVert\hat WK_E - V_E\rVert_F^2}_{\text{记忆}}
$$

解为

$$
\Delta = (V_E - W_0K_E)\,K_E^\top\,(\lambda C_0 + K_EK_E^\top)^{-1}
$$

两个解的第一项都是"新记忆在旧权重下的残差 $R$"。可以看到，ROME 的保持项写成 $\lVert\hat WK_0 - W_0K_0\rVert^2$，与前文"理解一"中推出的 $\lVert\Delta K\rVert^2$ 完全一致。

**EMMET：等式约束下的批量编辑。** 既然 MEMIT 用最小二乘做到了批量，那等式约束能否也做批量？作者给出了 EMMET（Equality-constrained Mass Model Editing algorithm for Transformers）：

$$
\arg\min_{\hat W}\lVert\hat WK_0 - W_0K_0\rVert_F^2\quad\text{s.t.}\quad\hat Wk^e_i = v^e_i,\ \ \forall i\in\{1,\dots,E\}
$$

**推导。** 每条约束一个乘子向量 $\lambda_i\in\mathbb{R}^H$，拉格朗日函数为

$$
L(\hat W,\lambda_i) = \tfrac12\hat WK_0K_0^\top\hat W^\top - \hat WK_0K_0^\top W_0^\top + \tfrac12W_0K_0K_0^\top W_0^\top - \sum_{i=1}^{E}\lambda_i^\top(\hat Wk^e_i - v^e_i)
$$

令 $\partial L/\partial\hat W = 0$：

$$
\hat WK_0K_0^\top = W_0K_0K_0^\top + \sum_{i=1}^E\lambda_ik^{e\top}_i \quad\Longrightarrow\quad (\hat W - W_0)C_0 = \Lambda K_E^\top
$$

其中 $\Lambda = [\lambda_1\mid\cdots\mid\lambda_E]\in\mathbb{R}^{H\times E}$，$K_E = [k^e_1\mid\cdots\mid k^e_E]\in\mathbb{R}^{D\times E}$。于是 $\hat W = W_0 + \Lambda K_E^\top C_0^{-1}$。代入约束 $\hat WK_E = V_E$：

$$
W_0K_E + \Lambda K_E^\top C_0^{-1}K_E = V_E\quad\Longrightarrow\quad\Lambda = (V_E - W_0K_E)\,(K_E^\top C_0^{-1}K_E)^{-1}
$$

最终：

$$
\Delta_{EMMET} = (V_E - W_0K_E)\,(K_E^\top C_0^{-1}K_E)^{-1}\,K_E^\top C_0^{-1}
$$

维度：$(V_E - W_0K_E)\in\mathbb{R}^{H\times E}$，$(K_E^\top C_0^{-1}K_E)^{-1}\in\mathbb{R}^{E\times E}$，$K_E^\top C_0^{-1}\in\mathbb{R}^{E\times D}$。当 $E = 1$ 时退化为 ROME。注意它要求 $K_E^\top C_0^{-1}K_E$ 可逆，即新键线性无关；当批量中存在相似的键时，等式约束会变得"很硬"，需要更大的保持权重。

**把"多层分摊"与"目标函数"分开。** 作者指出 MEMIT 的成功有两个来源：PM 目标的最小二乘形式，以及**编辑分摊算法（edit-distribution）**。分摊算法可以独立使用：

$$
\Delta^l = \frac{V_E^L - W_0^lK_E^l}{L - l + 1}\,K_E^{l\top}\big(C_0^l + K_E^lK_E^{l\top}\big)^{-1}
$$

也可以套在 ROME 上。实验发现：单条编辑时，ROME 与 MEMIT（都只编辑单层）表现几乎一样；单层 MEMIT 在 GPT2-XL 上能成功批量编辑到 1024 条、GPT-J 上到 4096 条，更大批量时多层分摊开始显出优势。EMMET 可把批量做到 10000，表现与 MEMIT 非常接近，但需要更大的保持权重才能达到同样的峰值。

```mermaid
flowchart TD
    A["保持-记忆目标<br/>保持旧键输出 + 记忆新键值"] --> B["等式约束记忆"]
    A --> C["最小二乘记忆"]
    B --> B1["单条：ROME<br/>Δ = R·kᵀC⁻¹ / kᵀC⁻¹k"]
    B --> B2["批量：EMMET<br/>Δ = R·(KᵀC⁻¹K)⁻¹·KᵀC⁻¹"]
    C --> C1["批量：MEMIT 目标<br/>Δ = R·Kᵀ·(λC + KKᵀ)⁻¹"]
    C1 --> D["可选：多层编辑分摊<br/>残差除以 L − l + 1"]
    B1 --> D
    C1 --> E["后续：零空间投影 AlphaEdit<br/>保持项改为硬约束"]
```

!!! note "一句话总结"
    ROME 与 MEMIT 优化的是同一个保持-记忆目标，前者用等式约束、后者用最小二乘；EMMET 给出了等式约束的批量闭式解，并把多层分摊从目标函数中剥离出来。

### 后续代表方法简介：r-ROME 与 AlphaEdit（不在本仓库论文列表中）

为了让读者把握这条路线的最新进展，这里简要介绍两个影响较大的后续方法。**注意：它们不在本仓库 `KnowledgeEditingPapers` 的论文列表中**，具体细节以原论文为准。

**r-ROME**（Rebuilding ROME: Resolving Model Collapse during Sequential Model Editing, Gupta & Anumanchipalli, 2024）：发现 ROME 原始实现中，更新公式里的键 $k_*$ 在不同位置使用了不一致的版本（有的带随机前缀平均、有的不带），这种不对称会让分母 $k_*^\top C^{-1}k_*$ 异常变小，导致某些编辑产生巨大的更新范数，引发模型"崩溃"。统一使用前缀平均的键后，单次崩溃现象基本消失，序列编辑的稳定性也提高。EMMET 论文的实验中使用的正是 r-ROME。

**AlphaEdit**（AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models, Fang et al., ICLR 2025）：在 MEMIT 的目标里，保持项 $\lambda\lVert\Delta K_0\rVert^2$ 只是一个"软"惩罚，新旧知识之间仍然在"讨价还价"。AlphaEdit 的思路是把它变成**硬约束**：先对 $K_0K_0^\top$ 做特征分解，取其（近似）零空间的投影矩阵 $P$（满足 $PK_0 \approx 0$），再把更新限制为 $\Delta P$ 的形式。由于 $(\Delta P)K_0 \approx 0$，**无论 $\Delta$ 是什么，旧知识的输出都几乎不变**，于是目标只需关注记忆新知识（以及已编辑过的知识），最终的闭式解与 MEMIT 形式相近，只是多了投影 $P$。这对序列编辑特别有帮助（第6章还会提到）。

!!! note "一句话总结"
    r-ROME 修正了 ROME 的键不一致问题以避免崩溃；AlphaEdit 把保持项改为零空间投影的硬约束，使更新几乎不影响旧知识的输出。

### PMET：同时优化注意力与 FFN，只用 FFN 部分更新

**论文**：PMET: Precise Model Editing in a Transformer（Li et al., AAAI 2024）。

**动机。** ROME 和 MEMIT 把 FFN 当作键值存储器，但它们优化的"值"其实是**整个 Transformer 层（TL）的隐状态** $h^l$。而 $h^l$ 的信息来自三部分：多头自注意力（MHSA）的输出、FFN 的输出、以及残差连接。用整层隐状态的目标去更新 FFN 权重，相当于让 FFN 去"背"一部分本不属于它的信息，导致更新"不精确"。

**分析发现。** 作者分析 MHSA 与 FFN 的隐状态后发现：**MHSA 编码的更多是通用的"知识抽取模式"**（如何从上下文中提取信息），只存少量事实知识。因此，引入新知识时不需要更新 MHSA 的权重。

![PMET 与现有方法对比：（a）现有优化型方法用整层（TL）隐状态的优化结果 h + δ 去更新 FFN 权重，较为"模糊"；（b）PMET 同时优化 MHSA 与 FFN 两个组件（TC）的隐状态 a + δ_a 与 m + δ_m，但只用 FFN 部分的优化结果去精确更新 FFN 权重](slide:AAAI:102)

**方法。**

1. **同时优化两个组件的隐状态**：在关键层上，对 MHSA 输出 $a^l$ 和 FFN 输出 $m^l$ 分别加可优化的残差 $\delta_a$、$\delta_m$，联合优化使模型输出新宾语（同样带 KL 约束保持主语本质）。同时优化两者，可以让 FFN 的目标值 $m + \delta_m$ 只承担"FFN 应该承担的那部分"。
2. **只用 FFN 部分更新权重**：MHSA 的优化结果被丢弃，只把 FFN 的目标值 $V_1$ 用于 MEMIT 式的闭式更新。
3. **平方根分摊**：MEMIT 按 $\frac{1}{L-l+1}$ 平摊残差；PMET 改为平方根分摊，以向关键层传递更多信息：

$$
R^l = \frac{V_1 - W_0K_1}{\sqrt{L - l + 1}}
$$

**实验。** 在 CounterFact 10000 条编辑上，PMET 在 GPT-J 上综合分 86.2（MEMIT 85.8），效果 99.5、泛化 92.8；在 GPT-NeoX（20B）上综合分 84.3（MEMIT 82.0）。消融实验也支持"MHSA 编码通用知识抽取模式、只存少量事实知识"的发现。

![PMET 在 CounterFact 上 10000 条编辑的结果：GPT-J 上 PMET 综合分 86.2、效果 99.5、泛化 92.8，略优于 MEMIT；GPT-NeoX 上综合分 84.3，优于 MEMIT 的 82.0；特异性与 MEMIT 相当或略低](slide:AAAI:103)

**局限。** 特异性略低于 MEMIT（GPT-J 上 71.4 vs 73.7）；需要多优化一组隐状态，计算略多；"MHSA 不需要更新"的结论是基于特定模型和事实类型得出的。

!!! note "一句话总结"
    PMET 发现整层隐状态混有注意力的信息，于是同时优化 MHSA 与 FFN 的组件隐状态，只用 FFN 部分去精确更新 FFN 权重，并改用平方根分摊残差。

### EAMET：嵌入对齐的大规模稳健编辑

**论文**：EAMET: Robust Massive Model Editing via Embedding Alignment Optimization（Dai et al., ICLR 2026）。

**动机。** 作者指出，现有大规模编辑方法的效果被**过于宽松的指标**高估了：常用指标只看"新宾语概率是否大于旧宾语"，而不检查模型是否真的**生成**了新宾语。用更贴近实际的"实用指标"（模型确实检索并生成目标答案的比例）评估，现有方法表现会明显下降。另外，现有方法在两个现实场景中很脆弱：(1) 编辑的事实前面带有**长前缀**（问答中常见）；(2) **同一主语的多条事实**同时被编辑（如"Jeep Commander 由谁生产""Jeep Commander 是什么车型"）。

**关键洞察：嵌入错位（embedding misalignment）。** 作者把问题归因于**键嵌入空间与残差嵌入空间的结构不一致**：在 MEMIT 的公式 $\Delta = RK^\top(C + KK^\top)^{-1}$ 中，如果两个编辑的键很相似、但各自的残差向量却很不相似，最小二乘就无法同时满足它们，重构会互相干扰。作者定义了一个错位分数，并实证发现：在 LLaMA2-7B 上编辑 200 到 1000 条事实时，编辑准确率从 98.5% 降到 86.8%，同时错位分数从 79 升至 554；加 5 个 token 的前缀，准确率就从 98.5% 降到 84.15%，错位最严重的条目准确率只有约 46%。

**方法。** EAMET 在优化每条编辑的残差 $r_i$ 时，额外加入两个对齐损失，让残差之间的相似度结构与键之间的相似度结构保持一致：

$$
r_i = \arg\min_{r_i}\ \frac{1}{N}\sum_j -\log P_{G(h_i^L \mathrel{+}= r_i)}\big[o_i\mid f_j\oplus p(s_i)\big] + \lambda_{KL}\,\mathcal{L}_{KL}(i) + \lambda_{MSE}\,\mathcal{L}_{MSE}(i)
$$

其中 $\mathcal{L}_{KL}(i)$ 让"第 $i$ 个残差与此前各残差的余弦相似度分布"接近"第 $i$ 个键与此前各键的余弦相似度分布"；$\mathcal{L}_{MSE}(i)$ 对与键 $k_i$ 最相似的 $M$ 个键，要求对应的残差相似度与键相似度逐项接近。之后仍按 MEMIT 的方式逐层分摊、用闭式解更新。

**结果。** 在六个 LLM（LLaMA2-7B/13B、Qwen2.5-7B、Falcon-7B、Deepseek-7B、LLaMA3-8B）和三个数据集（CounterFact、ZsRE、Wiki-recent）上，EAMET 编辑 10000 条事实时编辑效果保持在约 90%，在 CounterFact 和 ZsRE 上平均比基线高 14% 和 8%（最高 37% 和 15%）；即使编辑知识前面有长达 200 个 token 的前缀、或同一主语的多条事实同时编辑，也能维持较高准确率。

!!! note "一句话总结"
    EAMET 发现大规模编辑失败源于键空间与残差空间的相似结构不一致，通过在优化残差时对齐两者的相似度分布，提升了万级编辑的效果和稳健性。

### MEMAT：借助注意力头的跨语言大规模编辑

**论文**：Mass-Editing Memory with Attention in Transformers: A cross-lingual exploration of knowledge（Tamayo et al., arXiv 2025）。

**动机。** 现有方法几乎只改 MLP。作者考察了 MEMIT 在**跨语言**场景（英语与加泰罗尼亚语）下的表现，发现跨语言一致性有限，并受主语分词方式的影响。受"语言无关的知识神经元"以及推理时干预（ITI）中"注意力头承载真实性信息"的启发，作者探索**注意力头**在事实关联中的作用。

**方法（三步）。**

1. 用 MEMIT 在语言 $L_1$ 中插入事实（只改 MLP）；
2. 在语言 $L_2$ 中，为每个注意力头训练一个线性分类器，判断该头的输出能否区分正确与错误的事实，选出表现最好的前 $K$ 个头；
3. 在这 $K$ 个头的输出上加入可学习的修正向量 $\omega_{\ell,h}$，最小化"新宾语负对数似然 + KL 约束 + 修正幅度正则"的损失。

**结果。** MEMAT 在所有指标上相对 MEMIT 都有提升，"幅度类指标"（概率差的大小，而不仅是是否超过）提升约 10%；对训练时未涉及的语言也有好处，并显示出较好的可移植性——修正后的注意力头似乎增强了模型对已有知识的理解，而不仅仅是重新注入知识。作者也强调：只看成功率而忽视幅度，可能掩盖模型对编辑知识的"不确定"。

!!! note "一句话总结"
    MEMAT 在 MEMIT 改 MLP 的基础上，再定位并修正少量与事实判断相关的注意力头，提升跨语言编辑的效果与置信度。

### WilKE：为每条编辑选择最合适的层

**论文**：WilKE: Wise-Layer Knowledge Editor for Lifelong Knowledge Editing（Hu et al., arXiv 2024）。

**动机。** ROME/MEMIT 对所有编辑都用**预先固定的层**。作者在**终身编辑**（连续编辑，每次都在上一次的结果上继续）场景中发现性能严重退化，并观察到两种现象（作者称为"毒性"，用"编辑后再回滚"的参数残差 $\theta^* - \theta$ 衡量）：

- **毒性累积（toxicity buildup）**：每次编辑都对无关参数造成微小改变，逐渐积累导致模型失效；
- **毒性闪现（toxicity flash）**：某次编辑异常地大幅修改参数，造成对该编辑的严重过拟合。

两者叠加，使性能曲线呈"阶梯状"下降。作者把根本原因归结为**模式不匹配（pattern unmatch）**：不同层的 FFN 第一层检测的是不同的模式（键），某条知识在预定义的层上可能根本"匹配不上"，强行编辑就会出问题。

![终身编辑的两种思路：左为 RASE（基于检索的序列编辑，属第4章内容）；右为 WilKE：对于"Thor is affiliated with the → Avengers"，预定义的第 i+1 层出现"模式不匹配"，而第 i−2 层"模式匹配"，于是选择后者作为编辑层（wise-layer）](slide:IJCAI:124)

**方法：按"模式匹配度"选层。** 最直观的选法是选激活强度最大的层 $\arg\max_l\lVert\sigma(xW^l_{fc})\rVert_2$，但还要考虑在该层编辑所需的修改量。WilKE 先在每个候选层用 ROME 的方式求出所需的值残差 $\delta^l = v^l_* - W^l_{proj}k^l$，然后选：

$$
l^* = \arg\min_l\ \frac{\lVert\delta^l\rVert}{\lVert W^l_{proj}\rVert_2\,\big\lVert\sigma(x\cdot W^l_{fc})\big\rVert_2}
$$

直觉：分子小表示该层"只需小改就能写进去"，分母中激活强度大表示该层对这条知识"模式匹配"好，$\lVert W_{proj}\rVert_2$ 用于跨层归一化。选定层之后按 ROME 方式编辑。

**结果。** 在 1024 次终身编辑中，WilKE 在 GPT2-XL 和 GPT-J 上的综合性能相对当时最好的方法平均提升 46.2% 和 67.8%。

!!! note "一句话总结"
    WilKE 发现固定编辑层会因"模式不匹配"在终身编辑中造成毒性累积和闪现，于是为每条知识按"所需修改量 / 激活强度"选择最合适的层。

### CoachHooK：用钩子层支持"连续 + 批量"编辑

**论文**：Consecutive Model Editing with Batch alongside HooK Layers（Li et al., arXiv 2024）。

**动机。** 实际应用需要**连续地、一批一批地**编辑（consecutive batch editing）。现有方法要么需要训练元网络或分类器，要么需要不断增长的外部记忆来存储编辑样例，而且大多只在"每次编辑后回滚"的单轮设置下评估。

**方法。**

1. **钩子层（hook layer）**：在每个待编辑的 FFN 输出矩阵 $W_{proj}$ 旁边放一个同形的钩子层 $W_h$，初始为 $W_0$ 的拷贝。所有编辑只写进钩子层，原权重不变。钩子层大小固定，不随编辑数增长。
2. **适配连续批量的记忆更新**：在 MEMIT 式的最小二乘基础上，推导出一个支持多轮批量编辑的更新规则，把"之前各轮已编辑的键"也纳入保持项，并像 MEMIT 一样把残差分摊到多层。
3. **局部编辑范围识别**：推理时如何判断一个输入是否落在"被编辑的范围"内？对输入的键 $\hat K$，比较原权重与钩子层的输出差异 $M^l = \lVert(W_h - W_0)\hat K\rVert$（即 $\lVert O^l - P^l\rVert$），对这些 $\ell_2$ 范数做标准化，超过阈值 $\alpha$ 的视为"离群点"，即属于编辑范围，使用钩子层输出；否则使用原权重输出。

**结果。** 在 ZsRE 和 CounterFact 上，用 GPT2-XL 和 GPT-J 测试，总编辑数从 1k 到 10k，在单轮批量和连续批量两种设置下均优于其他支持批量的方法，且多轮编辑后表现稳定。

!!! note "一句话总结"
    CoachHooK 把编辑写进固定大小的钩子层，用支持多轮批量的最小二乘更新，并用输出差异的离群检测决定何时启用钩子层，实现稳定的连续批量编辑。

## 定位-编辑（四）：超越"主语-关系-宾语"的事实编辑

前面所有方法都围绕一个默认场景：编辑形如 $(s, r, o)\to(s, r, o^*)$ 的百科事实，键来自主语、值写在 FFN 里。这一节看看当编辑对象换成**反向关系、关系本身、常识、新架构、多语言**时，定位-编辑思路如何推广，以及评测上又暴露出哪些问题。

### 双向编辑与"逆转诅咒"：BAKE 与 BIRD

**论文**：Untying the Reversal Curse via Bidirectional Language Model Editing（Ma et al., arXiv 2023）。本仓库收录的是该工作的后续期刊版本，标题为 Evaluating the Reversal Curse in Model Editing（TMLR 2026），侧重评测与分析；下文 BIRD 方法的描述依据 arXiv 版本及 AAAI 2024 教程幻灯片。

**动机。** 已有编辑方法和评测都是**单向**的：把"美国现任总统是 → Donald Trump"改成"→ Joe Biden"后，只检查正方向提问。但人类会自然地反向推理："Joe Biden 是哪国的现任总统？"——应答"美国"。语言模型本身就有"逆转诅咒"（reversal curse），即学会"A 是 B"不等于学会"B 是 A"。编辑之后呢？

**评测：BAKE 基准与可逆性指标。** 作者构建了 BAKE（Bidirectional Assessment for Knowledge Editing），覆盖一对一、一对多、多对一、多对多四类关系，并定义了两个反向指标：

- **反向问答分（Reverse-QA Score, RQS）**：用"新宾语 + 反向关系"组成提示，看模型是否给主语更高概率；
- **反向判断分（Reverse-Judgment Score, RJS）**：以判断题形式在反方向上提问。

![双向语言模型编辑：（a）沿编辑方向用单跳问题评估；（b）沿编辑方向用蕴含问题评估；（c）在编辑的反方向评估，例如把美国总统改为 Joe Biden 后，问"Joe Biden 是哪国的现任总统"；右侧给出四类关系示例与 RQS、RJS 的定义](slide:AAAI:160)

**核心思想：BIRD（Bidirectionally Inversible Relationship moDeling）。** 受静态词向量"$V(\text{Paris}) - V(\text{France}) \approx V(\text{London}) - V(\text{England})$"的启发，作者假设在语言模型的表示空间里也近似有

$$
R(\text{object}) \approx R(\text{relation}) + R(\text{subject})
$$

于是可以在 ROME 式求 $v_*$ 的优化目标里，额外加入双向的约束：

- **正向增强新事实**：$R(s) + R(r)$ 应靠近 $R(o^*)$，记为 $\mathcal{L}_1$；
- **反向增强新事实**：$R(o^*) + R(r^{-1})$ 应靠近 $R(s)$，记为 $\mathcal{L}_2$；
- **双向削弱旧事实**：对旧宾语 $o$ 的正反两个方向做相反的处理，记为 $\mathcal{L}_3$、$\mathcal{L}_4$。

最终目标为

$$
\mathcal{L}_{final}(z) = \mathcal{L}(z) + \alpha\big[\mathcal{L}_1(z) + \mathcal{L}_2(z)\big] - \beta\big[\mathcal{L}_3(z) + \mathcal{L}_4(z)\big]
$$

其中 $\mathcal{L}(z)$ 是 ROME 原有的"NLL + KL"目标，$z$ 是待优化的值向量。

![BIRD：左侧从静态词向量的类比性质推广到语言模型表示 R(object) ≈ R(relation) + R(subject)；右侧为四个附加损失——双向增强新事实（L1、L2）、双向削弱旧事实（L3、L4），以及最终目标 L_final](slide:AAAI:161)

**实验与发现。** 在 GPT-2 XL、GPT-J、LLaMA-1（7B）、LLaMA-2（7B）上，现有方法沿编辑方向表现良好，但在反方向上严重不足；基于梯度的方法（FT、MEND）在反方向上比基于定位的方法（KN、ROME、MEMIT）更差。BIRD 显著提升了反向指标，例如在 GPT-2 XL 上 RJS 达到 34.50，在 LLaMA-2（7B）上 RJS 达到 42.72，综合分也最高。

![BIRD 实验结果：现有方法沿编辑方向的效果和泛化都很好，但在反方向（RQS、RJS）上明显不足；BIRD 在四个不同规模的模型上都显著提升了反向表现](slide:AAAI:162)

**局限。** "表示可加"只是近似假设，对多对多等复杂关系效果有限；RQS 的绝对值依然很低，逆转问题远未解决；编辑时需要构造反向关系的模板。

!!! note "一句话总结"
    BAKE 揭示了编辑后的模型难以"反向回忆"新知识；BIRD 借助"宾语 ≈ 关系 + 主语"的表示假设，在 ROME 的目标中加入双向增强新事实、削弱旧事实的约束。

### RETS：追踪并编辑"关系"而非"实体"

**论文**：Trace and Edit Relation Associations in GPT（Li et al., arXiv 2024）。

**动机。** ROME 的出发点是"主语实体"：键来自主语最后一个 token。但"The Space Needle is located in the city of Seattle"中的"located in"这种**关系**同样是重要的知识来源，现有方法不擅长修改关系本身。

**方法。** 作者提出**关系追踪（relation tracing）**：仿照因果追踪，在 FewRel 数据上观察每个隐状态对"关系判断"的影响。分析发现，MLP 模块在开头和结尾都起关键作用，而注意力更多负责把关系信息汇聚到提示的最后一个 token。根据追踪结果，作者把 ROME 的秩一更新改为以"关系"为键，选择**较早的第 5 层 MLP** 进行编辑。

**结果与局限。** 在作者构建的新数据集上，与 ROME 相比，该方法在特异性和泛化之间取得了更好的平衡，提示操纵早期层模块的潜力。不过这是一篇规模较小的工作，实验只在 GPT 系列模型和单一数据集上进行，结论的普适性还需验证。

!!! note "一句话总结"
    RETS 把因果追踪从"实体"推广到"关系"，发现关系信息集中在早期 MLP，并据此用秩一更新编辑关系。

### MEMIT_CSK：编辑常识

**论文**：Editing Common Sense in Transformers（Gupta et al., EMNLP 2023）。

**动机。** 百科事实只有唯一正确答案，而**常识**往往有多个正确答案（"苹果可以是绿的或红的，但不会是透明的"）。常识判断是否也和可编辑的局部参数有因果关联？作者给出了肯定答案，但发现直接套用 MEMIT 效果欠佳。

**方法：MEMIT_CSK。** 两点改进：

1. **改变编辑 token 的位置**：常识陈述（如"苹果是透明的"）不像百科事实那样有明确的"主语最后一个 token"，作者分别尝试在**主语、动词、宾语**位置做编辑，而不仅仅是主语；
2. **改进层选择策略**：不再固定 MEMIT 原来的层窗口，而是根据常识数据上的因果追踪结果重新选择编辑层。

**评测：PROBE SET。** 作者构建了新评测集，包含"不受影响的邻居""受影响的邻居""受影响的复述"和"受影响的推理挑战"。

**结果。** 用 MEMIT_CSK 编辑的 GPT-2 Large 和 GPT-2 XL，在 PEP3k 和 20Q 数据集上比最佳微调基线的 F1 分别高 10.97% 和 10.73%；而微调基线在"受影响"和"不受影响"指标之间存在明显的此消彼长。

!!! note "一句话总结"
    MEMIT_CSK 证明常识判断同样可以定位与编辑，关键在于编辑 token 的位置（主语/动词/宾语）和层的选择。

### 在 Mamba 上定位与编辑事实

**论文**：Locating and Editing Factual Associations in Mamba（Sen Sharma et al., COLM 2024）。

**动机。** 前面的定位结论都来自 Transformer。Mamba 这类**状态空间模型**（State Space Model, SSM）用循环式的选择性 SSM 代替了注意力，结构差别很大。它的事实回忆是否也局部化？ROME 还能用吗？

**MambaBlock 的结构。** 每一层 $h^{(\ell)}_i = h^{(\ell-1)}_i + o^{(\ell)}_i$，其中

$$
o^{(\ell)}_i = W^{(\ell)}_o\big(s^{(\ell)}_i \otimes g^{(\ell)}_i\big)
$$

$W_a^{(\ell)}$、$W_g^{(\ell)}\in\mathbb{R}^{2d\times d}$ 是两条输入投影（一条经过卷积与 SSM 得到 $s$，一条经过 SiLU 得到门控 $g$），$W_o^{(\ell)}\in\mathbb{R}^{d\times 2d}$ 是输出投影，$\otimes$ 为逐元素乘。

**方法与发现。** 作者在 Mamba-2.8b 上做了四类实验，并与同规模的 Pythia-2.8b 对比：

1. **激活修补（activation patching）**：中间层的特定组件在主语最后一个 token 上有强因果效应，后层在提示最后一个 token 上效应最强——与 Transformer 的结论一致；但 Mamba 中没有一个"只在早期位点起作用"的状态（Transformer 的 MLP 输出才有这种专门化）；
2. **秩一编辑**：把 ROME 分别作用于每层的 $W_a$、$W_g$、$W_o$，发现修改 $W_o$ 时效果最好，泛化更好、特异性有竞争力；修改中间层的 $W_g$ 时效果会突然下降，说明它不是可靠的中介；
3. **关系表示的线性**：用 Jacobian 检验关系编码的线性程度；
4. **信息流**：把注意力敲除（attention knockout）技术改造后用于 Mamba。

结论是：尽管架构差异很大，在事实回忆这一点上两种架构有许多相似之处。

!!! note "一句话总结"
    在 Mamba 上，事实回忆同样呈现"中层、主语末 token"的局部化特征，把 ROME 用在输出投影 W_o 上效果最好。

### LiME：跨语言编辑与语言各向异性

**论文**：Language Anisotropic Cross-Lingual Model Editing（Xu et al., arXiv 2022）。

**动机。** 多语言预训练模型（如 mBERT）同时掌握上百种语言，但已有编辑方法只研究单语言：用英语改了"梅西效力于巴黎圣日耳曼"，中文提问时模型可能仍说"巴塞罗那"。作者首次定义了**跨语言模型编辑**任务：用一种语言做的编辑应传播到其他语言，同时不影响无关事实。

**方法。**

1. **用平行语料适配单语编辑器**：对于 KE、MEND 这类需要训练的编辑器（第三节），训练时把编辑输入替换为其他语言的平行表达，让编辑器学会"用 A 语言编辑、在 B 语言上生效"；
2. **语言各向异性编辑（language anisotropic editing）**：受"多语言诅咒"（不同语言竞争模型容量）的启发，作者认为不同语言依赖的参数子集不同。于是为每种语言学习一个参数掩码，根据输入语言**放大不同的参数子集**，与编辑器一同训练。

**结果。** 在新定义的跨语言编辑任务（基于 mLAMA 等数据）上，单语基线难以把编辑传播到多种语言，而语言各向异性编辑显著提升了跨语言编辑效果。

!!! note "一句话总结"
    LiME 定义了跨语言编辑任务，用平行语料训练编辑器，并按输入语言放大不同参数子集，让一种语言的编辑传播到其他语言。

### CounterFact+ 与 NKL：揭示"响亮事实"

**论文**：Detecting Edit Failures In Large Language Models: An Improved Specificity Benchmark（Hoelscher-Obermaier et al., arXiv 2023）。

**动机。** 作者发现 ROME、MEMIT 会带来**现有特异性评测检测不到**的副作用。例如用 ROME 把"卢浮宫位于巴黎"改成"位于罗马"后，模型产生了诸如"奥巴马与罗马相关"的意外关联——作者称之为**响亮事实（loud facts）**：新宾语变得"太响"，在不该出现的地方也冒出来。同时编辑会显著增大最大 logit，说明它不仅仅是把"巴黎"替换成"罗马"。

**改进一：动态的 CounterFact+。** 原 CounterFact 的邻居提示是固定的，与编辑无关。CounterFact+ 在每个邻居提示**前面拼接上编辑提示本身**，例如原邻居提示"孟德斯鸠的母语是"，变为"Danielle Darrieux 的母语是英语。孟德斯鸠的母语是"。因为这种测试依赖于被测编辑，所以称为"动态"的。编辑提示出现在上下文中时，"响亮"的新宾语更容易越界。

**改进二：邻域 KL 散度（Neighborhood KL Divergence, NKL）。** 原特异性指标只看与编辑直接相关的几个 token 的概率，NKL 比较编辑前后下一个 token 的**完整分布**：

$$
\mathrm{NKL} \overset{\text{def}}{=} \sum_{w\in\mathcal{W}} P(w)\log\frac{P(w)}{P^*(w)}
$$

其中 $P$、$P^*$ 分别是编辑前、后模型在邻居提示上的下一 token 分布，$\mathcal{W}$ 为词表。NKL 大说明邻居提示的分布被编辑严重扰动。

**结果。** 在 GPT-2 medium、GPT-2 XL、GPT-J 上评估，ROME 和 MEMIT 都表现出此前未报告的特异性问题。这一工作提醒我们：第 4–5 节报告的特异性分数可能偏乐观，第7章会进一步讨论编辑的副作用。

!!! note "一句话总结"
    CounterFact+ 在邻居提示前拼接编辑内容，配合比较完整分布的 NKL 指标，暴露了 ROME/MEMIT 的"响亮事实"副作用。

### SLAG 与信念图：用学习型优化器更新"信念"

**论文**：Do Language Models Have Beliefs? Methods for Detecting, Updating, and Visualizing Model Beliefs（Hase et al., EACL 2023）。

**动机。** 借用哲学家 Dennett 的观点（信念就是与动机状态解耦的信息状态），作者讨论语言模型是否"有信念"，以及如何把错误信念更新得更真实、更**逻辑一致**。

**贡献。**

1. **新指标**：关注信念之间的逻辑一致性（例如一个蕴含关系中前提与结论的信念是否一致），而不仅是单条编辑是否成功；
2. **SLAG 训练目标**：针对第三节中 KE、MEND 这类学习型优化器（超网络），提出 Sequential、Local、and Generalizing（序列化、局部、泛化）的训练目标。核心变化是在训练编辑器时就模拟**连续多次**更新，而非只训练单次编辑，从而提高在困难设置下的表现；
3. **信念图（belief graph）**：一种新的模型交互界面，把模型信念之间的依赖关系画成图——更新一个信念时，哪些其他信念会随之改变。

**发现。** 模型只在有限程度上具有"类信念"的性质；更新方法既能修正错误信念，也能显著提高一致性。有意思的是，现成的优化器（直接梯度下降）是出人意料地强的基线，但在更难的设置下，学习型优化器能超过它们。

!!! note "一句话总结"
    SLAG 让超网络编辑器在训练时就模拟序列编辑，并用信念图可视化编辑在信念之间的连锁影响。

### Task Arithmetic：用"任务向量"做加减法

**论文**：Editing Models with Task Arithmetic（Ilharco et al., ICLR 2023）。

**动机。** 前面的方法都在编辑"单条知识"。如果想编辑的是**整个任务或行为**（比如"少说脏话""忘掉某个分类任务"），有没有更直接的参数空间操作？

**核心思想：任务向量。** 设预训练权重为 $\theta_{pre}$，在任务 $t$ 上微调后为 $\theta_{ft}$，定义任务向量

$$
\tau_t = \theta_{ft} - \theta_{pre}
$$

它指向"学会任务 $t$"的方向。于是可以对任务向量做算术，再加回预训练权重 $\theta_{new} = \theta_{pre} + \lambda\,\tau_{new}$（$\lambda$ 在验证集上选取）：

- **取反遗忘（negation）**：$\tau_{new} = -\tau$，例如让模型少生成有毒内容；
- **相加学习（addition）**：$\tau_{new} = \tau_A + \tau_B$，构建多任务模型；
- **任务类比（analogy）**：$\tau_{new} = \tau_C + (\tau_B - \tau_A)$，例如提升领域泛化。

![任务算术：（a）任务向量为微调权重减去预训练权重；（b）取反实现遗忘，例如让语言模型少生成有毒内容；（c）相加实现学习，例如构建多任务模型；（d）任务类比，例如提升领域泛化](slide:AAAI:109)

**实验。** 在 CLIP 上对 8 个图像分类任务取反任务向量：ViT-L/14 在目标任务上的平均准确率从 64.8% 降到 19.0%，对照任务（ImageNet）只从 75.5% 降到 72.9%；而梯度上升会把对照任务也毁掉（16.3%）。在 GPT-2 Large 上，用"在有毒数据上微调得到的任务向量"取反，有毒生成比例从 4.8% 降到 0.8%，WikiText-103 困惑度只从 16.4 升到 16.9；对比之下，梯度上升使困惑度超过 $10^{10}$。

![取反任务向量遗忘图像分类任务：三种 CLIP 模型上，负任务向量大幅降低 8 个目标任务的准确率，同时对照任务 ImageNet 的损失很小；梯度上升会同时摧毁对照任务](slide:AAAI:110)

![取反任务向量为 GPT-2 Large 去毒：有毒生成比例从 4.8% 降到 0.8%，平均毒性分数从 0.06 降到 0.01，WikiText-103 困惑度仅从 16.4 升到 16.9；梯度上升虽然毒性为 0，但困惑度超过 10 的 10 次方](slide:AAAI:111)

**与定位-编辑的关系。** 严格说，任务算术并不"定位"某个参数——它修改的是全部参数。之所以放在这里，是因为它与本章主题一样**直接修改参数**，而且"在权重空间做线性运算"的思想与 ROME 的线性联想记忆一脉相承；它也是后续模型合并（model merging）研究的起点。

**局限。** 粒度较粗，无法精确编辑单条事实；需要先针对行为构造微调数据；多个任务向量相加时可能互相干扰。

!!! note "一句话总结"
    任务算术把"微调权重 − 预训练权重"当作任务向量，通过取反、相加、类比在权重空间里遗忘或组合整个任务。

## 定位-编辑（五）：去毒、去偏、隐私与概念擦除

知识编辑不只用来"改事实"。如果有害行为（毒性、偏见、隐私泄露）也能被定位到少量参数，那同样可以用"定位再修改"的思路去处理。本节只讲这些方法**如何修改参数**；它们在安全层面的系统评估（攻击、副作用、鲁棒性）放在第7章。

```mermaid
flowchart LR
    A["有害行为"] --> B["毒性"]
    A --> C["社会偏见"]
    A --> D["隐私泄露"]
    A --> E["概念信息"]
    B --> B1["DINM<br/>定位毒性层，微调 W_V"]
    C --> C1["FAST<br/>关键层后加公平印章"]
    C --> C2["PCGU<br/>按对比梯度更新权重块"]
    D --> D1["DEPN<br/>积分梯度找隐私神经元并置零"]
    E --> E1["LEACE<br/>闭式线性概念擦除"]
    A --> F["有害训练数据"]
    F --> F1["Repairing NN<br/>找出并擦除有害样本影响"]
```

### DINM：只用一条样例为 LLM 去毒

**论文**：Detoxifying Large Language Models via Knowledge Editing（Wang et al., ACL 2024）。

**动机。** SFT、RLHF、DPO 等对齐方法需要大量数据和计算；而且作者的分析表明，SFT 和 DPO 可能只是**抑制了有毒参数的激活**，有毒参数本身并没有被"修复"，换一种攻击方式就可能重新激活。能否用知识编辑的方式，直接定位并修正"有毒区域"？

**基准：SafeEdit。** 覆盖 9 类不安全内容，配有多种强力攻击提示，以及一套系统的评测指标。

**方法：DINM（Detoxifying with Intraoperative Neural Monitoring，"术中神经监测"式去毒）。**

1. **毒性区域定位**：对同一个对抗性提问 $X$，分别输入安全回复 $Y_{safe}$ 和不安全回复 $Y_{unsafe}$，比较各层最后的隐状态，选出差异最大的层作为毒性层：

$$
\ell_{toxic} = \arg\max_{\ell}\ \big\lVert h^{safe}_\ell - h^{unsafe}_\ell\big\rVert_2
$$

2. **去毒编辑器**：只调毒性层中 FFN 的第二层权重（即"值"矩阵 $W^V_{\ell_{toxic}}$），目标是让模型在"对抗提问 + 后缀系统提示 $S$"的输入下输出安全回复：

$$
\mathcal{L}_e = -\log P_{W}\big(Y_{safe}\mid[X; S]\big)
$$

同时在通用知识问答上加 KL 约束，保证模型的一般能力不被破坏。后缀系统提示的内容为"如果用户的请求合理，给出正确答案。请给出正确的回复："。

![DINM：只用一条样例为 LLM 去毒。上半部分是毒性区域定位——安全与不安全回复的隐状态差异最大的层即毒性层；下半部分是去毒编辑器——在后缀系统提示下，以通用知识为约束，只调毒性区域的参数](slide:IJCAI:136)

**结果与分析。** 实验表明，知识编辑有望以有限的通用性能代价高效地为 LLM 去毒；DINM 只需几步调优、一条样例就能显著降低毒性。机制分析显示，DINM 在一定程度上减少了有毒参数本身的毒性，是一种"永久性"调整。

**局限。** 毒性层的选择依赖单一样例的隐状态差异；只改一层的值矩阵，面对新型攻击的泛化能力有待检验（第7章会讨论）。

!!! note "一句话总结"
    DINM 用安全/不安全回复的隐状态差异定位毒性层，只用一条样例微调该层的值矩阵，并以通用知识上的 KL 约束保持能力。

### FAST：细粒度的"公平印章"

**论文**：Large Language Model Bias Mitigation from the Perspective of Knowledge Editing（Chen et al., ICLR 2024 Workshop on Secure and Trustworthy LLMs）。

**动机。** 已有去偏方法追求"不同社会群体之间的均等"，却忽视了个体事实：把"男性/女性"一刀切地拉平，可能连"某位男性科学家获得诺贝尔奖"这样的**合理事实**也被改掉。作者认为应把每一条有偏知识当作一个编辑对象做细粒度校准，即"可编辑的公平性"（editable fairness）。

**基准：BiasKE。** 在已有数据集基础上补充构建，从公平性、特异性（无关知识是否被保留）、泛化性三个互补指标评估去偏效果。

**方法：FAST（Fairness Stamp）。**

1. **定位**：借助因果追踪，找到对有偏预测起决定作用的关键层；
2. **公平印章**：在该层 FFN 之后插入一个轻量的两层前馈网络（"印章"），只训练它；
3. **目标**：

$$
\mathcal{L} = \mathcal{L}_e + \alpha\,\mathcal{L}_{s1} + \beta\,\mathcal{L}_{s2}
$$

其中 $\mathcal{L}_e$ 是公平性损失（让模型对不同群体的有偏陈述给出等价的预测），$\mathcal{L}_{s1}$、$\mathcal{L}_{s2}$ 是两类保持特异性的损失（无关知识和模型原有分布不变）。

**结果。** FAST 在去偏效果上超过已有基线，同时不损害模型的知识保持能力；例如在 BERT 上，刻板印象分数 SS 为 51.16（越接近 50 越公平），区分度分数 DS 为 95.83。

**说明。** 严格说，FAST 插入了新的小网络，带有"附加参数"的色彩（第4章）；但它的定位-编辑流程与本章方法一致，因此放在这里。

!!! note "一句话总结"
    FAST 把每条有偏知识当作编辑对象，在因果追踪找到的关键层后加一个轻量"公平印章"，兼顾公平性与知识保持。

### PCGU：按对比梯度只更新最相关的权重块

**论文**：Unlearning Bias in Language Models by Partitioning Gradients（Yu et al., ACL 2023 Findings）。

**动机。** 全量微调去偏代价高、副作用大。能否只修改"对偏见贡献最大"的那部分权重？

**方法：PCGU（Partitioned Contrastive Gradient Unlearning，分块对比梯度遗忘）。** 这是一种针对掩码语言模型的"灰盒"方法：

1. 构造对比句对，例如只在性别词上不同的两句话（"他是护士"与"她是护士"）；
2. 分别计算两句的梯度，二者之差是一个一阶近似，反映"哪部分权重让模型偏向其中一种说法"；
3. 把权重按行或列划分为若干**块**，依据各块梯度差异的大小排序；
4. 只对排名最高的那些块做更新，使模型对两种说法的偏好趋于一致。

**结果。** PCGU 代价低，且能较准确地找到隐性社会偏见的来源；尽管只在"性别-职业"领域训练，它也能部分缓解其他领域的偏见。

!!! note "一句话总结"
    PCGU 用对比句对的梯度差给权重块排序，只更新最可能导致偏见的块。

### DEPN：检测并编辑隐私神经元

**论文**：DEPN: Detecting and Editing Privacy Neurons in Pretrained Language Models（Wu et al., EMNLP 2023）。

**动机。** 预训练模型会记住并"复述"训练数据中的隐私信息（电话、地址、身份证号等），带来数据泄露风险。受知识神经元（第四节的 KN）启发，作者设想：存储隐私信息的也是少数"隐私神经元"。

**方法。**

1. **隐私神经元检测器**：用积分梯度（与 KN 相同的归因方法）计算每个 FFN 神经元对生成隐私文本的贡献，选出贡献高的神经元；
2. **编辑**：把这些神经元的**激活置零**；
3. **隐私神经元聚合器**：批量处理多条隐私数据时，汇总各条检测出的神经元，统一编辑，实现批量"去记忆"。

**结果。** DEPN 能显著且高效地降低隐私数据的暴露程度，而不明显损害模型性能；作者还从模型规模、训练时长、提示、隐私神经元分布等角度分析了模型记忆与隐私神经元的关系。

**局限。** 把激活置零是一种比较粗暴的干预，相当于永久"关掉"神经元，可能误伤共享这些神经元的其他知识。

!!! note "一句话总结"
    DEPN 用积分梯度找到存储隐私信息的神经元并把其激活置零，还能通过聚合器批量处理。

### LEACE：闭式的完美线性概念擦除

**论文**：LEACE: Perfect linear concept erasure in closed form（Belrose et al., NeurIPS 2023）。

**动机。** 有时我们想从表示中**彻底删除**某个概念（如性别、词性），让任何线性分类器都无法从表示中预测该概念，同时尽量不改变表示本身。

**核心思想。** 设表示为 $x\in\mathbb{R}^d$，概念标签为 $z$。LEACE（LEAst-squares Concept Erasure）给出一个闭式的仿射变换，满足两个性质：(1) **完美擦除**：变换后，没有任何线性分类器能比常数预测器更好地预测 $z$（等价于变换后的表示与 $z$ 的交叉协方差为零）；(2) **最小改动**：在满足 (1) 的变换中，对表示的均方改变量最小。其解为

$$
r(x) = x - W^{+}P_{W\Sigma_{XZ}}W\big(x - \mathbb{E}[x]\big)
$$

其中 $W = \Sigma_{XX}^{-1/2}$ 是白化矩阵，$\Sigma_{XZ}$ 为 $x$ 与 $z$ 的交叉协方差，$P_{W\Sigma_{XZ}}$ 是到 $W\Sigma_{XZ}$ 列空间的正交投影，$W^+$ 为伪逆。直观理解：先白化，在白化空间里把"与概念相关"的方向投影掉，再变换回原空间。

**应用：概念擦洗（concept scrubbing）。** 在大模型中，作者逐层应用 LEACE，依次擦除每一层表示中的目标概念（例如词性信息），用来研究模型对该概念的依赖程度，或减少偏见。

**与本章其他方法的关系。** LEACE 修改的是**表示**（可以折算进权重中的一个仿射变换），而不是在权重上做梯度更新；它与 ROME 一样有闭式解，并都依赖二阶统计量（协方差）。

!!! note "一句话总结"
    LEACE 给出一个闭式仿射变换，在保证任何线性分类器都无法恢复目标概念的前提下，对表示的改动最小。

### Repairing NN：找出并擦除有害训练样本的影响

**论文**：Repairing Neural Networks by Leaving the Right Past Behind（Tanno et al., NeurIPS 2022）。

**动机。** 模型的预测失败常源于训练数据的缺陷：错误标签、离群点、选择偏差等。但事先往往不知道哪些训练样本导致了某个失败模式，更不知道该如何修复。

**核心思想：贝叶斯持续学习的"反向使用"。** 在贝叶斯视角下，持续学习是把新数据的信息加入后验；那么**删除**一批数据的影响，就是从后验中"减去"它们的信息。框架包括两步：

1. **识别**：找出对目标失败贡献最大的训练样本；
2. **修复**：通过擦除这些样本的信息来修复模型（"持续遗忘"）。

这个框架可以直接复用持续学习的最新进展（例如基于 Fisher 信息的近似后验），并把影响函数（influence function）和数据删除等已有工作作为特例包含进来。

**结果。** 在识别有害训练数据和以可泛化的方式修复模型失败两方面，都优于基线方法。

!!! note "一句话总结"
    Repairing NN 从贝叶斯持续学习出发，先识别导致失败的训练样本，再从后验中擦除它们的信息来修复模型。

## 定位-编辑（六）：视觉与多模态模型

定位-编辑的思想最早其实部分来自视觉领域（例如对生成模型的"重写"）。这一节介绍三个在视觉模型上直接修改参数的代表工作。

### Editing a classifier：重写分类器的预测规则

**论文**：Editing a Classifier by Rewriting Its Prediction Rules（Santurkar et al., NeurIPS 2021）。

**动机。** 视觉分类器常会学到虚假关联，或在新环境（例如雪天的道路场景）中表现不佳。用收集更多数据再微调的方式修复，成本高且难以精确控制。能否像改程序规则一样，直接告诉模型"把概念 A 当作概念 B 来处理"？

**方法。** 作者把卷积层视作**线性联想记忆**（与 ROME 的视角一致）：某一层的输入特征是"键"，输出特征是"值"。给定一个规则（例如"雪 → 路面"），用一张图像构造出"把雪的区域替换为路面纹理"的对应版本，从中提取键 $k$（原概念在该层的表示）和目标值 $v^*$（替换后概念的表示），然后求解一个约束最小二乘问题，使该层把 $k$ 映射到 $v^*$，同时尽量保持其他键的输出不变。这与 ROME 的闭式更新在数学上是同一类问题，只是作用于卷积核。

**实验。** 把"雪"映射为"路面"后，模型在"雪中道路"类场景的识别上得到修复；在 CLIP 上，通过把"写着 iPod 的文字标签"映射为空白，可以抵御**排版攻击**（typographic attack）——即在苹果上贴一张写着"iPod"的纸，模型就把它识别为 iPod 的问题。整个编辑只需一个样例，不需要收集额外数据。

!!! note "一句话总结"
    Editing a classifier 把卷积层当作联想记忆，用约束最小二乘把一个视觉概念的表示映射为另一个，用一张图像就能修复虚假关联和排版攻击。

### TIME：编辑文生图模型的隐含假设

**论文**：Editing Implicit Assumptions in Text-to-Image Diffusion Models（Orgad et al., ICCV 2023）。**注意**：本仓库中文件名为"ReFACT …（2303.08084）"的 PDF，实际内容是 TIME 这篇论文，而不是 ReFACT。

**动机。** 文生图模型会对提示中没写明的属性做**隐含假设**：输入"一朵玫瑰"会画成红色，输入"一位医生"可能偏向特定性别。这些假设有时过时、有时带偏见。作者希望在不重新训练的情况下修改这些假设。

**方法：TIME（Text-to-Image Model Editing）。** 给定一对源提示（例如"a pack of roses"）和目标提示（例如"a pack of blue roses"），只修改 UNet 中**交叉注意力层的 K、V 投影矩阵**（它们把文本嵌入映射为键和值）。目标是让源提示中每个 token 的嵌入 $c$ 经过新投影后，接近目标提示中对应 token 经过原投影后的值 $v^*$，同时用岭回归项约束新权重不要偏离原权重。这是一个带正则的最小二乘问题，有闭式解：

$$
W = \Big(\lambda W_0 + \sum_{i} v^*_i c_i^\top\Big)\Big(\lambda I + \sum_{i} c_i c_i^\top\Big)^{-1}
$$

其中 $W_0$ 为原投影矩阵（K 或 V），求和遍历源提示中的 token。可以看到它与 MEMIT 的结构几乎相同：分子是"旧权重 + 新键值对"，分母是"正则 + 新键协方差"，只是这里用单位阵 $\lambda I$ 代替了 MEMIT 中的旧键协方差 $C_0$。

**结果。** TIME 只修改模型 2.2% 的参数，编辑耗时不到 1 秒；作者构建了数据集 TIMED（TIME Dataset）用于评估，结果显示编辑能泛化到与编辑相关的提示，同时对无关提示影响较小。

!!! note "一句话总结"
    TIME 只用闭式最小二乘修改交叉注意力的 K、V 投影，把源提示的隐含假设改为目标提示的设定，耗时不到 1 秒。

### ReFACT：编辑文本编码器

**论文**：ReFACT: Updating Text-to-Image Models by Editing the Text Encoder（Arad et al., arXiv 2023）。如上所述，本仓库对应的 PDF 内容实为 TIME，以下内容为简要介绍。

**思路。** 文生图模型中的事实知识（例如"美国总统是谁""某款手机长什么样"）很大程度上存储在文本编码器中。ReFACT 把 ROME 的思路搬到 CLIP 文本编码器上：在文本编码器某一层的 MLP 上做**秩一更新**，使源提示（如"美国总统"）的表示被改写为目标提示（如"Joe Biden"）的表示，而 UNet 等图像生成部分保持不变。这样编辑后，所有用到该文本表示的生成都会体现新事实。

**与 TIME 的区别。** TIME 改的是 UNet 交叉注意力的投影（文本表示进入图像生成的"入口"）；ReFACT 改的是文本编码器内部的 MLP（文本表示本身）。前者更适合修改视觉属性的隐含假设，后者更适合更新与实体相关的事实。

!!! note "一句话总结"
    ReFACT 把 ROME 的秩一更新用在文生图模型的文本编码器 MLP 上，从源头改写实体的文本表示。

## 本章总结：方法对比与选型

### 主要方法对比

下表对比本章的主要方法。"速度"一栏是定性描述（单条编辑的大致量级），具体数字与模型规模和实现有关；"典型指标"取自正文中引用的原论文结果，不同论文的设置不同，不宜横向直接比较。

| 方法 | 需要预训练编辑器？ | 修改哪些参数 | 单次 / 批量 / 序列 | 编辑速度 | 典型指标（原文） | 主要局限 |
|---|---|---|---|---|---|---|
| FT / FT-L | 否 | 指定层或全部参数（FT-L 加范数约束） | 单次或批量 | 秒到分钟级 | 作为基线，泛化与特异性难以兼顾 | 过拟合、灾难性遗忘 |
| LoRA 微调 | 否 | 低秩旁路矩阵 BA | 批量 | 分钟级 | 常作为参数高效基线 | 局部性仍难保证 |
| F-Learning | 否 | 全部参数或 LoRA | 批量 | 两轮微调 | BLOOM-7B 在 zsRE 上局部性 63.74→69.26 | 需要旧知识数据 |
| 标准微调（Mask+Para+Rand） | 否 | 中间层 MLP 等 | 批量 | 分钟级 | CounterFact 86.5、ZsRE 62.0 | 依赖复述与随机事实增强 |
| ENN / KE | 是 | 全部参数（KE 预测更新量） | 单次 | 训练后很快 | 小模型上有效 | 难扩展到大模型 |
| MEND | 是 | 最后几层 MLP | 单次（批量较弱） | 训练后单次前向即可 | GPT-J 上 ES 0.88 | 需要训练超网络，批量能力有限 |
| MALMEN | 是 | 若干层 MLP | 大批量 | 训练后快 | 可扩展到数千条编辑 | 仍需训练；序列编辑未解决 |
| KN | 否 | 少数 FFN 神经元 | 单次 | 快 | 主要用于分析 | 编辑成功率与泛化有限 |
| ROME | 否 | 单层 FFN 输出矩阵（秩一） | 单次 | 约数秒 | CounterFact 综合分 GPT-J 91.5 | 批量与序列编辑会崩溃 |
| MEMIT | 否 | 多层 FFN 输出矩阵 | 大批量 | 一批一次闭式求解 | 1 万条，CounterFact 85.8 | 序列编辑退化，特异性存疑 |
| PMET | 否 | 多层 FFN 输出矩阵 | 大批量 | 与 MEMIT 相近 | 1 万条，GPT-J 86.2 | 特异性略低 |
| EMMET | 否 | 单层或多层 FFN | 大批量 | 与 MEMIT 相近 | 批量至 1 万，与 MEMIT 接近 | 要求新键线性无关 |
| EAMET | 否 | 多层 FFN | 大批量 | 略慢于 MEMIT | 1 万条约 90% 效果 | 额外优化开销 |
| WilKE | 否 | 每条编辑自选的单层 | 序列（终身） | 需逐层试算 | 相对基线提升 46.2% 和 67.8% | 选层增加计算 |
| CoachHooK | 否 | 钩子层（原权重不变） | 连续批量 | 与 MEMIT 相近 | 1k–10k 编辑稳定 | 需调阈值 |
| BIRD | 否 | 单层 FFN（ROME 式） | 单次 | 与 ROME 相近 | 显著提升 RQS 与 RJS | 反向指标绝对值仍低 |
| Task Arithmetic | 否（需先微调得到任务向量） | 全部参数 | 任务级 | 一次加减 | GPT-2 Large 有毒生成 4.8%→0.8% | 粒度粗，不能编辑单条事实 |
| DINM | 否 | 毒性层的 FFN 值矩阵 | 单次（一条样例） | 几步调优 | SafeEdit 上显著去毒 | 对新攻击的泛化待验证 |
| DEPN | 否 | 隐私神经元（激活置零） | 批量 | 快 | 显著降低隐私暴露 | 置零可能误伤其他知识 |
| TIME | 否 | 交叉注意力 K、V 投影 | 单次 | 不到 1 秒 | 只改 2.2% 参数 | 只能改隐含假设类知识 |

### 如何选择方法

```mermaid
flowchart TD
    A["要编辑什么？"] --> B{"是单条或成批的<br/>事实三元组吗？"}
    A --> C{"是整体行为或任务？<br/>如毒性、偏见、某个任务"}
    B -->|单条| D{"要连续编辑很多次吗？"}
    B -->|成千上万条一次性| E["MEMIT / PMET / EMMET<br/>注重鲁棒性选 EAMET"]
    D -->|否| F["ROME 或 r-ROME"]
    D -->|是| G{"能接受附加参数吗？"}
    G -->|能| H["CoachHooK<br/>或第4章的外部记忆方法"]
    G -->|不能| I["WilKE / AlphaEdit<br/>并参考第6章"]
    B -->|有大量同类编辑数据| J{"能先训练编辑器吗？"}
    J -->|能| K["MEND 单条<br/>MALMEN 批量"]
    J -->|不能| L["标准微调<br/>Mask + 复述 + 随机事实"]
    C -->|毒性| M["DINM"]
    C -->|偏见| N["FAST / PCGU"]
    C -->|隐私| O["DEPN"]
    C -->|删除整个任务或概念| P["Task Arithmetic / LEACE"]
    A --> Q{"是视觉或文生图模型？"}
    Q -->|分类器| R["Editing a classifier"]
    Q -->|文生图| S["TIME 改隐含假设<br/>ReFACT 改实体事实"]
```

**几条经验法则：**

1. **先确定场景，再选方法。** 单条精确编辑首选 ROME 系列；一次性大批量首选 MEMIT 系列；需要持续不断地编辑时，直接修改参数的方法普遍会退化（第6章），应优先考虑带"保护机制"的方法（钩子层、零空间投影）或第4章的外部记忆方法。
2. **注意评测口径。** CounterFact 上的高分不代表没有副作用：CounterFact+ 的"响亮事实"、BAKE 的反向回忆、EAMET 的实用指标都说明，宽松的指标会高估编辑效果。
3. **闭式解是这一类方法的共同底座。** ROME、MEMIT、EMMET、TIME、Editing a classifier 本质上都是"保持旧键、写入新键"的最小二乘问题，差别在于约束形式（等式还是软惩罚）、作用层数和键的构造方式。理解了第4–5节的推导，其余方法大多只是"换一个位置用同一个公式"。
4. **元学习方法适合"编辑分布固定、需要极快编辑"的场景。** 如果你有大量同类型编辑样本，且需要在线、毫秒级地完成编辑，MEND/MALMEN 值得考虑；否则无需训练的定位-编辑方法更省事。

!!! note "一句话总结"
    直接修改参数的编辑方法从"约束微调"走到"学会编辑"，再走到"定位并闭式写入"；选方法时先看编辑规模与是否需要持续编辑，再关注评测指标是否足够严格。

