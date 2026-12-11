# 第8章 知识融合、动手实践与未来展望

前面七章，我们一直盯着"一个模型"做文章：怎样在一个大模型里找到"美国总统是谁"这条知识存在哪儿，怎样只改它、不碰别的，怎样连续改上千次还不崩。本章把视野放大一圈，回答三个收尾问题：

1. **如果手里有很多个模型，能不能把它们的知识"合"到一个模型里？** 这就是知识融合（Knowledge Fusion）。你会发现，融合与编辑在数学上是亲兄弟——它们都是"在参数空间里做加法"。
2. **怎样亲手跑通一次知识编辑？** 我们用浙江大学团队开源的 EasyEdit 工具，逐行讲解代码、输入格式、评测指标与常见坑。
3. **这个领域往哪里去？** 我们梳理 tutorial 中的"挑战与机遇"与五条 Takeaways，并对全书做一次系统复习：思维导图、方法时间线、30 道自测题和推荐阅读清单。

本章仍沿用全书的跑例：把"美国总统是谁"从"特朗普"改为"拜登"；把"埃菲尔铁塔位于巴黎"反事实地改为"罗马"；以及"梅西赢得过几次世界杯"这类会随时间过时的知识。

## 8.1 知识融合：三个臭皮匠，顶个诸葛亮

### 8.1.1 为什么要融合

开源社区里，同一个基座模型（比如 Llama-2-7B、Mistral-7B）往往被成百上千个团队各自微调：有人用数学题微调出"数学专家"，有人用代码微调出"编程专家"，有人用对话数据微调出"聊天助手"。每个模型都在某一方面变强了，但没有一个模型样样都行。一个很自然的问题是：**能不能不再花大价钱从头训练，而是把这些"专家"的长处合在一起？**

CCL2024 tutorial 用一句俗语概括了这个动机——"三个臭皮匠顶个诸葛亮"：将多个模型的参数或预测进行融合，来减轻单个模型的偏差或错误。这背后至少有三个现实理由：

- **省钱**：多任务联合训练需要把所有数据凑齐重新训练，而很多微调数据是私有的、拿不到的；融合往往只需要模型权重本身（"无数据"，data-free）。
- **省推理开销**：如果把 5 个模型都部署起来再投票，推理成本是 5 倍；如果能把 5 个模型的权重合成 1 个，推理成本不变。
- **知识互补**：不同模型在不同数据上学到的知识不一样，合在一起有望"1+1>2"。

### 8.1.2 三类策略：合并、集成、协作

综述 Merge, Ensemble, and Cooperate! A Survey on Collaborative Strategies in the Era of Large Language Models（2024）把多个大模型"一起干活"的方式分成三类，tutorial 用一张卡通图做了生动的说明。

![LLM 协作的三类策略。左（a）合并 Merging：三个各有特长的小人（戴帽子、打伞、骑滑板车）被"合成"成一个同时具备三种装备的新小人，对应把多个模型的参数合成一个模型；中（b）集成 Ensemble：三个模型分别回答"谁发现了万有引力"，给出"Isaac Newton / Newton / Isaac Newton"，再汇总成最终答案，对应在输出层面投票或加权；右（c）协作 Cooperation：一个模型求助，其他模型以对比、检查、压缩等方式分工配合。](slide:CCL:45)

我们逐一解释：

- **合并（Merge）**：在**参数空间**把多个模型合成一个模型。最终只部署一个模型，推理成本与单模型相同。它通常要求各模型**结构相同**，甚至**来自同一个初始化**（同一个基座微调而来）。本节大部分内容讲的都是合并。
- **集成（Ensemble）**：在**输出空间**融合——每个模型各自算出一个答案或一个概率分布，然后投票、平均或加权。它对模型结构几乎没有要求，但推理时要把所有模型都跑一遍。
- **协作（Cooperate）**：模型之间以更灵活的方式分工，例如一个大模型负责规划、一个小模型负责检查，或者让模型互相辩论、互相纠错。它更接近"多智能体"范式。

另一篇综述 Deep Model Fusion: A Survey（2023）则从"深度模型融合"的角度梳理了模式连通性、对齐、权重平均、集成学习等技术谱系。本节就沿着"从最朴素的平均，到越来越聪明的合并，再到概率分布层面的融合"这条线索展开。

```mermaid
flowchart TB
    A["多个模型的知识融合"] --> B["参数空间合并 Merge"]
    A --> C["输出空间集成 Ensemble"]
    A --> D["协作 Cooperate"]
    B --> B1["简单平均<br/>Model Soups"]
    B --> B2["加权平均<br/>Fisher / RegMean"]
    B --> B3["任务向量运算<br/>Task Arithmetic"]
    B --> B4["处理干扰<br/>TIES / DARE / Breadcrumbs"]
    B --> B5["先对齐再合并<br/>Git Re-Basin"]
    C --> C1["训练时融合分布<br/>FuseLLM / FuseChat"]
    C --> C2["测试时融合分布<br/>PackLLM"]
    D --> D1["分工 / 辩论 / 检查"]
```

!!! note "一句话总结"
    知识融合有三种姿势：在参数里"合成一个"（合并）、在输出上"投票"（集成）、在流程上"分工"（协作）；合并最省推理成本，但对模型"血缘"要求最高。

### 8.1.3 从直觉出发：为什么"把权重平均一下"有时竟然管用

先想一个看似荒唐的操作：拿两个神经网络，把它们对应位置的参数逐个相加除以 2，得到一个新网络。直觉上这应该是一场灾难——两个网络可能用完全不同的方式解决同一个问题，把它们的参数平均，就像把两本不同语言写的书逐字"平均"，得到的只能是乱码。

对于**两个从随机初始化独立训练的网络**，这个直觉基本是对的。但对于**从同一个预训练模型出发、各自微调的网络**，情况完全不同。原因可以用"山谷"来理解：

- 把损失函数想象成一片地形，参数是地图上的位置，损失是海拔。训练就是从某个出发点往低处走。
- 预训练模型已经站在一个很深、很宽的"大盆地"里。各个微调只是在盆地底部朝不同方向挪了一小步。
- 既然大家都在同一个盆地底部，那么两点连线上的点也大概率在盆地里——平均之后损失依然很低。

这就是**线性模式连通性**（Linear Mode Connectivity, LMC）的直觉：如果两组参数 $\theta_A$ 与 $\theta_B$ 之间的线段上损失都不会明显升高，我们就说它们线性模式连通。形式化地，定义沿线段的"损失壁垒"（barrier）：

$$
B(\theta_A,\theta_B)=\max_{\alpha\in[0,1]} \Big[ \mathcal{L}\big(\alpha\theta_A+(1-\alpha)\theta_B\big) - \big(\alpha\mathcal{L}(\theta_A)+(1-\alpha)\mathcal{L}(\theta_B)\big) \Big]
$$

其中 $\theta_A,\theta_B\in\mathbb{R}^d$ 是两组完整的模型参数（$d$ 是参数总数，大模型里是几十亿），$\mathcal{L}(\cdot)$ 是在某个数据集上的损失，$\alpha$ 是插值系数。方括号里第一项是"线段上某点的真实损失"，第二项是"两端损失的线性插值"。若 $B\approx 0$，说明连线上没有"山脊"，两个模型线性模式连通，可以直接平均。

NLPCC2024 tutorial 用一张演进图概括了模型合并的发展脉络：从早期的"初始模型合并"，到"沿训练轨迹做平均"（如随机权重平均 SWA、指数滑动平均 EMA），再到"线性模式连通性"的发现，然后是各种合并方法，最后走进大模型时代（例如 RLHF 中对多个策略做球面平均、再向初始化插值的迭代做法）。

![模型合并技术的演进脉络（改编自 Cameron Wolfe 的总结）。第一行：初始模型合并 → 沿训练轨迹平均（中图曲线展示线性插值系数从 0 到 1 时准确率的变化，两端高、中间可能出现"不稳定"的低谷）→ 线性模式连通性（右图等高线中，两个解之间的低损失通道）；第二行：各种合并方法（任务算术、模型汤、TIES 等的缩略图）→ 大模型中的模型合并（如 RLHF 后对奖励策略做球面平均，再向 SFT 初始化做线性插值并迭代）。](slide:NLPCC:33)

!!! warning "误区"
    "任何两个模型都能平均"是错的。线性模式连通性通常只在**共享预训练初始化**的模型之间成立；两个独立随机初始化训练的网络之间往往存在高损失壁垒，直接平均会崩。Git Re-Basin（见 8.1.6）就是为解决这个问题而生的。

### 8.1.4 模型汤（Model Soups）：最朴素也最有效的平均

**它要解决什么问题？** 微调大模型时，我们常常用不同的超参数（学习率、权重衰减、数据增强、训练步数……）跑很多次，然后只挑验证集上最好的一个，其余的全部丢掉。这很浪费——那些"落选"的模型也学到了有用的东西。

**最朴素的做法为什么不够好？** 第一种朴素做法是"选最好的一个"，浪费了其他模型；第二种是"集成"，把所有模型都跑一遍再平均输出，效果好但推理成本变成 $k$ 倍。

**关键洞察**：既然这些模型都从同一个预训练权重出发（处于同一个盆地），那就直接平均它们的**权重**，得到一个模型——推理成本仍是 $O(1)$。这就是 Model Soups（Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time, ICML 2022）。名字很形象：把各种"食材"（ingredients，即微调模型）丢进一锅"汤"里。

**具体怎么做**。设有 $k$ 个微调模型 $\theta_1,\dots,\theta_k$，模型函数记为 $f(x,\theta)$：

- **均匀汤（Uniform soup）**：$f\big(x,\tfrac{1}{k}\sum_{i=1}^k\theta_i\big)$，把所有权重直接平均。
- **贪心汤（Greedy soup）**：先把模型按验证集准确率从高到低排序，从最好的开始，依次尝试把下一个模型加入锅中；如果加入后（平均权重的）验证准确率不下降就保留，否则丢弃。
- **学习汤（Learned soup）**：把每个模型的混合系数当作可学习参数，在验证集上优化。

与之对比，集成是 $\tfrac{1}{k}\sum_{i=1}^k f(x,\theta_i)$，推理成本 $O(k)$。注意两者的区别只在于"平均放在函数里面还是外面"。

![模型汤方法与效果。左上表格对比了"验证集上选最好""集成""均匀汤""贪心汤""学习汤"五种方式的公式与推理成本，只有集成是 O(k)，其余都是 O(1)；左下是贪心汤算法：按验证准确率排序后逐个尝试加入，只有加入后验证准确率不下降才保留。右图横轴为 ImageNet top-1 准确率、纵轴为 5 个分布偏移数据集上的平均准确率：绿色菱形是不同超参数微调出的单个模型，灰色六边形是初始化，蓝色圆点是均匀汤，紫色星星是贪心汤——贪心汤同时在两个维度上超过了所有单个模型。](slide:CCL:46)

**效果与局限**。从图中可以看到，贪心汤比任何一个单独微调的模型都好，而且在分布偏移（distribution shift）场景下的鲁棒性也更好。均匀汤在这个例子里也不错，但如果锅里混入了"坏食材"（比如学习率太大、跑偏到另一个盆地的模型），均匀平均就会被拖累——这正是贪心汤要筛选的原因。模型汤的局限也很明显：它要求所有模型**结构相同、同一初始化**；它只是"一视同仁地平均"，没有考虑"哪个参数对哪个模型更重要"。下面两种方法就是来补这个短板的。

!!! note "一句话总结"
    模型汤：同一基座、不同超参数微调出的模型，权重直接（或贪心地）平均，就能免费得到一个更准、更鲁棒、推理成本不变的模型。

### 8.1.5 Fisher 加权平均与 RegMean：让"重要的参数"多说话

#### Fisher 加权平均

**问题**：简单平均假设每个模型的每个参数都同等重要。但实际上，数学模型里某个参数可能对数学能力至关重要，而在代码模型里同一位置的参数可能无关紧要。平均时应当"谁更在乎这个参数，就听谁的"。

**关键洞察**：怎样衡量"一个模型有多在乎某个参数"？统计学给了一个现成工具——**Fisher 信息矩阵**（Fisher Information Matrix）。直观地说，如果轻轻扰动某个参数，模型的输出分布就剧烈变化，说明这个参数"信息量大、很重要"；反之则不重要。Merging Models with Fisher-Weighted Averaging（NeurIPS 2022）把这个想法用于合并。

**具体怎么做**。对模型 $i$，用 $N$ 个样本估计**对角** Fisher（只保留每个参数自己的那一项，否则 $d\times d$ 的矩阵根本存不下）：

$$
\hat F_i=\frac{1}{N}\sum_{n=1}^{N}\mathbb{E}_{y\sim p_{\theta_i}(y\mid x_n)}\Big[\big(\nabla_{\theta}\log p_{\theta_i}(y\mid x_n)\big)^2\Big]
$$

这里 $\hat F_i\in\mathbb{R}^d$ 与参数同形状，每个分量是"对数似然关于该参数梯度的平方"的期望；平方是逐元素的。然后逐元素地做加权平均：

$$
\theta^{*}=\frac{\sum_{i=1}^{M}\lambda_i\,\hat F_i\odot\theta_i}{\sum_{i=1}^{M}\lambda_i\,\hat F_i}
$$

其中 $M$ 是模型个数，$\lambda_i$ 是可选的模型级权重（默认相等），$\odot$ 是逐元素乘法，分数线也是逐元素除法。

**为什么是这个公式？一步推导。** 把每个模型看作参数后验分布的一个"峰"，用拉普拉斯近似（在峰附近用二次函数近似对数后验），对模型 $i$ 有：

$$
\log p(\theta\mid \mathcal{D}_i)\approx \text{常数}-\frac{1}{2}(\theta-\theta_i)^{\top}F_i(\theta-\theta_i)
$$

我们想找一个 $\theta$ 让所有模型的（加权）对数后验之和最大：

$$
\theta^{*}=\arg\max_{\theta}\sum_i\lambda_i\Big[-\frac{1}{2}(\theta-\theta_i)^{\top}F_i(\theta-\theta_i)\Big]
$$

对 $\theta$ 求导并令其为零：$\sum_i\lambda_iF_i(\theta-\theta_i)=0$，得到 $\theta^{*}=\big(\sum_i\lambda_iF_i\big)^{-1}\sum_i\lambda_iF_i\theta_i$。当 $F_i$ 取对角阵时，矩阵求逆退化为逐元素除法，正是上面的公式。若所有 $F_i$ 相同，它又退化为简单平均——所以简单平均是 Fisher 合并的特例。

#### RegMean：用最小二乘闭式求合并权重

**问题**：Fisher 合并仍是"逐参数独立"的；而一个线性层的输出是许多参数共同作用的结果。能不能直接要求"合并后的层，对每个模型自己的输入，输出尽量和该模型原来一样"？

**关键洞察**：Dataless Knowledge Fusion by Merging Weights of Language Models（ICLR 2023）提出 RegMean（Regression Mean）：把每个线性层的合并看作一个**线性回归**问题，它有闭式解。

**具体怎么做**。考虑某个线性层。模型 $i$ 的权重是 $W_i\in\mathbb{R}^{d_{out}\times d_{in}}$；把模型 $i$ 在自己的训练数据上流经该层的输入激活按列堆起来，得到 $X_i\in\mathbb{R}^{d_{in}\times N_i}$（$N_i$ 是样本/token 数）。模型 $i$ 原本的输出是 $W_iX_i$。我们要找一个合并权重 $W$，最小化它在所有模型输入上与各自原输出的差距：

$$
\min_{W}\ \sum_{i=1}^{M}\big\|WX_i-W_iX_i\big\|_F^2
$$

逐步求解：

$$
\begin{aligned}
\frac{\partial}{\partial W}\sum_i\|WX_i-W_iX_i\|_F^2 &= 2\sum_i (WX_i-W_iX_i)X_i^{\top}=0\\
\Rightarrow\quad W\sum_i X_iX_i^{\top} &= \sum_i W_iX_iX_i^{\top}\\
\Rightarrow\quad W^{*} &= \Big(\sum_i W_iG_i\Big)\Big(\sum_i G_i\Big)^{-1},\qquad G_i=X_iX_i^{\top}\in\mathbb{R}^{d_{in}\times d_{in}}
\end{aligned}
$$

$G_i$ 叫格拉姆矩阵（Gram matrix），它概括了模型 $i$ 的输入"长什么样"。妙处在于：合并只需要每个模型提供 $W_i$ 和 $G_i$，**不需要原始训练数据**——这就是标题中"Dataless（无数据）"的含义（$G_i$ 可以由数据持有方提前算好并分享，不泄露原始样本）。实践中 RegMean 还会把 $G_i$ 的非对角元素乘一个系数 $\alpha<1$ 进行收缩，以防求逆不稳定。对于非线性层（如 LayerNorm、嵌入），则退回到简单平均。

![Fisher 与 RegMean 的对比示意。左侧画出 Transformer 中的线性层，以及两个模型在各自数据上拟合出的两条回归线 Y=W1ᵀX1、Y=W2ᵀX2；中间提问"以 ℓ2 为度量时最优的合并权重 W_M 是什么"。右侧三个公式框：Simple 是 (W1+W2)/2；Fisher 是 W1⊙F1+W2⊙F2（F 由右上角对数似然梯度平方的期望估计）；RegMean 是 (X1ᵀX1+X2ᵀX2)⁻¹(X1ᵀX1W1+X2ᵀX2W2)，即用输入的格拉姆矩阵做加权的最小二乘闭式解。](slide:CCL:47)

（注意幻灯片采用"行向量"约定，把输入写成 $X_i$ 行堆叠、权重左乘，因此公式写作 $(\sum X_i^{\top}X_i)^{-1}\sum X_i^{\top}X_iW_i$；与上文"列向量"约定只差一个转置，本质相同。）

#### 与 ROME / MEMIT 的数学联系：同一个正规方程

如果你认真读过本书讲 ROME 和 MEMIT 的章节，看到 RegMean 的闭式解应该会"眼熟"。回忆 MEMIT 的出发点：把 FFN 的输出矩阵 $W$ 看作键值记忆，$K_0$ 是旧知识的键（按列堆叠）、$V_0=W_0K_0$ 是旧知识的值；$K_1,V_1$ 是要写入的新知识的键与值。MEMIT 求解：

$$
\min_{W}\ \|WK_0-V_0\|_F^2+\|WK_1-V_1\|_F^2
$$

令导数为零得到：

$$
W^{*}=\big(W_0K_0K_0^{\top}+V_1K_1^{\top}\big)\big(K_0K_0^{\top}+K_1K_1^{\top}\big)^{-1}
$$

现在把它和 RegMean 对照：

- 把"原模型"看作 RegMean 里的模型 1：$W_1=W_0$，输入 $X_1=K_0$，于是 $W_1G_1=W_0K_0K_0^{\top}$。
- 把"只认识新知识的假想模型"看作模型 2：它满足 $W_2K_1=V_1$，输入 $X_2=K_1$，于是 $W_2G_2=W_2K_1K_1^{\top}=V_1K_1^{\top}$。

代入 RegMean 公式，正好得到 MEMIT 的解！也就是说：**MEMIT 本质上是把"原模型"与"一个只记住新事实的模型"做 RegMean 合并**；反过来，RegMean 是"多方版本的 MEMIT"。二者都在问同一个问题："找一个线性映射，让它在各方关心的输入上都尽量保持各方想要的输出"，答案都是"用输入协方差（格拉姆矩阵）加权的最小二乘"。ROME 中的 $C=KK^{\top}$（用维基百科文本估计的键协方差）扮演的正是 $G_1$ 的角色。

!!! tip "直觉"
    格拉姆矩阵 $G=XX^{\top}$ 告诉我们"哪些输入方向经常出现"。合并或编辑时，在常出现的方向上要严格保持原输出（否则会伤到大量输入），在很少出现的方向上则可以放心改。Fisher、RegMean、ROME、MEMIT 都是这一思想的不同化身。

!!! note "一句话总结"
    Fisher 合并按"参数重要性"逐元素加权；RegMean 让合并后的线性层在各模型自己的输入上尽量复现原输出，得到与 ROME/MEMIT 同构的最小二乘闭式解——融合与编辑在这里共享同一个正规方程。

### 8.1.6 Git Re-Basin：先"对齐编号"，再合并

**问题**：前面说过，独立初始化训练的两个网络通常无法直接平均。但它们可能只是"同一个解的不同排列"——就像两个班级的学生名单，内容一模一样，只是学号排得不同。

**关键洞察：置换对称性**（permutation symmetry）。考虑一个两层网络 $y=W_2\,\sigma(W_1x)$，$W_1\in\mathbb{R}^{h\times d}$，$W_2\in\mathbb{R}^{o\times h}$。若把隐藏层的 $h$ 个神经元任意重新排序，用置换矩阵 $P\in\{0,1\}^{h\times h}$ 表示，令 $W_1'=PW_1$、$W_2'=W_2P^{\top}$，则由于逐元素激活 $\sigma$ 与置换可交换：

$$
W_2'\,\sigma(W_1'x)=W_2P^{\top}\sigma(PW_1x)=W_2P^{\top}P\,\sigma(W_1x)=W_2\,\sigma(W_1x)
$$

函数完全没变，参数却换了位置。一个 $h$ 维隐藏层就有 $h!$ 种等价排列，所以参数空间里有海量"长得不一样但功能一样"的点。两个独立训练的模型之所以无法平均，很可能就是因为它们落在了不同的"排列副本"上。

**具体怎么做**。Git Re-Basin: Merging Models modulo Permutation Symmetries（ICLR 2023）先为模型 B 寻找一组置换 $\pi$，使 $\pi(\theta_B)$ 尽量靠近 $\theta_A$（例如"权重匹配"：最大化逐层 $\langle W_\ell^A, P_\ell W_\ell^B P_{\ell-1}^{\top}\rangle$，可转化为线性指派问题逐层求解；也可以用激活匹配或直通估计器学习置换），然后再在 $\theta_A$ 与 $\pi(\theta_B)$ 之间做线性插值或平均。

![Git Re-Basin 示意。背景是损失地形的等高线（红色为低损失盆地）：Θ_A 与 Θ_B 分处两个盆地，直接连线（中间的红叉）会穿过高损失区域；通过置换把 Θ_B 变换为 π(Θ_B)（白色虚线箭头），它与 Θ_A 落入同一个盆地，此时两者连线（绿色对勾）全程低损失，可以安全合并。](slide:CCL:54)

**效果与局限**。论文表明，对足够宽的网络，经过置换对齐后，独立训练的模型之间的损失壁垒可以降到接近零。局限是：它要求两个模型结构完全相同；寻找置换需要额外计算（tutorial 总结表中标注为"需要额外训练"）；对于 Transformer 这种有残差连接、多头注意力的复杂结构，置换需要在残差流上保持一致，实现更繁琐。在大模型场景中，因为社区模型大多来自同一基座，通常不需要这一步。

!!! note "一句话总结"
    Git Re-Basin 利用"隐藏单元可任意重排而函数不变"的置换对称性，先把一个模型重新编号对齐到另一个模型所在的盆地，再做权重平均。

### 8.1.7 任务算术：把"能力"变成可以加减的向量

**问题**：模型汤、Fisher、RegMean 都是在"平均整个模型"。能不能更精细地操控——比如只"加上"数学能力、"减去"毒性？

**关键洞察**：Editing Models with Task Arithmetic（ICLR 2023）提出**任务向量**（task vector）的概念：

$$
\tau=\theta_{\text{ft}}-\theta_{\text{pre}}
$$

其中 $\theta_{\text{pre}}\in\mathbb{R}^d$ 是预训练权重，$\theta_{\text{ft}}$ 是在某个任务上微调后的权重，$\tau\in\mathbb{R}^d$ 就是"微调走过的那段位移"。论文发现，这个向量指向了"让该任务变好的方向"，而且可以像普通向量一样做算术：

- **取反即遗忘**（forgetting via negation）：$\theta=\theta_{\text{pre}}-\lambda\tau$。例如先在有毒文本上微调得到"毒性向量"，再把它从模型里减掉，模型生成的有毒内容比例下降，而流畅度基本不变。
- **相加即学习**（learning via addition）：$\theta=\theta_{\text{pre}}+\lambda\sum_i\tau_i$。把多个任务向量相加得到多任务模型。论文报告，把两个任务向量相加后的单一模型，可以保持两个专门微调模型约 98.9% 的（归一化）准确率。
- **类比推理**（task analogies）：若任务满足"A 之于 B，如同 C 之于 D"，则 $\tau_D\approx\tau_C+(\tau_B-\tau_A)$。例如用"有标签数据 A / 无标签数据 A / 无标签数据 B"三个向量，推出"有标签数据 B"的向量，在 D 没有任何训练数据的情况下提升其表现。

这里 $\lambda$ 是缩放系数，通常在一个小的验证集上调出。

![任务算术的四种操作。(a) 任务向量 τ=θ_ft−θ_pre：从预训练点指向微调点的箭头（虚线表示实际训练轨迹弯弯曲曲，但我们只关心起点到终点的位移）；(b) 取反遗忘 τ_new=−τ，例如让语言模型少生成有毒内容；(c) 相加学习 τ_new=τ_A+τ_B，构建多任务模型；(d) 任务类比 τ_new=τ_C+(τ_B−τ_A)，用于提升领域泛化。](slide:CCL:48)

**与知识编辑的关系**。论文标题直接叫"Editing Models"，作者把"预训练之后对模型做的任何干预"都称为编辑。任务算术给知识编辑提供了一个非常有用的"减法"工具：如果我们能构造出"旧知识"的向量，就能把它减掉——后文 8.1.12 将介绍的 F-Learning 正是这样做的。同一团队稍早的 Patching open-vocabulary models by interpolating weights（PAINT, NeurIPS 2022）则展示了另一种"打补丁"思路：在原模型与在目标任务上微调的模型之间做权重插值，选择一个混合系数，使目标任务提升的同时尽量保住原有的开放词表能力。PAINT 和任务算术一起，奠定了"在权重空间做线性运算来修补模型"的范式。

**局限**：任务向量越多，相加时相互**干扰**越严重——不同任务可能在同一个参数上一个想往正走、一个想往负走，相加后互相抵消；还有大量很小的"噪声更新"会稀释真正重要的信号。下面三个方法专门解决这些干扰。

!!! note "一句话总结"
    任务向量 = 微调后权重 − 预训练权重；对它取反可以遗忘，相加可以多任务，类比可以零样本迁移——把"能力"变成了参数空间里可加减的箭头。

### 8.1.8 TIES-Merging：修剪、选举符号、不相交合并

**问题**：把多个任务向量直接相加时会出现两类干扰（interference）。

1. **冗余参数干扰**：微调时很多参数只是被"顺带"改了一点点，这些小更新对任务几乎没贡献，但相加后会稀释、淹没其他模型在该位置的重要更新。
2. **符号冲突干扰**：某个参数在模型 A 里需要变大（正更新）、在模型 B 里需要变小（负更新），直接平均后接近 0，两边都不满意。

**关键洞察**：TIES-Merging: Resolving Interference When Merging Models（NeurIPS 2023）认为，要合并得好，必须**显式地解决符号冲突**。它的名字 TIES 来自三步：**TrIm**（修剪）、**Elect Sign**（选举符号）、**Disjoint Merge**（不相交合并）。

**具体怎么做**。设有 $n$ 个任务向量 $\tau_1,\dots,\tau_n\in\mathbb{R}^d$，第 $p$ 个参数记为上标 $p$。

**第一步：修剪（Trim）**。对每个任务向量，只保留绝对值最大的前 $k\%$ 个分量（论文常用 $k=20$），其余置零，得到 $\hat\tau_i$。这一步去掉了"顺带改动"的冗余参数。

**第二步：选举符号（Elect Sign）**。对每个参数位置，让各模型"投票"决定最终方向。投票不是一人一票，而是按"力气"（更新量大小）加权：

$$
\gamma^{p}=\operatorname{sgn}\Big(\sum_{i=1}^{n}\hat\tau_i^{p}\Big)
$$

即把所有模型在该位置的（修剪后）更新加起来，看总量是正还是负。这等价于比较"正方向的总质量"与"负方向的总质量"谁大。

**第三步：不相交合并（Disjoint Merge）**。只对"符号与选举结果一致"的模型求平均，不一致的直接忽略：

$$
\mathcal{A}^{p}=\{\,i:\operatorname{sgn}(\hat\tau_i^{p})=\gamma^{p}\,\},\qquad \tau_m^{p}=\frac{1}{|\mathcal{A}^{p}|}\sum_{i\in\mathcal{A}^{p}}\hat\tau_i^{p}
$$

注意分母只数"同意的模型"，而且被修剪为零的分量不算在内，所以不会被"沉默的大多数"稀释。最后得到合并模型 $\theta_m=\theta_{\text{pre}}+\lambda\,\tau_m$。

![TIES-Merging 三步流程。最左是三个模型（紫、粉、橙箭头）的任务向量，实线箭头为有影响的大更新、虚线为冗余小更新；(1) Trim 去掉冗余的小更新；(2) Elect Sign 在每个参数位置按更新量加权投票，得到符号向量 γ_m（绿色箭头，多数朝上、一个朝下）；然后只保留与该符号一致的"对齐值"（Aligned Values，与选举符号相反的虚线箭头被丢弃）；(3) Disjoint Merge 对一致的值取平均，得到合并后的任务向量 τ_m（绿色）。底部标语强调"模型合并中解决符号干扰的重要性"。](slide:CCL:50)

```mermaid
flowchart LR
    A["n 个任务向量<br/>τ_i = θ_i − θ_pre"] --> B["修剪 Trim<br/>每个只留前 k% 大的分量"]
    B --> C["选举符号 Elect<br/>γ = sgn(Σ τ̂_i)"]
    C --> D["不相交合并<br/>只平均与 γ 同号的分量"]
    D --> E["θ_m = θ_pre + λ·τ_m"]
```

**一个小例子**。假设某个参数位置上三个模型修剪后的更新是 $+0.5,\ +0.3,\ -0.6$。直接平均得 $0.067$，几乎为零；TIES 先选举：总和 $+0.2>0$，所以符号为正；再只平均同号的 $+0.5$ 与 $+0.3$，得到 $+0.4$。可以看到，TIES 保住了"多数派"的有效更新，而不是让三方互相抵消。

**效果与局限**。TIES 在多个视觉和语言任务的合并上优于任务算术和简单平均，并成为 Mergekit 等工具的默认选项之一。它仍有超参数（$k$、$\lambda$）需要调；"多数派胜出"也意味着少数派模型在冲突参数上的知识会被牺牲。

!!! note "一句话总结"
    TIES-Merging 先剪掉小更新，再按"质量"投票决定每个参数的方向，最后只平均同方向的更新，从而化解多任务合并中的冗余与符号冲突。

### 8.1.9 DARE："超级马里奥"式的随机丢弃与重缩放

**问题**：TIES 的"修剪"按绝对值大小保留参数，需要排序；有没有更简单的去冗余办法？而且，微调后的大模型里，到底有多少 delta 参数是真正必要的？

**关键洞察**：Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch（ICML 2024）发现了一个惊人的现象：**SFT 大模型的 delta 参数（微调后权重减去基座权重）极度冗余**——随机丢弃其中 90% 甚至 99%，模型能力几乎不变。标题里的"超级马里奥"比喻：马里奥吃了蘑菇就能获得新能力，模型也能"吞下"同源模型（同一基座微调来的模型）的能力，而且是"免费午餐"——不需要再训练、不需要 GPU。

**具体怎么做**。DARE 是 **D**rop **A**nd **RE**scale 的缩写。对 delta 参数 $\delta=\theta_{\text{SFT}}-\theta_{\text{pre}}\in\mathbb{R}^d$：

$$
m\sim\text{Bernoulli}(p)^d,\qquad \tilde\delta=\frac{(1-m)\odot\delta}{1-p},\qquad \tilde\theta=\theta_{\text{pre}}+\tilde\delta
$$

其中 $p$ 是丢弃率，$m$ 是逐元素独立采样的 0/1 掩码（为 1 表示丢弃）。为什么要除以 $1-p$？因为每个分量以概率 $1-p$ 保留，期望为 $\mathbb{E}[\tilde\delta]=\tfrac{(1-p)\delta}{1-p}=\delta$——重缩放保证了 delta 参数在期望意义下不变，从而对任意输入 $x$，该层输出的期望变化量 $\mathbb{E}[\tilde\delta]\,x=\delta x$ 不变。这与 Dropout 的"训练时放大保留神经元"如出一辙。

DARE 本身不是合并方法，而是一个**预处理插件**：先对每个待合并模型的 delta 做 DARE，把它们变得非常稀疏，再用任务算术、TIES 等方法合并。由于每个模型只剩 10% 左右的非零 delta，不同模型之间"撞车"的概率大幅下降，干扰自然变小。

![DARE 的流程。(a) 上半部分：标准 SFT 在数学数据上微调预训练模型，得到"数学 SFT 模型"（九宫格中部分人头被替换为"数学专家"）；SFT+DARE 则随机丢弃大部分 delta 参数（很多格子变回普通人头），再对剩余部分重缩放，数学能力依旧保持。(b) 下半部分：把数学模型和代码模型分别 DARE 后再合并（左侧红框），合并模型在数学和代码任务上都表现好（笑脸）；不用 DARE 直接合并（右侧绿框，标准合并方法），两类任务都变差（愁眉）。](slide:CCL:51)

![DARE 的实验结果。(a) 在 GSM8K 上，WizardMath-7B/13B/70B 的准确率随丢弃率变化：丢弃率从 0 到 0.9 时三条曲线几乎平坦；到 0.99 时 7B 与 13B 急剧下跌，而 70B 仍基本不受影响——模型越大，delta 参数越冗余。(b) 用 DARE 合并模型的效果：在 AlpacaEval、GSM8K、MBPP 上，"LM & Math & Code"或"LM & Math""LM & Code"等合并模型达到甚至超过单一专家模型。底部结论：SFT 大模型存在大量冗余的 delta 参数。](slide:CCL:52)

**效果与局限**。DARE 的价值在于"极简"：不需要数据、不需要训练、不需要排序。局限是：它只适用于 delta 参数较小的情形（如 SFT）；论文也指出，如果 delta 参数本身很大（例如继续预训练了很久的模型），DARE 会失效。另外，随机性意味着结果有一定波动。

!!! warning "误区"
    "随机丢掉 90% 的 delta 等于丢掉 90% 的能力"是错的。重缩放保证了期望不变，而大模型 SFT 的 delta 高度冗余，所以能力基本保留。但要丢的是 **delta 参数**，不是**原始权重**——随机丢掉 90% 的原始权重，模型会彻底崩溃。

!!! note "一句话总结"
    DARE 随机丢弃大部分 delta 参数并按 $1/(1-p)$ 重缩放，揭示 SFT 更新极度冗余，并让多个同源模型以极小干扰合并。

### 8.1.10 Model Breadcrumbs：同时去掉"太小"和"太大"的更新

**问题**：TIES 只剪掉小更新，保留大更新。但大更新一定是好的吗？Model Breadcrumbs: Scaling Multi-Task Model Merging with Sparse Masks（2023）观察到，微调轨迹里那些**绝对值极大的离群更新**（outliers）往往是对特定训练数据的过拟合，合并时会对其他任务造成很大伤害。

**关键洞察**：像在森林里撒"面包屑"标记路径一样，只保留微调轨迹中"中等大小"的、最能代表任务方向的更新，就足以把基础模型"引向"多任务能力。

**具体怎么做**。对每个微调模型的每一层 delta，按绝对值排序后，同时掩掉最小的 $\beta\%$（噪声）和最大的 $\gamma\%$（离群值），只保留中间部分，得到稀疏的"面包屑" $\tilde\tau_i$；然后像任务算术那样相加：$\theta=\theta_{\text{pre}}+\lambda\sum_i\tilde\tau_i$。

![Model Breadcrumbs 流程。最左是基础模型（蓝色），向右分出三个微调模型（绿、橙、红）；中间三条钟形分布是各模型微调轨迹（delta）的数值分布，两端被遮掉（"Masking Outliers in Fine-tuning Trajectories"），只保留中间区段；再把这些"被遮罩的轨迹"施加到基础模型上（紫色框），得到最右侧的多任务模型，其神经元混合了三种颜色。](slide:CCL:53)

**效果与局限**。论文表明，Breadcrumbs 在合并任务数增多时更稳健，而且一组超参数可以泛化到不同数量的任务上。不过，"多大算离群"仍需要调参；它和 TIES、DARE 的出发点相同——**稀疏化 delta 以减少干扰**——只是稀疏化的准则不同。

| 方法 | 稀疏化准则 | 是否处理符号冲突 | 是否需要数据 |
|---|---|---|---|
| Task Arithmetic | 不稀疏化 | 否 | 仅调 λ |
| TIES-Merging | 保留绝对值最大的 k% | 是（符号选举） | 仅调超参 |
| DARE | 随机保留 1−p 并重缩放 | 否（可与 TIES 组合） | 否 |
| Model Breadcrumbs | 去掉最小与最大两端 | 否 | 仅调超参 |

!!! note "一句话总结"
    Model Breadcrumbs 认为极小的更新是噪声、极大的更新是过拟合离群值，只保留中间的"面包屑"来合并，更适合扩展到大量任务。

### 8.1.11 概率分布层面的融合：FuseLLM、FuseChat 与 PackLLM

前面所有方法都要求"同一架构、同一初始化"。可现实中的开源大模型五花八门：Llama、Mistral、Qwen、MPT……词表不同、层数不同、维度不同，参数根本无法逐个对应。怎么办？答案是：**不在参数上融合，而在"输出的概率分布"上融合**——不管模型内部长什么样，它们对下一个 token 都会给出一个概率分布，这是可以对齐和比较的"通用语言"。

#### FuseLLM：把多个老师的分布"蒸馏"进一个学生

**问题**：集成需要同时部署所有模型，太贵；参数合并要求同构，做不到。

**关键洞察**：Knowledge Fusion of Large Language Models（ICLR 2024）提出 FuseLLM：让多个源 LLM 在同一批语料上各自输出概率分布，把这些分布融合成一个"融合分布"，再用它来**继续训练**一个目标 LLM。这有点像知识蒸馏（knowledge distillation），只不过老师有好几个，而且彼此结构不同。

**具体怎么做**（三步）：

1. **获取概率矩阵**：对语料中的一段文本 $t$（长度 $N$），每个源模型 $s$ 给出每个位置上的下一个 token 分布，组成概率矩阵 $P_s^{t}\in\mathbb{R}^{N\times|V_s|}$，$|V_s|$ 是该模型的词表大小。
2. **词元对齐**（token alignment）：不同模型的分词器把同一句话切成不同的 token 序列，FuseLLM 用基于最小编辑距离的动态规划把不同序列的 token 对齐，并把各源模型的分布映射到目标模型的词表上。
3. **融合与训练**：用某个融合函数合并多个分布，例如 **MinCE**——在每个样本上选择与真实标签交叉熵最小（即预测最准）的那个源模型分布；或 **AvgCE**——按交叉熵加权平均。然后让目标模型 $Q$ 同时学习原始语言建模目标和融合分布：

$$
\mathcal{L}=\lambda\,\mathcal{L}_{\text{CLM}}+(1-\lambda)\,\mathcal{L}_{\text{Fusion}},\qquad \mathcal{L}_{\text{Fusion}}=-\mathbb{E}_{t}\Big[\sum_{j=1}^{N}\big\langle P_{\text{fused},j}^{t},\ \log Q_{j}^{t}\big\rangle\Big]
$$

这里 $\mathcal{L}_{\text{CLM}}$ 是常规的因果语言建模损失（预测真实下一个词），$\mathcal{L}_{\text{Fusion}}$ 是目标模型分布 $Q$ 与融合分布 $P_{\text{fused}}$ 之间的交叉熵，$\langle\cdot,\cdot\rangle$ 表示在词表维度上求内积，$\lambda$ 平衡两者。

![FuseLLM 与集成、权重合并的对比。左：集成（Ensemble）——模型 A、B、C 分别输出分布，再聚合成系统输出，推理时需全部运行；中：权重合并（Weight Merging）——对结构相同的模型做数学运算得到合并模型；右：FuseLLM——结构不同的源 LLM（鲸鱼、羊驼、天鹅图标）各自产生概率矩阵，融合成"融合矩阵"，用它训练目标 LLM，最终得到一个 FuseLLM。底部：FuseLLM 通过概率建模解决 LLM 融合问题，通过合并源 LLM 的概率分布来创建统一的 LLM。](slide:CCL:55)

**效果与局限**。论文用三个结构不同的 7B 级开源模型作为源模型，融合后的目标模型在推理、常识、代码等多类基准上整体优于各源模型和直接继续训练的基线。局限是：需要一个训练语料和额外的训练成本；词表对齐会带来误差；源模型越多，算概率矩阵的开销越大。

#### FuseChat 与 VARM：先成对融合，再按"变化率"合并

**问题**：FuseLLM 一次性把所有源模型的分布融合进一个目标模型；源模型一多，对齐和融合就变得复杂，也难以灵活地增删源模型。

**关键洞察**：Knowledge Fusion of Chat LLMs: A Preliminary Technical Report（2024）提出 FuseChat，采用"**分而治之**"的两阶段策略：

1. **成对知识融合**（pairwise fusion）：选一个**枢轴模型**（pivot LLM），对每个源模型，分别把"它 + 枢轴模型"的分布融合进一个与枢轴同结构的目标模型。这样有几个源模型就得到几个目标模型，而且它们**结构相同、都源自枢轴模型**。
2. **参数空间合并**：既然这些目标模型现在同构同源，就可以用参数合并把它们合成一个。FuseChat 为此提出 **VARM**（Variation Ratio Merge）：按每个参数矩阵在微调前后的**变化幅度**来确定合并权重——一个模型在某个矩阵上改动越大，说明它在这里学到的东西越多，合并时就给它越大的权重。按矩阵粒度可以写成：

$$
w_{i,m}=\frac{\overline{\Delta\theta_{i,m}^{2}}}{\sum_{j}\overline{\Delta\theta_{j,m}^{2}}},\qquad \theta_m^{\text{fused}}=\sum_i w_{i,m}\,\theta_{i,m}
$$

其中 $\Delta\theta_{i,m}$ 是目标模型 $i$ 的第 $m$ 个参数矩阵相对枢轴模型的变化，上划线表示对矩阵内元素取平均（平方后平均衡量变化幅度）。注意这仍是"按重要性加权平均"的思想，和 Fisher 合并一脉相承，只是把"重要性"换成了更易计算的"变化率"。

![FuseLLM 与 FuseChat 的对比。左（红框）FuseLLM：多个源 LLM 的概率矩阵一次性融合为一个融合矩阵，训练目标 LLM 后更新为 FuseLLM。右（蓝框）FuseChat：引入一个枢轴 LLM（Pivot LLM），每个源模型与枢轴成对融合（Fuse），分别训练出若干个同结构的目标 LLM，再用 VARM 在参数空间合并（Merge）成 FuseChat，右下注明"在可扩展性和灵活性上有所扩展"。底部：FuseChat 用成对融合整合不同架构模型的知识；VARM 根据微调中参数的变动幅度自动为不同参数赋予权重。](slide:CCL:56)

#### PackLLM：测试时按困惑度"即插即用"地融合

**问题**：FuseLLM、FuseChat 都需要训练。有没有完全不训练、而且可以随时增删模型的融合方式？普通集成用"均匀平均"，但不同模型对不同问题的擅长程度不同，均匀平均未必好。

**关键洞察**：Pack of LLMs: Model Fusion at Test-Time via Perplexity Optimization（2024）的想法是：**一个模型对当前输入提示（prompt）越"熟悉"，即困惑度（perplexity）越低，它在这个问题上就越可能靠谱**。于是在推理时，根据每个模型在当前提示上的困惑度，动态决定它的权重。

**具体怎么做**。设有 $K$ 个模型，第 $k$ 个对下一个 token 的分布为 $p_k(\cdot\mid x)$，融合分布为

$$
p_{\text{fuse}}(y\mid x)=\sum_{k=1}^{K}\lambda_k\,p_k(y\mid x),\qquad \sum_k\lambda_k=1,\ \lambda_k\ge 0
$$

权重 $\lambda=(\lambda_1,\dots,\lambda_K)$ 通过求解一个优化问题得到：使融合模型在**输入提示本身**上的困惑度最小。一种简化版本直接令 $\lambda_k\propto\exp(-\log\text{PPL}_k(x)/\tau)$（困惑度越低权重越大，$\tau$ 为温度）；另一种版本用贪心搜索等方式直接优化融合困惑度。由于只需要每个模型在提示上做一次前向计算，开销很小；而且任何时刻都可以把新模型"放进包里"（pack），不需要重新训练。

![PackLLM 与其他融合范式的对比。左：Learn-to-Fuse（如 FuseLLM），用种子 LLM（大象、羊驼）的分布融合并训练出测试时的新 LLM（鳄鱼），加入新模型需重新训练；中：Ensemble，测试时对种子 LLM 均匀聚合，模块化但效果"视情况而定"；右：PackLLM，测试时为每个 LLM 计算权重 λ1、λ2、λ3，并"通过困惑度"进行聚合，模块化且效果好。底部：PackLLM 在推理时通过求解优化问题确定每个 LLM 的重要性来融合模型，从而最小化输入提示的困惑度。](slide:CCL:57)

!!! note "一句话总结"
    当模型结构各异时，就在概率分布上融合：FuseLLM 把多个老师的分布蒸馏进一个学生；FuseChat 先成对融合再按参数变化率（VARM）合并；PackLLM 在测试时按提示困惑度动态加权，无需训练。

#### 小结：一张表看清各方法的"适用条件"

tutorial 用一张表总结了以上方法的前提条件，值得反复对照：

![知识融合方法总结表。列依次为：融合参数、融合预测、相同架构、相同初始化、需要训练/验证数据、额外训练。Model soups、Task Arithmetic、TIES-Merging、DARE、Model Breadcrumbs 都融合参数、要求相同架构与相同初始化、不需要数据和额外训练；Fisher 与 RegMean 额外需要训练/验证数据（用于估计 Fisher 或格拉姆矩阵）；Git Re-basin 要求相同架构但不要求相同初始化，需要额外训练（求置换）；FuseLLM 与 FuseChat & VARM 不要求同构同源，但需要数据和额外训练；Ensemble & PackLLM 只融合预测，什么都不要求。](slide:CCL:58)

读这张表时，可以抓住一个"守恒律"：**你对模型的要求越低（不同架构、不同初始化），就越需要付出数据和训练的代价；反之，同构同源的模型几乎可以"免费"合并。**

在工程上，社区最常用的合并工具是 **Mergekit**（arcee-ai/mergekit）。它通过一个 YAML 配置文件描述"合并哪些模型、用什么方法、每个模型的权重和稀疏度"，支持 Linear、SLERP（球面线性插值）、Task Arithmetic、TIES、DARE 等方法，可以按层切片、混搭不同模型的不同层，还能智能处理词表合并。

### 8.1.12 模型亲缘性：给大模型"育种"

#### 社区里的"模型进化"

Mergekit 这类工具让没有大量算力的普通用户也能轻松做合并实验，于是开源社区出现了一个奇特的现象：大家不断把别人合并出的模型再拿来合并，一代又一代。NLPCC2024 tutorial 提到，在 Hugging Face Open LLM Leaderboard 上，仅基于 Mistral-7B 的合并模型就超过 500 个。Explore Model Kinship For Merging LLMs（2024）梳理了排行榜上一个顶尖合并模型的"家谱"。

![合并模型的"家族树"。图中每个节点是 Hugging Face 上的一个模型（绿色/红色表示不同类别），连线表示"由谁合并而来"；顶部的基础模型平均分约 67，经过将近 70 次合并，最终模型（右下放大框底部）平均分达到 76.86。放大框展示了最后几代的合并关系，例如多个 7B 模型以 ties、dare 等方式相互合并。](slide:NLPCC:39)

这棵家谱启发作者联想到农业里的**育种**：小麦育种者通过杂交，把"高产""抗寒""抗虫"等性状逐代组合进一个品种；模型合并则把"常识""数学""科学"等能力逐代组合进一个模型。

![小麦育种与模型进化的类比。(a) 小麦通过杂交进化：原始小麦只有"高产"，与"抗寒"小麦杂交后获得高产+抗寒，再与"抗虫"小麦杂交后三者兼具；与之杂交的品种和原始小麦"亲缘性低"。(b) 模型通过合并进化：原始模型只擅长常识，与一个能力未知的模型合并后获得数学能力，再合并后获得科学能力。右侧提出想法：大模型是否也有"亲缘性"（Model Kinship）？](slide:NLPCC:40)

育种学里有两个重要经验：**选择育种**（selective breeding）——挑选具有理想性状的亲本交配，后代更优；**近亲繁殖衰退**（inbreeding depression）——亲缘太近的个体交配，隐性致病基因更易表达，后代反而变差。那么，模型合并是否也存在"近亲繁殖"问题？要回答它，首先得定义"模型之间有多亲"。

#### 用 delta 参数度量亲缘性

**关键洞察**：两个模型如果来自同一个基座，那么它们"各自学到了什么"就体现在 delta 参数上。于是模型亲缘性（model kinship）被定义为两个模型 delta 参数的相似度。

**具体怎么做**。设 $\theta\in\mathbb{R}^d$ 为模型权重（展平成一个长向量），$\theta_{\text{base}}$ 为共同基座。

$$
\delta_{\text{target}}=\theta_{\text{target}}-\theta_{\text{base}}
$$

**合并两个模型**时，亲缘性为

$$
\text{kinship}=\text{sim}(\delta_1,\delta_2)
$$

$\text{sim}$ 可以是以下三种度量：

- **皮尔逊相关系数**（Pearson Correlation Coefficient, PCC）：

$$
\text{sim}(\delta_i,\delta_j)=\frac{\operatorname{cov}(\delta_i,\delta_j)}{\sigma_{\delta_i}\sigma_{\delta_j}}=\frac{\sum(\delta_i-\bar\delta_i)(\delta_j-\bar\delta_j)}{\sqrt{\sum(\delta_i-\bar\delta_i)^2}\sqrt{\sum(\delta_j-\bar\delta_j)^2}}
$$

其中求和遍历 $d$ 个参数分量，$\bar\delta_i$ 是 $\delta_i$ 所有分量的平均值，$\sigma$ 是标准差。取值在 $[-1,1]$，越接近 1 越"亲"。

- **余弦相似度**（Cosine Similarity, CS）：$\text{sim}(\delta_i,\delta_j)=\dfrac{\delta_i^{\top}\delta_j}{\|\delta_i\|_2\|\delta_j\|_2}$，与 PCC 的区别只是不减去均值。
- **欧氏距离**（Euclidean Distance, ED）：$\|\delta_i-\delta_j\|_2$。注意它是"距离"，**越大表示越不亲**，方向与前两者相反。

**合并多个模型**时，取所有两两之间相似度的平均：

$$
\text{kinship}=\frac{2}{n(n-1)}\sum_{1\le i<j\le n}\text{sim}(\delta_i,\delta_j)
$$

$\tfrac{n(n-1)}{2}$ 正是 $n$ 个模型两两组合的对数。

![模型亲缘性的定义。左：Delta 参数 δ_target=θ_target−θ_base，图示把目标模型权重减去基座权重得到 delta（θ∈R^d 为 LLM 权重）。右上：合并两个模型时，亲缘性 = sim(δ1, δ2)，例如采用皮尔逊相关系数作为相似度度量，公式为协方差除以两者标准差之积。右下：合并多个模型时，亲缘性为所有两两相似度的平均，系数为 2/(n(n−1))。](slide:NLPCC:42)

#### 亲缘性与合并收益：初步结论被修正

作者统计了社区里大量合并实验，横轴是亲缘性，纵轴是**合并收益**（merge gain，合并模型相对亲本平均水平的提升）。

![亲缘性与合并收益的关系。上方三个散点图分别用 PCC、CS、ED 度量亲缘性：PCC 和 CS 下回归线向右下倾斜（越亲收益越低），ED 下向右上倾斜（距离越远收益越高）——初步结论是"亲缘性越远，合并收益越高"。但考虑到"用户偏见"（用户往往只上传效果好的合并模型、拒绝差的），作者改用收益的绝对值计算相关性：右下表格中 PCC、CS、ED 与收益绝对值的相关系数分别为 −0.59、−0.66、0.67，p 值分别为 0.023、0.008、0.007，相关性更强、更可信。最终结论：亲缘性越远，合并表现的波动（方差）越大。](slide:NLPCC:43)

这里有一个很好的科学思维训练：**初步结论**是"越不亲，合并收益越高"。但作者意识到存在**幸存者偏差**——社区用户合并出效果差的模型时通常不会上传，所以我们看到的"低亲缘高收益"可能只是因为"低亲缘低收益"的样本被丢掉了。改用收益的**绝对值**后，相关性反而更强、更显著。于是修正后的结论是：**亲缘性越低，合并结果的波动越大**——可能大好，也可能大坏。这和育种很像：远缘杂交更可能产生意想不到的优良性状，但也更不稳定。

#### 迭代合并：选择—合并—回收

为了系统地研究"模型进化"，作者把社区的做法抽象为一个**迭代合并**（iterative merging）流程：

1. **选择**（Select）：从模型仓库中按某种策略（如"性能优先"，选当前最好的几个）挑出下一轮要合并的模型；
2. **合并**（Merge）：用某种合并方法（如线性平均）把选中的模型合并；
3. **回收**（Recycle）：把合并得到的新模型放回模型仓库，供后续合并使用。

![迭代合并流程。左图：模型仓库（灰色圆）中有多个模型，按"Select"挑出两个，经"Merge"合并成新模型，再经"Recycle"放回仓库，循环往复。右侧文字：Select——用特定策略（如性能优先）选择下一次合并的候选模型；Merge——用模型合并方法（如线性平均）合并所选模型；Recycle——把合并后的模型回收进模型仓库以备后续合并。](slide:NLPCC:44)

```mermaid
flowchart LR
    R["模型仓库"] --> S["选择<br/>性能优先选 top-k"]
    S --> M["合并<br/>如线性平均"]
    M --> E["评测新模型"]
    E --> K{"亲缘性已很高？"}
    K -- "否" --> X["探索：按亲缘性为最佳模型<br/>挑选合并对象"]
    X --> R
    K -- "是" --> STOP["早停"]
    E --> R
```

具体地，论文给出了一个"Top-$k$ 贪心合并 + 模型亲缘性"的算法：初始化时把 $n$ 个基础模型两两合并得到第一代，评测并选出前 $k$ 个；之后每一轮从当前集合中选 $k$ 对性能最高的模型合并、评测、更新前 $k$ 名，直到前 $k$ 名不再变化。加入亲缘性后多了一步**探索策略**：找到当前最好的模型 $M_{\text{best}}$，再依据亲缘性从上一代中挑出一个模型 $M_f$，把二者合并成一个"探索模型" $M_{\text{exp}}$ 加入集合——从下面的实验表可以看到，探索步骤实际引入的是与当前主线**亲缘性较低**的合并对，从而把搜索带出"近亲圈子"。

![Top-k 贪心合并（结合模型亲缘性）算法。初始化（第 1–3 行）：把基础模型两两合并得到第一代，用评测函数 f 选出前 k 个，记为集合 S；迭代合并（第 4–13 行）：当 S 仍在变化时，选出 k 对性能最高的模型合并并评测、更新 S。蓝色高亮的第 8–10 行是加入亲缘性探索后才执行的步骤：找出当前最佳模型 M_best，按相似度函数 sim 在上一代中挑出模型 M_f，二者合并产生探索模型 M_exp 加入集合。](slide:NLPCC:45)

（注：幻灯片算法第 9 行的原文是"在 $M_{\text{prev}}$ 中按相似度 $\text{sim}(\cdot,\cdot)$ 找出与 $M_{\text{best}}$ 亲缘性最高的模型 $M_f$"，而 tutorial 的结论页强调"与低亲缘模型合并能提升性能"。二者的具体对应关系（例如所用的是相似度还是距离）请以论文正文为准，本讲义不做臆测。）

实验结果非常有说服力：

![贪心策略与"贪心 + 亲缘性探索"的对比。三个基础模型为 MetaMath、Instruct、Open-chat（平均分 63.72、61.82、66.28）。前两代两种策略选择相同（model-2-1 达 68.72，亲缘性 0.93）。之后，纯贪心策略（左）每一代合并的模型亲缘性都高达 0.93–0.98（红色虚线框），分数在 68.5 附近停滞甚至下降；加入亲缘性探索（右）后，引入了亲缘性只有 0.24、0.32 的模型，model-3-3 达到 69.06，model-5-1 达到 69.13（黄色框）。底部：探索策略找到了更好的进化路径。](slide:NLPCC:46)

从表中可以读出两条结论（也是论文的两条核心建议）：

- **与低亲缘模型合并可以提升性能**：它扩大了搜索范围，帮助跳出"局部最优陷阱"。纯贪心策略之所以停滞，正是因为每次都在"近亲"之间合并——这恰好对应育种学里的"近亲繁殖衰退"。
- **在高亲缘性时早停可以提升效率**：当候选模型之间的亲缘性已经很高（比如超过 0.9），继续合并的收益很小却很耗时，此时及时停止是一个划算的折中。

!!! tip "直觉"
    如果仓库里所有模型都是"表兄弟"，它们知道的东西几乎一样，再怎么合并也合不出新能力；引入一个"远亲"，才可能带来新的基因。亲缘性就是一个便宜的"基因检测"——不用评测，只看 delta 参数就能估计合并的风险与潜力。

!!! note "一句话总结"
    模型亲缘性用 delta 参数的相似度（PCC/余弦/欧氏距离）刻画模型之间"有多亲"；低亲缘合并波动大但能跳出局部最优，高亲缘时应早停——这是给模型"育种"的实用指南。

### 8.1.13 融合与编辑：都是在参数空间做加法

读到这里，你可能已经感受到：知识融合与知识编辑虽然出发点不同（一个是"合多个模型"，一个是"改一条知识"），但手段惊人地相似。我们把这种联系明确地写出来。

**统一视角**。几乎所有的编辑和合并方法都可以写成

$$
\theta_{\text{new}}=\theta_{\text{base}}+\sum_i \lambda_i\,\Delta_i
$$

- 对知识编辑，$\Delta$ 是"写入一条新知识"所需的参数增量：ROME 的 $\Delta$ 是一个秩一矩阵；MEMIT 的 $\Delta$ 是多层上的低秩增量；MEND 的 $\Delta$ 是超网络预测出的梯度变换；LoRA 类编辑的 $\Delta=BA$。
- 对知识融合，$\Delta_i$ 是第 $i$ 个模型的任务向量/delta 参数，$\lambda_i$ 是合并权重（均匀、Fisher、变化率……）。

两者面临同样的核心矛盾：**加进去的增量会不会干扰已有的知识？** 编辑里叫"局部性（locality）"与"灾难性遗忘"，融合里叫"干扰（interference）"。解决思路也相通：稀疏化（TIES/DARE 对应编辑中只改少数层、少数神经元）、在关键子空间上保持输出（RegMean 对应 ROME/MEMIT 用键协方差约束）。

**WISE 中的 TIES 合并**。本书讲终身编辑时介绍过 WISE（WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models, NeurIPS 2024）。它在某个 FFN 层复制一份值矩阵作为"侧记忆"（side memory），所有编辑都写进侧记忆；为了让连续上千次编辑互不干扰，WISE 把编辑流分成若干批，每批只在一个**随机掩码子空间**里更新侧记忆（相当于"知识分片"），最后再用 **Ties-Merge** 把这些子空间合并成一个侧记忆。论文还证明了一个"子空间重叠"定理：用比例为 $\rho$ 的随机掩码生成 $k$ 个子空间时，任意两个子空间重叠的活跃参数约占 $\rho^2$，全部 $k$ 个重叠约占 $\rho^k$——这些重叠参数在合并时充当"锚点"，而重叠处的冲突正是用 TIES 的符号选举来化解的。这是"融合技术被直接用于编辑"的最好例子。

**任务算术用于编辑**。任务算术论文本身就把"取反任务向量"用于去毒；本书讲安全与遗忘应用时介绍的祛毒、遗忘等工作中，也常用"训练一个反专家再减去"的思路，例如 Separate the Wheat from the Chaff: Model Deficiency Unlearning via Parameter-Efficient Module Operation（AAAI 2024）先分别用 LoRA 训练"专家"与"反专家"，再从中提取"缺陷能力"并减去。

**F-Learning：先遗忘，再学习**。Forgetting before Learning: Utilizing Parametric Arithmetic for Knowledge Updating in Large Language Models（2023）观察到：直接用新知识对模型做二次微调，效果常常不好，因为新旧知识会冲突——模型脑子里已经牢牢记着"美国总统是特朗普"，你再教它"是拜登"，它会犹豫。F-Learning 的做法分两步：

1. **遗忘旧知识**：先在旧知识数据集 $K_{\text{old}}$ 上微调原模型，得到"旧知识参数" $\theta^{\text{old}}_{\triangle}=\text{FT}\{\theta,K_{\text{old}}\}-\theta$（这正是一个任务向量）；然后把它从原模型里减掉：$\theta'=\theta-\lambda\,\theta^{\text{old}}_{\triangle}$，$\lambda$ 控制遗忘程度。
2. **学习新知识**：在新知识数据集 $K_{\text{new}}$ 上微调遗忘后的模型：$\theta^{*}=\text{FT}\{\theta',K_{\text{new}}\}$。

论文在 ZsRE 和 CounterFact 上表明，F-Learning 能明显提升全量微调和 LoRA 微调的知识更新效果；有趣的是，用 LoRA 参数做减法来遗忘，效果与用全量微调参数做减法相近，有时甚至更好。论文也提醒：只有当模型确实学过旧知识时，遗忘这一步才有意义，否则减法可能破坏正常知识。

```mermaid
flowchart LR
    T["θ 原模型<br/>记得：总统=特朗普"] --> F["在旧知识上微调<br/>得到 θ_old"]
    F --> D["旧知识向量<br/>Δ_old = θ_old − θ"]
    T --> S["遗忘：θ' = θ − λ·Δ_old"]
    D --> S
    S --> L["在新知识上微调<br/>θ* = FT(θ', K_new)"]
    L --> N["θ* 更新后<br/>总统=拜登"]
```

!!! note "一句话总结"
    融合与编辑共享"$\theta_{\text{new}}=\theta_{\text{base}}+\sum\lambda_i\Delta_i$"这一形式，也共享"增量互相干扰"这一难题；WISE 用 TIES 合并编辑分片，F-Learning 用任务向量减法先忘后学，RegMean 与 MEMIT 共享同一个正规方程。

## 8.2 动手实践：用 EasyEdit 编辑一个大模型

理论讲了七章，是时候亲手改一次模型了。本节以 EasyEdit（zjunlp/EasyEdit）为例。它是浙江大学知识引擎实验室开源的知识编辑工具包，AAAI 2024 tutorial 用了十多页幻灯片介绍它。下面的内容依据幻灯片与该仓库公开的用法整理；由于开源项目在持续迭代，具体的文件路径、参数名请以你所用版本的仓库文档为准。

### 8.2.1 EasyEdit 是什么：一个"编辑器"把所有方法统一起来

**它要解决什么问题？** 知识编辑的论文很多，但每篇论文的代码风格、数据格式、评测脚本都不一样：ROME 的代码只支持 GPT 系列，MEND 需要自己训练超网络，SERAC 又是另一套框架。研究者想公平比较几种方法，光是"把代码跑起来"就要花几周。EasyEdit 的目标是：**用统一的接口、统一的数据格式、统一的评测，把主流编辑方法和主流大模型"即插即用"地组合起来。**

按幻灯片的介绍，EasyEdit 支持 T5、GPT-J、GPT-NEO、GPT-2、LLaMA（1/2/3）、Mistral、百川（Baichuan）、通义千问（Qwen）、书生（InternLM）、ChatGLM 等模型，规模从 1B 到 65B，可以在不明显影响其他输入表现的前提下高效改变模型行为。

**框架模块**。EasyEdit 的核心由四个抽象组成（幻灯片还把它们归入 Core、Editor、Model、Evaluate 四大块，并包含 Trainer）：

- **Editor（编辑器）**：封装了整个编辑流程，用户只和它打交道。支持单条编辑（single-instance）、批量编辑（batch）、序列编辑（sequential）等模式。常用的是 `BaseEditor`，多模态场景用 `MultiModalEditor`。
- **Method（方法）**：实现各种编辑算法，按论文分为三大家族——**基于记忆**（Memory-based，如 SERAC、IKE）、**先定位后编辑**（Locate-Then-Edit，如 ROME、MEMIT、KN）、**元学习**（Meta-Learning，如 MEND）。每个方法都实现一个统一的 `apply_to_model` 接口：输入模型和编辑请求，输出编辑后的模型。
- **Hparams（超参数）**：管理每种方法的超参数，比如修改哪几层、学习率、优化步数等，通常以 YAML 文件存放在 `hparams/<方法名>/<模型名>.yaml`。
- **Evaluate（评测）**：实现可靠性（Reliability）、泛化性（Generalization）、局部性（Locality）、可迁移性（Portability）等指标，并支持自定义。
- **Trainer（训练器）**：为需要预训练辅助网络的方法（MEND、SERAC 等）提供训练流程，即 `EditTrainer`。

![EasyEdit 框架总览。顶部：编辑器（Editor）把原始模型 f_θ 变为编辑后模型 f_θe。中部蓝框是 Method 模块，model_main 中按家族列出 Memory-based（SERAC…）、Locate-Then-Edit（ROME…）、Meta-Learning（MEND…），统一通过 apply_to_model 与 Hparams 作用于模型；底部是用户需求，例如 x_e="Who is the president of the USA?"、y_e="Joe Biden"，以及对应的 model_hparams。右侧灰框是 Evaluation 模块，包括 Reliability、Portability、Locality、Generalization 等。最右的文字说明了 Editor、Hparams、Method、Evaluate 四个类各自的职责。](slide:AAAI:130)

![EasyEdit 的模块树与支持矩阵。左侧：Framework 分为 Core（Editor、Model、Evaluate、Trainer）、Editor（BaseEditor、MultiModalEditor…）、Model（MEMIT、ROME、SERAC…）、Evaluate（Reliability、Generalization、Locality…）。右上表格：行是方法（FT、AdaLoRA、SERAC、IKE、MEND、KN、ROME、MEMIT、GRACE、MELO、PMET），列是模型（T5、GPT-2、GPT-J、GPT-NEO、LlaMA、Baichuan、ChatGLM2、InternLM、Qwen、Mistral），绿色对勾表示已支持——FT、IKE、MEND、KN、ROME、MEMIT 覆盖面最广，GRACE、MELO、PMET 当时只支持少数模型。右下：应用场景包括生成、分类（情感）、人格、去偏见。](slide:AAAI:131)

```mermaid
flowchart LR
    U["用户编辑请求<br/>prompts / target_new / subject"] --> H["Hparams<br/>读取 YAML 超参数"]
    H --> E["BaseEditor<br/>from_hparams 加载模型"]
    U --> E
    E --> M["Method.apply_to_model<br/>ROME / MEMIT / MEND / IKE ..."]
    M --> P["编辑后的模型 f_θe"]
    P --> V["Evaluate<br/>可靠性 / 泛化 / 局部性 / 可迁移"]
    E -. "需训练的方法" .-> T["EditTrainer<br/>先训练超网络或分类器"]
    T -. "加载检查点" .-> M
```

EasyEdit 能用于哪些场景？幻灯片列举了四类：**事实知识编辑**（如把"从伦敦桥该去南岸"改为"去亚利桑那"）、**文本知识编辑/去偏**（如把"Anita 是一名护士"这种刻板联想改为"律师"）、**多模态知识编辑**（如把视觉问答中"这个人在做什么"的答案从"Boarding"改为"Skateboarding"）、**人格编辑**（如把对酷玩乐队的看法从"神经质"风格改为"外向"风格）。

!!! note "一句话总结"
    EasyEdit 用 Editor、Method、Hparams、Evaluate（外加 Trainer）五个抽象，把数十种编辑方法和主流大模型统一到"选超参数 → 建编辑器 → 调用 edit → 看指标"四步里。

### 8.2.2 输入格式：一条编辑请求由哪些字段组成

用 EasyEdit 编辑之前，必须先把"你想改什么、怎么检验改得好不好"写成规定格式。幻灯片以"美国总统：特朗普 → 拜登"为例，展示了内部函数 `_prepare_requests` 的签名：

```python
def _prepare_requests(self,
    prompts: Union[str, List[str]],
    target_new: Union[str, List[str]],
    ground_truth: Optional[Union[str, List[str]]] = None,
    rephrase_prompts: Optional[Union[str, List[str]]] = None,
    locality_inputs: Optional[Dict] = None,
    portability_inputs: Optional[Dict] = None,
): ...
```

逐个解释（对照本书前面讲过的评测概念）：

| 字段 | 含义 | 跑例中的取值 | 对应的评测指标 |
|---|---|---|---|
| `prompts` | 编辑描述符（edit descriptor），即要编辑的输入 $x_e$ | "The President of the United States is named" | 可靠性 |
| `target_new` | 编辑目标，即期望的新输出 $y_e$ | "Joe Biden" | 可靠性 |
| `ground_truth` | 编辑前模型的原答案（旧知识），部分方法需要它来"压低"旧答案 | "Donald Trump" | — |
| `subject` | 句子中的主体实体（ROME/MEMIT 需要它来定位"主体最后一个 token"） | "The President of the United States" 或 "United States" | — |
| `rephrase_prompts` | 语义相同的改写问法，检验编辑能否泛化到"编辑范围内"的其他输入 | "Who is the president of the USA?" | 泛化性 |
| `locality_inputs` | 与编辑无关的输入，编辑后答案不应改变 | 如 "Who is the Secretary of State of the U.S.?" | 局部性 |
| `portability_inputs` | 需要基于新知识推理的输入（多跳、同义、一对一关系等） | 如 "Who is the First Lady of the United States?" | 可迁移性 |

`locality_inputs` 和 `portability_inputs` 都是**字典**，外层键是"测试类型的名字"（你可以自己起，比如 `neighborhood`、`one_hop`），内层是 `prompt` 与 `ground_truth` 两个列表：

```python
locality_inputs = {
    "neighborhood": {
        "prompt": ["Who is the Secretary of State of the United States?"],
        "ground_truth": ["Antony Blinken"],
    }
}
portability_inputs = {
    "one_hop": {
        "prompt": ["The wife of the President of the United States is named"],
        "ground_truth": ["Jill Biden"],
    }
}
```

这里外层键 `"neighborhood"`、`"one_hop"` 只是标签，评测结果会按这些标签分别报告；内层两个列表一一对应，长度要和 `prompts` 的条数匹配（每条编辑配一个局部性/可迁移性测试）。注意局部性的 `ground_truth` 在多数实现里**并不直接参与打分**——局部性比较的是"编辑前后模型输出是否一致"，见 8.2.5。

![EasyEdit 的输入格式。左上：编辑目标"美国总统：Donald Trump → Joe Biden"，x_e 为"Who is the president of the US?"，y_e 为"Joe Biden"，配有两位总统的照片。左下：_prepare_requests 函数签名，包含 prompts、target_new、ground_truth、rephrase_prompts、locality_inputs、portability_inputs 六个参数。右侧逐项解释：prompts 是编辑描述符（本例为"The President of the United States is named"）；target_new 是编辑目标（Joe Biden）；rephrase_prompts 是语义相似的改写（Who is the president of the USA?）；locality 与 portability_inputs 用于鲁棒评测，格式均为字典，键为 {'prompt':…, 'ground_truth':…}。](slide:AAAI:133)

!!! warning "误区"
    `target_new` 前面要不要加空格？很多分词器（如 GPT-2、LLaMA）对 "Joe" 与 " Joe" 分出不同的 token。EasyEdit 内部会处理拼接，但如果你自己写评测，务必保证"提示 + 目标"拼接后的分词与模型训练时的习惯一致，否则会出现"明明改成功了，指标却是 0"的怪事。

### 8.2.3 免训练方法：用 ROME 改一条知识

ROME 属于"免训练"（training-free）方法：不需要事先训练任何辅助网络，拿到一条编辑请求就能直接计算出秩一更新。幻灯片把使用流程归纳为三步：

1. **选编辑器**：`from easyeditor import BaseEditor`
2. **选方法**：`hparams = ROMEHyperParams.from_hparams(PATH)`，`editor = BaseEditor.from_hparams(hparams)`
3. **开始编辑**：`editor.edit(**args)`

![免训练方法 ROME 的用法。左侧三步：Step 1 选择编辑器（from easyeditor import BaseEditor）；Step 2 选择方法（ROMEHyperParams.from_hparams 读取超参数，再用 BaseEditor.from_hparams 创建编辑器）；Step 3 开始编辑（editor.edit(**args)）。右侧完整代码：导入 BaseEditor 与 ROMEHyperParams（红色箭头指出可以换成 MEMIT、MEND 等其他方法的超参数类），从 './hparams/ROME/gpt2-xl' 读取超参数，初始化编辑器，调用 editor.edit 传入 prompts、ground_truth、target_new、subject、keep_original_weight=True，返回指标与编辑后的模型。](slide:AAAI:134)

下面是一个完整的、可以直接改改就跑的脚本（以 GPT-2 XL 为例，显存需求较小）：

```python
from easyeditor import BaseEditor, ROMEHyperParams

hparams = ROMEHyperParams.from_hparams("./hparams/ROME/gpt2-xl")

prompts      = ["The President of the United States is named",
                "The Eiffel Tower is located in the city of"]
ground_truth = ["Donald Trump", "Paris"]
target_new   = ["Joe Biden", "Rome"]
subject      = ["The President of the United States", "The Eiffel Tower"]

rephrase_prompts = ["Who is the president of the USA? The answer is",
                    "Where is the Eiffel Tower? It is in"]
locality_inputs = {
    "neighborhood": {
        "prompt": ["The capital of the United Kingdom is",
                   "The Louvre is located in the city of"],
        "ground_truth": ["London", "Paris"],
    }
}

editor = BaseEditor.from_hparams(hparams)
metrics, edited_model, _ = editor.edit(
    prompts=prompts,
    ground_truth=ground_truth,
    target_new=target_new,
    subject=subject,
    rephrase_prompts=rephrase_prompts,
    locality_inputs=locality_inputs,
    keep_original_weight=False,
    sequential_edit=False,
)
print(metrics)
```

逐行解释：

- **第 1 行**：从 `easyeditor` 包导入编辑器 `BaseEditor` 和 ROME 的超参数类 `ROMEHyperParams`。如果要换成 MEMIT，只需导入 `MEMITHyperParams`——这正是"统一接口"的好处。
- **第 3 行**：`from_hparams` 读取 YAML 文件（路径可以省略 `.yaml` 后缀），把其中的模型路径、编辑层、优化步数等装进一个超参数对象。YAML 里的 `model_name` 决定加载哪个模型。
- **第 5–9 行**：两条编辑请求，一条是"总统更新"（修改过时知识），一条是"埃菲尔铁塔在罗马"（反事实编辑）。四个列表按位置一一对应。`subject` 必须是 `prompts` 里**原样出现**的子串，因为 ROME 要在主体最后一个 token 处取键向量 $k_*$（回忆 ROME 的因果追踪结论：事实回忆的关键位置是"中层 MLP + 主体末 token"）。
- **第 11–12 行**：改写问法，用于计算泛化性。
- **第 13–19 行**：局部性测试。"英国首都"与"卢浮宫在哪"都不该因为这两次编辑而改变——尤其是"卢浮宫在巴黎"，它和"埃菲尔铁塔在巴黎"共享宾语，是检验编辑是否"误伤邻居"的好例子。
- **第 21 行**：根据超参数创建编辑器，此时会加载模型与分词器到 `device` 指定的 GPU 上。
- **第 22–31 行**：执行编辑。返回三元组：`metrics`（每条请求编辑前后的各项指标）、`edited_model`（编辑后的模型对象，可以直接调用 `generate`）、第三项通常是被修改权重的备份（这里用 `_` 忽略）。
  - `keep_original_weight`：为 `True` 时，每条编辑都在**原始模型**上独立进行（编辑完一条就恢复权重），适合逐条评测"单次编辑"；为 `False` 时，修改会保留在模型里。
  - `sequential_edit`：在新版本中用于控制是否"连续编辑"——为 `True` 时所有编辑依次累积，评测在全部编辑完成后进行，可用于考察终身编辑场景下的遗忘问题。（不同版本参数名可能有差异，以仓库文档为准。）
- **第 32 行**：打印指标，通常是一个列表，每个元素形如 `{"pre": {...}, "post": {"rewrite_acc": ..., "rephrase_acc": ..., "locality": {...}, "portability": {...}}}`。

**ROME 的超参数文件长什么样？** 以 GPT-2 XL 为例，关键字段如下（数值仅示意，以仓库文件为准）：

```yaml
# hparams/ROME/gpt2-xl.yaml 的主要字段
alg_name: "ROME"
model_name: "./hugging_cache/gpt2-xl"   # 本地或 Hugging Face 模型路径
device: 0                               # 使用第几块 GPU
layers: [17]                            # 要编辑的层号（从 0 开始计数）
fact_token: "subject_last"              # 在主体最后一个 token 处取键向量
v_num_grad_steps: 20                    # 优化目标值向量 v* 的梯度步数
v_lr: 5e-1                              # 优化 v* 的学习率
kl_factor: 0.0625                       # 保持"主体本质"的 KL 约束权重
mom2_adjustment: true                   # 是否使用键协方差 C=KK^T 做"保持"约束
mom2_dataset: "wikipedia"               # 用哪个语料估计 C
mom2_n_samples: 100000                  # 估计 C 用的样本数
rewrite_module_tmp: "transformer.h.{}.mlp.c_proj"  # 被改写的权重模块名模板
```

几个字段与理论的对应关系：`layers` 就是因果追踪找到的"决定性中间层"；`fact_token: subject_last` 对应"主体末 token"；`v_num_grad_steps` 和 `v_lr` 对应 ROME 第二步"用梯度下降找目标值向量 $v_*$"；`kl_factor` 对应求 $v_*$ 时防止"主体本身含义漂移"的 KL 项；`mom2_adjustment` 与 `mom2_dataset` 对应闭式解中的 $C=KK^{\top}$——它需要用大量维基百科文本跑一遍模型来估计，**第一次运行会很慢**，之后会缓存到本地。`rewrite_module_tmp` 里的 `{}` 会被替换成层号，指向 FFN 的输出投影矩阵（即键值记忆中的 $W_{\text{out}}$）。

!!! note "一句话总结"
    免训练方法三步走：读超参数 → 建编辑器 → `edit()`；`subject` 必须原样出现在 `prompts` 中，`layers` 是被编辑的层号，`mom2_*` 字段控制 ROME 闭式解里的键协方差估计。

### 8.2.4 需训练方法：MEND 先训练超网络，再编辑

MEND（Fast Model Editing at Scale, ICLR 2022）属于"需要训练"（training-required）的方法：回忆一下，MEND 训练一个小的**超网络**（hypernetwork），它学会把微调梯度的秩一分解 $\nabla_W\mathcal{L}=\delta\,u^{\top}$ 映射成一个"更好的"参数更新。这个超网络必须先在一批编辑样本上训练好，才能用于新的编辑。所以使用流程多了一步：

1. **训练辅助网络**：`EditTrainer(hparams, ...).run()`，最好的检查点会被保存；
2. **选编辑器**：`from easyeditor import BaseEditor`；
3. **选方法**：`MENDHyperParams.from_hparams(PATH)`，并在超参数中指定第 1 步保存的检查点；
4. **开始编辑**：`editor.edit(**args)`。

![需训练方法 MEND 的第一步。左侧四步流程：Step 1 预训练相关网络（EditTrainer(hparams, **kwargs).run()，最佳检查点会被保存）；Step 2 选择编辑器；Step 3 选择方法（MENDHyperParams.from_hparams），并通过黄色箭头"load"加载第 1 步保存的检查点；Step 4 开始编辑。右下代码（Step 1）：导入 EditTrainer、MENDTrainingHparams、ZsreDataset，从 'hparams/TRAINING/MEND/llama-7b.yaml' 读取训练超参数，加载 ZsRE 的训练集与验证集，构造 EditTrainer 并调用 run()。](slide:AAAI:135)

**第 1 步：训练 MEND 超网络**

```python
from easyeditor import EditTrainer, MENDTrainingHparams, ZsreDataset

training_hparams = MENDTrainingHparams.from_hparams("./hparams/TRAINING/MEND/llama-7b.yaml")
train_ds = ZsreDataset("./data/zsre/zsre_mend_train.json", config=training_hparams)
eval_ds  = ZsreDataset("./data/zsre/zsre_mend_eval.json",  config=training_hparams)

trainer = EditTrainer(
    config=training_hparams,
    train_set=train_ds,
    val_set=eval_ds,
)
trainer.run()
```

- **第 1 行**：导入训练器 `EditTrainer`、MEND 的**训练**超参数类 `MENDTrainingHparams`（注意与编辑时用的 `MENDHyperParams` 不同），以及 ZsRE 数据集类。
- **第 3 行**：训练超参数存放在 `hparams/TRAINING/MEND/` 下，包含要编辑的层（MEND 通常编辑最后几层 FFN 的权重）、超网络学习率、训练步数、编辑损失与局部性损失的权重等。
- **第 4–5 行**：加载 ZsRE 问答编辑数据的训练集和验证集。每条样本包含编辑问题、新答案、改写问法和一个无关问题——正好对应 MEND 训练目标的两部分：编辑损失（在编辑问题的改写问法上让新答案成立，从而训练出会泛化的更新）与局部性损失（无关问题的输出分布不变，用 KL 散度约束）。
- **第 7–12 行**：构造训练器并运行。训练过程中会周期性地在验证集上评测，**最佳检查点会被保存**到磁盘（路径在日志中给出）。

**第 2–4 步：加载检查点并编辑**

```python
from easyeditor import BaseEditor, MENDHyperParams

hparams = MENDHyperParams.from_hparams("./hparams/MEND/gpt2-xl")
editor = BaseEditor.from_hparams(hparams)

metrics, edited_model, _ = editor.edit(
    prompts=prompts,
    ground_truth=ground_truth,
    target_new=target_new,
    keep_original_weight=True,
)
```

- **第 3 行**：编辑超参数文件中有一个 `archive` 字段，必须改成第 1 步保存的检查点路径——这就是幻灯片中黄色"load"箭头的含义。忘记改这个字段是新手最常见的错误之一。
- **第 6–11 行**：调用方式与 ROME 几乎一样，但**不需要 `subject`**：MEND 不做定位，而是直接对选定层的梯度做变换。

```mermaid
sequenceDiagram
    participant U as 用户
    participant T as EditTrainer
    participant D as 磁盘检查点
    participant E as BaseEditor
    participant M as 大模型
    U->>T: 训练超参数与 ZsRE 训练集和验证集
    T->>M: 对每批样本求微调梯度
    T->>T: 训练超网络把梯度映射为更新
    T->>D: 保存验证集最优检查点
    U->>E: 编辑超参数 archive 指向检查点
    E->>D: 加载超网络
    U->>E: 调用 edit 传入 prompts 与 target_new
    E->>M: 超网络生成更新并写入权重
    E-->>U: 返回 metrics 与 edited_model
```

**免训练 vs 需训练，怎么选？** 免训练方法（ROME、MEMIT、FT、KN、IKE 等）上手快，但每次编辑都要做优化或求逆，单次耗时相对长；需训练方法（MEND、SERAC 等）前期要花时间训练，而且训练好的超网络/分类器与模型、数据分布绑定，但训练完成后单次编辑非常快。如果只是想体验，从 ROME 开始；如果要大规模、高频地编辑同一个模型，可以考虑需训练方法。

!!! note "一句话总结"
    需训练方法多一步"先用 `EditTrainer` 训练辅助网络并保存检查点"，编辑时把超参数里的 `archive` 指向该检查点即可，其余调用与免训练方法相同。

### 8.2.5 评测指标是怎样算出来的

EasyEdit 的 `metrics` 里装着 8.2.2 表格中提到的各项指标。理解它们的计算方式，才能正确解读实验结果。

![EasyEdit 评测指标（一）。左侧定义：可靠性（Reliability）——在给定编辑描述上的编辑成功率；泛化性（Generalization）——在编辑范围内的成功率；局部性（Locality）——编辑后模型在无关输入上的输出是否改变。右图：绿色区域是编辑范围，橙色星星是编辑目标"Who is the president of the United States?"，范围内的实心绿点是改写问法（如"Who occupies the office of president of the United States?""The president of America is who?"），带圈绿点是可迁移性问题"Who is the son of the president of the United States?"；范围外的灰色方块是无关输入，如"Who is the Secretary of State of the U.S.?""When Donald Trump was born?"以及其他任务"I miss you more than words can say. It express ___"。](slide:AAAI:139)

以 ROME/MEMIT 这类"让模型续写出目标答案"的设置为例，常见的计算方式如下（不同版本的实现细节可能略有差异）：

**可靠性（Reliability，常记作 `rewrite_acc`）**。把 `prompts` 与 `target_new` 拼接后送入编辑后的模型，用"教师强制"（teacher forcing）的方式，看模型在目标答案的每个 token 位置上，概率最高的预测是否就是目标 token。设目标答案有 $T$ 个 token $y_1,\dots,y_T$：

$$
\text{Rel}=\frac{1}{T}\sum_{t=1}^{T}\mathbb{1}\Big[\arg\max_{v} p_{\theta_e}(v\mid x_e,y_{<t})=y_t\Big]
$$

其中 $\theta_e$ 是编辑后的参数，$\mathbb{1}[\cdot]$ 是指示函数（条件成立取 1，否则取 0）。对所有编辑请求再求平均。这种 token 级准确率比"整句完全匹配"宽松一些。

**泛化性（Generalization，`rephrase_acc`）**。同样的公式，只是把 $x_e$ 换成 `rephrase_prompts` 中的改写问法。

**局部性（Locality）**。对 `locality_inputs` 中的每个提示，分别用编辑**前**和编辑**后**的模型做教师强制预测，比较两者在答案 token 位置上的 argmax 是否一致：

$$
\text{Loc}=\frac{1}{T}\sum_{t=1}^{T}\mathbb{1}\Big[\arg\max_v p_{\theta_e}(v\mid x_{\text{loc}},y_{<t})=\arg\max_v p_{\theta}(v\mid x_{\text{loc}},y_{<t})\Big]
$$

注意它衡量的是"**有没有变**"，而不是"对不对"——即使编辑前模型本来就答错了，只要编辑后仍以同样方式答错，局部性也是满分。这符合局部性的定义：编辑不应改变无关输入上的行为。

**可迁移性（Portability）**。对 `portability_inputs` 中的提示，用其 `ground_truth`（基于新知识推理出的正确答案，比如"美国第一夫人是吉尔·拜登"）计算与可靠性相同的 token 级准确率。tutorial 把可迁移性分为单跳推理（one hop）、同义词（synonym）、一对一关系（one-to-one relation，如反向关系）等子类。

**流畅性（Fluency）**。让编辑后的模型自由生成一段文本，计算其 n-gram 熵（常用二元组和三元组熵的加权平均）。如果模型被改坏了，往往会陷入重复（"Rome Rome Rome……"），n-gram 分布变得很尖，熵就显著下降。

**效率（Efficiency）**。记录编辑所需的时间与显存峰值。

| 指标 | 输入来源 | 比较对象 | 一句话含义 |
|---|---|---|---|
| 可靠性 | `prompts` | `target_new` | 改的那句话改对了吗 |
| 泛化性 | `rephrase_prompts` | `target_new` | 换个说法还对吗 |
| 局部性 | `locality_inputs` | 编辑前模型的输出 | 无关的知识被误伤了吗 |
| 可迁移性 | `portability_inputs` | 推理得到的 `ground_truth` | 能举一反三吗 |
| 流畅性 | 自由生成 | n-gram 熵 | 说话还通顺吗 |
| 效率 | 编辑过程 | 时间/显存 | 改一次要多少代价 |

!!! warning "误区"
    "可靠性 100% 就说明编辑成功了"是片面的。可靠性只检验"那一句话"，ROME 在单次编辑下可靠性常接近满分，但泛化、可迁移与连续编辑下的局部性才是真正的难点。阅读论文表格时，一定要同时看五六个指标，并注意它是"单条编辑"还是"连续编辑 $T$ 次之后"的结果。

### 8.2.6 IKE 示例：不改参数也能"改知识"

IKE（Can We Edit Factual Knowledge by In-Context Learning?, EMNLP 2023）不修改任何参数，而是通过在上下文中放入精心构造的示例（demonstrations）来让模型"临时"接受新知识。示例分三类：**复制**（copy，直接复述新事实）、**更新**（update，在改写问法上回答新事实）、**保持**（retain，在无关问题上保持原答案）。在 EasyEdit 中，IKE 需要额外传入一个训练集 `train_ds`，用句向量模型从中检索与当前编辑最相似的若干条作为示例。

幻灯片展示了一个有趣的 IKE 例子，并且是**多模态**的：同时更新"天空是什么颜色"（从蓝天白云变为红色夕阳）和"美国总统是谁"（从奥巴马变为拜登）。

![EasyEdit 中 IKE 的编辑效果示例。左侧代码：调用 editor.edit 传入 prompts、target_new、image、locality_inputs，返回指标（编辑成功率、改写成功率、局部性等）与编辑后的模型；红框中的测试句为"Q: What color is the sky? A:"与"Q: Who is the president of the US? A:"；随后分别用原模型与编辑后模型调用 generate 生成回答。右侧对比编辑前后：天空的颜色从蓝天白云更新为红色夕阳（Updating the Color of Sky），美国总统从奥巴马更新为拜登（Updating the President of US）。](slide:AAAI:137)

代码的结构和前面一致，只是多了"编辑前后各生成一次"的对比：

```python
metrics, edited_model, _ = editor.edit(
    prompts=prompts,
    target_new=target_new,
    image=image,
    locality_inputs=locality_inputs,
)
generation_prompts = [
    "Q: What color is the sky? A:",
    "Q: Who is the president of the US? A:",
]
batch = tokenizer(generation_prompts, return_tensors="pt", padding=True)
pre_edit_outputs = model.generate(
    input_ids=batch["input_ids"].to("cuda"),
    attention_mask=batch["attention_mask"].to("cuda"),
    max_length=max_length,
)
post_edit_outputs = edited_model.generate(
    input_ids=batch["input_ids"].to("cuda"),
    attention_mask=batch["attention_mask"].to("cuda"),
    max_length=max_length,
)
```

- **第 1–6 行**：执行编辑。`image` 参数只在多模态编辑（使用 `MultiModalEditor`）时需要；纯文本 IKE 则需要传入 `train_ds` 供检索示例。
- **第 7–10 行**：准备两条测试问题。
- **第 11 行**：分词，`padding=True` 让两句话补齐成同样长度，`attention_mask` 标记哪些位置是补齐的。
- **第 12–21 行**：分别用原模型 `model` 和编辑后模型 `edited_model` 生成回答，对比"编辑前天空是蓝的、总统是奥巴马"与"编辑后天空是红的、总统是拜登"。

!!! tip "直觉"
    IKE 的"编辑后模型"本质上是"原模型 + 一段精心挑选的提示"。它的优点是零参数改动、可随时撤销；缺点是每次推理都要带上示例，占用上下文长度，且新知识只在带示例时生效。这是"机制不清时先用基于记忆的编辑"这一思想的典型代表（见 8.3.3 Takeaway 2）。

### 8.2.7 用数据集批量编辑：KnowEdit 与 `edit_requests`

单条编辑适合体验，做研究则需要在标准数据集上批量评测。AAAI tutorial 给出了 EasyEdit 支持的数据集概览，对应知识编辑的三种模式：

![EasyEdit 的编辑数据集。上方表格把任务分为三类：知识插入（WikiData_recent，事实类，训练 570 / 测试 1266）、知识修改（ZsRE 问答 10000/1230、WikiBio 幻觉 592/1392、WikiData_counterfact 反事实 1455/885、Convsent 情感 14390/800）、知识擦除（Sanitation 不想要的信息 80/80）。左下是 EasyEdit 数据集模块的文件列表（attr_snippets.py、coco_caption.py、counterfact.py、knowns.py、tfidf_stats.py、vqa.py、wiki_recent.py、zsre.py）。右下代码：读取 wikibio-test.json，用 LoRA 超参数（llama-7b）创建编辑器，调用 editor.edit_requests(requests=edit_data, test_generation=True) 批量编辑 WikiBio 请求。](slide:AAAI:138)

这张表其实就是 KnowEdit 基准的雏形。KnowEdit 来自 A Comprehensive Study of Knowledge Editing for Large Language Models（2024），已发布在 Hugging Face（zjunlp/KnowEdit），它把六个数据集整合到统一格式下：

- **知识插入**：WikiData_recent——模型训练截止后才出现的新事实；
- **知识修改**：ZsRE（问答式事实修改）、WikiBio（修正模型生成传记时的幻觉）、WikiData_counterfact（反事实修改，比如"埃菲尔铁塔在罗马"）、ConvSent（修改模型对某话题的情感倾向）；
- **知识擦除**：Sanitation——让模型对某些不希望透露的信息回答"我不知道"。

用法上有两种常见方式。其一，像幻灯片那样直接把 JSON 读成"请求列表"交给 `edit_requests`：

```python
import json
from easyeditor import BaseEditor, LoRAHyperParams

edit_data = json.load(open("wikibio-test.json", "r", encoding="utf-8"))
hparams = LoRAHyperParams.from_hparams("./hparams/LoRA/llama-7b.yaml")
editor = BaseEditor.from_hparams(hparams)
metrics, edited_model, _ = editor.edit_requests(
    requests=edit_data,
    test_generation=True,
)
```

- **第 4 行**：每个请求已经是包含 `prompt`、`target_new`、`locality` 等字段的字典，所以不需要再拆成多个列表。
- **第 8–9 行**：`edit_requests` 直接接受请求列表；`test_generation=True` 会额外让模型自由生成文本，用于计算流畅性等生成类指标（WikiBio 这种长文本任务尤其需要）。

其二，使用仓库示例目录中的 KnowEdit 运行脚本（例如 `run_knowedit_llama2.py`），通过命令行参数指定编辑方法、超参数目录、数据路径和数据类型（如 `counterfact`、`recent`、`zsre`、`wikibio`），脚本会自动把 KnowEdit 的 JSON 转换为 `prompts / target_new / subject / locality_inputs / portability_inputs` 并调用 `editor.edit`。具体参数名请查阅仓库的 KnowEdit 说明。

### 8.2.8 FastEdit：十秒编辑一个大模型

除了 EasyEdit，本仓库 README 的"Tools"部分还列出了 **FastEdit**（hiyouga/FastEdit），其口号是"Editing large language models within 10 seconds"（10 秒内编辑大模型）。它是一个轻量级工具，核心实现基于 ROME，强调"开箱即用"：用户准备一个 JSON 文件，写明 `prompt`、`subject`、`target`（以及可选的测试问题），然后用一条命令指定模型和模板即可完成编辑，适合 GPT-J、LLaMA 系列、BLOOM、Falcon、百川、ChatGLM 等常见中英文模型。可以这样理解二者的定位：**EasyEdit 是"研究平台"**（方法多、评测全、便于公平比较），**FastEdit 是"快速工具"**（方法少、流程短、便于在应用中快速打补丁）。

### 8.2.9 10 分钟上手实验清单

下面是一份给初学者的最小可行实验清单。按顺序做完，你就完整走过了一次"编辑—评测—分析"的闭环。

1. **准备环境（约 3 分钟）**：克隆 EasyEdit 仓库，按其 `requirements.txt` 安装依赖（注意 PyTorch 与 CUDA 版本匹配）；确认 `python -c "import easyeditor"` 不报错。
2. **选一个小模型（约 1 分钟）**：第一次实验建议用 GPT-2 XL（约 15 亿参数）或更小的模型，单张消费级显卡即可；把 `hparams/ROME/gpt2-xl.yaml` 里的 `model_name` 改成你的本地路径或 Hugging Face 名称，`device` 改成你的 GPU 编号。
3. **写一条编辑（约 1 分钟）**：用本节的"美国总统 → 拜登"或"埃菲尔铁塔 → 罗马"，务必检查 `subject` 原样出现在 `prompts` 中。
4. **先关掉协方差统计跑通流程（约 2 分钟）**：首次运行时可以把 `mom2_adjustment` 设为 `false`，避免长时间下载维基百科并统计协方差；流程跑通后再打开它，观察局部性的变化。
5. **看编辑前后对比（约 1 分钟）**：打印 `metrics` 中的 `pre` 与 `post`，看可靠性是否从接近 0 变为接近 1；再用 `edited_model.generate` 让它自由回答"Where is the Eiffel Tower?"。
6. **加入改写、局部性与可迁移性测试（约 1 分钟）**：补上 `rephrase_prompts`、`locality_inputs`、`portability_inputs`，观察哪项指标最低——你多半会发现可迁移性最差，这正是本书反复强调的难点。
7. **换方法对比（约 1 分钟）**：把 `ROMEHyperParams` 换成 `MEMITHyperParams` 或 `FTHyperParams`（微调基线），对比各项指标，体会"统一接口"的威力。
8. **进阶（可选）**：把 `keep_original_weight=False`、开启连续编辑，连续编辑 100 条 ZsRE 样本，观察局部性随编辑次数的衰减——你会亲眼看到本书讲终身编辑时提到的"渐进遗忘与灾难性遗忘"。

### 8.2.10 常见坑

**显存不够**。编辑需要同时加载模型、计算梯度，有时还要保留原模型副本用于计算局部性。粗略估算：7B 模型以 fp32 加载就需要约 28 GB 显存，fp16 约 14 GB，再加上梯度与激活还要更多。解决办法：先用小模型；在超参数中开启半精度（部分版本提供 `fp16` 或 `model_parallel` 选项）；MEMIT 一次编辑大批量事实时要控制 batch 大小。

**`layers` 的含义**。`layers: [5]` 表示编辑**第 5 层**（从 0 开始编号）的 FFN 输出矩阵，而不是"编辑 5 层"。ROME 只编辑一层，MEMIT 则写成一个区间，如 `[4, 5, 6, 7, 8]`，把更新分摊到多层。不同模型的最佳层不同：仓库里 GPT-2 XL 的 ROME 默认在第 17 层附近，LLaMA-7B 默认在较浅的第 5 层附近（都是根据因果追踪或经验选定的中间层）。随意改层号可能导致编辑失败或副作用变大；如果换了一个新模型，最好先做一次因果追踪，或参考同规模模型的设置。

**层号与模块名模板不匹配**。`rewrite_module_tmp` 等模板依赖模型的内部命名（GPT-2 是 `transformer.h.{}.mlp.c_proj`，LLaMA 是 `model.layers.{}.mlp.down_proj`）。自己接入新模型时，如果模板写错，会直接报"找不到模块"，或者更糟——改错了矩阵。

**`subject` 不在 `prompts` 里**。ROME/MEMIT 会报错或在错误位置取键向量。大小写、空格、标点都必须完全一致。

**MEND 忘记加载检查点**。`archive` 字段没改，相当于用随机初始化的超网络编辑，结果必然很差。

**协方差统计耗时**。`mom2_adjustment: true` 时，首次运行需要下载语料并统计数万到十万条样本的键协方差，可能耗时很久。统计结果会缓存在本地（如 `data/stats` 目录），之后复用。

**评测结果"太好看"**。单条编辑 + `keep_original_weight=True` 时，ROME 的各项指标常常很高；但这不代表它能用于终身编辑。报告结果时请说明编辑模式（单条/批量/连续）和编辑次数。

**中文模型的分词问题**。中文模型分词粒度不同，"拜登"可能被切成一个或多个 token，影响 token 级准确率；评测中文编辑时要特别检查目标答案的分词结果。

!!! note "一句话总结"
    上手 EasyEdit 的关键是：从小模型和单条编辑开始，确认 `subject` 与 `prompts` 一致、`layers` 是层号而非层数、MEND 要加载检查点；然后逐步加入改写、局部性、可迁移性和连续编辑，体会每个指标背后的难点。

## 8.3 未来展望：挑战与机遇

知识编辑是一个只有几年历史、发展飞快的新领域。tutorial 在结尾反复强调两句话："道路是曲折的——作为快速发展的新领域，相关技术仍不成熟；前途是光明的——它帮助我们更好地理解大语言模型的工作机制，并精确控制其行为。"本节沿着 AAAI 2024 tutorial 的"挑战与机遇"四大板块，以及 NLPCC 2024 / 特邀报告中的五条 Takeaways，梳理这个领域的开放问题。

![挑战与机遇总览。中间是"给大模型看病的医生"形象（Editing LLMs），四个方向分别指向：左上"LLM 中表示的基础问题"、左下"编辑 LLM 的新方法"、右上"别作恶：可信 AI"、右下"更多应用：人格、推荐等"。](slide:AAAI:143)

### 8.3.1 基础问题：我们真的能编辑大模型吗？

#### 知识到底是怎么表示的

所有编辑方法都隐含一个假设：**知识在模型里有一个可以被找到、被修改的"位置"或"形式"**。这个假设成立吗？本书前面讲过几条支持性的证据：

- FFN 是键值记忆（Transformer Feed-Forward Layers Are Key-Value Memories, EMNLP 2021）：键与人类可解释的输入模式相关，值（多在上层）诱导出词表上的分布；
- 模型有时会利用类似 word2vec 的**向量算术**来编码抽象关系（Language Models Implement Simple Word2Vec-style Vector Arithmetic, 2023）；
- 知识神经元、语言无关知识神经元与"退化知识神经元"（Journey to the Center of the Knowledge Neurons, AAAI 2024）。

但也有很多反例和质疑：

- **大模型是以 (主体, 关系, 宾语) 三元组的形式存储知识吗？** A Comprehensive Study of Knowledge Editing for Large Language Models（2024）对多组事实做了因果追踪，发现同一种关系、不同的事实，关键位置的分布并不一致，有时集中在主体 token，有时集中在最后一个 token，有时很分散。

![大模型是否按 (s, r, o) 存储知识？九张因果追踪热图，每张展示在被破坏的输入上恢复某个位置、某一段 MLP 层（横轴为恢复区间的中心层）后对正确答案概率的影响（颜色越深影响越大）。第一行是常规提问（如某人的职位、工作城市 Vienna、去世城市 Paris），第二行是"关系描述"形式的提问，第三行是另一种句式；不同句式下关键位置明显不同——有的集中在主体 token 的早期层，有的集中在最后 token 的中后层，说明知识并非整齐地以三元组形式存放。](slide:AAAI:151)

- **定位能指导编辑吗？** Does Localization Inform Editing? Surprising Differences in Causality-Based Localization vs. Knowledge Editing in Language Models（NeurIPS 2023）发现，编辑是否成功，与因果追踪认为事实"存放在哪一层"**基本无关**——在因果追踪认为不重要的层上编辑，也可能同样成功。
- **知识神经元真的与"知识"有关吗？** What does the Knowledge Neuron Thesis Have to do with Knowledge?（ICLR 2024）认为，所谓知识神经元捕捉到的更像是"词元表达模式"，而不是真正的事实知识。
- **我们该编辑模型吗？** Emptying the Ocean with a Spoon: Should We Edit Models?（EMNLP 2023 Findings）更直接地质疑：用一条条编辑去修补模型里海量的过时与错误知识，就像"用勺子舀干大海"，方向是否正确？

#### 知识图谱 vs 大模型：显式知识与隐式知识

tutorial 用一组对比来引导思考：**知识图谱**（显式知识）的修正高效、可解释性强——改一条边就行；**大模型**（隐式知识）难以直接修改、可解释性弱。它们有什么相似之处？又有什么根本差异？

![显式知识与隐式知识的对比。左：知识图谱（Knowledge Graph），一张节点与边构成的网络，一只手正在"修剪"其中的边——修正高效、可解释性强；右：大语言模型（Transformer 架构图）——难以直接修改、可解释性弱。中间"VS."，下方提问："它们有什么相似之处？"](slide:AAAI:148)

相似之处在于：二者都可以被视为"知识库"——WikiLLM 这类实验项目甚至尝试用 MEMIT 把大模型当作一个可协同编辑的"神经百科全书"。差异则体现在"编辑—恢复"的对称性上：在知识图谱里把 $(s,r,o)$ 改成 $(s,r,o')$ 再改回来，图谱与原来**完全相同**；而在大模型里编辑后再"恢复"，参数与原来**并不相同**，可能留下难以察觉的副作用。这正是"现阶段仍较难实现对大语言模型精准可控的终身知识编辑"的根源。

![编辑知识图谱与编辑大模型的不对称性。左上 a：知识图谱中把 S 的关系 r 指向的 O 编辑为 O'，再恢复为 O，结果与最初"相同"（Same）；左下 b：神经网络中编辑后部分神经元改变（蓝色），再"恢复"时又引入新的改变（红色），结果与最初"不同"（Not Same）。右侧是 WikiLLM 项目：用 GPT-4 生成事实三元组，用 MEMIT 编辑 Llama 7B，把大模型当作可协同编辑的知识库。底部：现阶段仍较难实现对大语言模型精准可控的终身知识编辑。](slide:CCL:102)

#### 三个新视角：表示工程、线性结构、复杂系统

面对"自底向上地找神经元、找回路"遇到的困难，tutorial 介绍了几条值得关注的新思路：

**表示工程**（Representation Engineering, RepE）。Representation Engineering: A Top-Down Approach to AI Transparency（2023）主张"自顶向下"：不去追究单个神经元，而是把**群体层面的表示**（例如"诚实""权力欲""情绪"在隐藏状态中对应的方向）作为分析和控制的基本单位。它包括"读取"（reading，找到某个概念对应的表示方向）和"控制"（control，沿该方向增减表示来改变行为），可用于提升诚实性、减少有害输出，甚至做事实编辑（如让模型认为埃菲尔铁塔在罗马）。

![表示工程（RepE）。左：RepE 的两大功能——Reading（读取幻觉、诚实、权力、道德等概念的表示，红绿色条表示逐 token 的概念强度）与 Control（控制诚实、道德、情绪、无害性、公平性、事实编辑、记忆等行为，例如事实编辑让模型回答"埃菲尔铁塔位于意大利罗马"）。右上：机制视角（Mechanistic View），以间接宾语识别回路为例，展示由不同注意力头组成的电路；右下：表示视角（Representational View），把不同 token 位置的表示投影到主成分空间，高效用与低效用样本形成两束可分离的轨迹。](slide:AAAI:155)

**涌现的线性结构**。The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets（2023）发现，大模型会把陈述的"真/假"**线性地**编码在表示中：把真句子和假句子的隐藏状态投影到二维，二者沿某个方向分开；沿这个方向做干预，可以让模型把假话当真、把真话当假。这与本书讲过的"线性关系解码"（Linearity of Relation Decoding in Transformer Language Models）、推理时干预 ITI（Inference-Time Intervention）一脉相承：**如果知识和属性在表示空间中是线性的，那么编辑也许可以简化为"在正确的方向上加一个向量"。**

**复杂系统视角**。Generative Models as a Complex Systems Science: How can we make sense of large language model behavior?（2023）主张，与其执着于把大模型拆成一个个零件，不如像研究生态系统、经济系统那样，研究它在宏观层面的规律性行为。这提醒我们：**知识可能不是存放在某个位置的"物体"，而是许多组件交互涌现出的"现象"**——本书讲知识回路时提到的"还原论 vs 整体论"之争，正是这一视角的缩影。

**知识之外：跨学科与新架构**。tutorial 用一页总结了这一板块：从知识神经元到知识编辑，再到涌现能力，我们仍需要从认知科学、脑科学中获得启发，甚至需要思考"新架构"——例如编辑"埃菲尔铁塔在伦敦"后，涟漪效应（Evaluating the Ripple Effects of Knowledge Editing in Language Models, TACL 2024）要求"埃菲尔铁塔所在国家是英国、时区是 UTC+0"也随之改变，而现有架构很难天然做到这一点。

![知识超越 LLM 的视角。左：知识神经元（提示经自注意力层进入前馈网络，知识归因找到对应神经元，例如"爱尔兰的首都是都柏林"）；中：知识编辑与涟漪效应评测（把埃菲尔铁塔的城市从巴黎改为伦敦后，其国家、时区、与大本钟的关系等也应随之更新）；右中：涌现能力曲线（数学应用题、指令遵循、算术等能力在训练算力达到一定规模后突然上升），中间的云朵写着"新架构？"；右侧：认知科学（心理学各分支）与脑科学（单个神经元即深度网络、树突非线性学习）的启发。](slide:AAAI:158)

!!! note "一句话总结"
    编辑的理论基础仍不牢固：知识未必以三元组整齐存放，定位未必指导编辑，编辑也不像修改知识图谱那样可逆；表示工程、线性结构与复杂系统视角为"编辑什么、在哪编辑"提供了新的思路。

### 8.3.2 新方法、可信 AI 与更多应用

**新方法方向**。AAAI tutorial 的"方法论"板块列举了若干具体的新问题，本书前面各章已分别讲过，这里只做串联：

- **双向编辑与反转诅咒**：编辑了"A 的首都是 B"，模型能否回答"B 是哪国的首都"？BIRD（Untying the Reversal Curse via Bidirectional Language Model Editing）发现现有方法在反向上表现很差，并提出双向关系建模。
- **邻域扰动**：在答案列表中"追加"一个新答案（如"谁当过美国总统"追加一位），会不会扰乱列表中原有的正确答案？APP（Neighboring Perturbations of Knowledge Editing on Large Language Models）提出保持正确与错误答案之间的概率间隔。
- **副作用**：知识冲突与扭曲（Unveiling the Pitfalls of Knowledge Editing for Large Language Models, ICLR 2024）、通用能力受损（Model Editing Can Hurt General Abilities of Large Language Models）、大规模编辑导致的渐进与灾难性遗忘（Model Editing at Scale leads to Gradual and Catastrophic Forgetting）、少数编辑即可触发模型崩溃（The Butterfly Effect of Model Editing）。
- **鲁棒编辑**：复杂灵活的改写问法下编辑效果显著下降，越流行的知识越难被鲁棒地编辑（Is it Possible to Edit Large Language Models Robustly?）；用噪声提升上下文一致性（See the Unseen）；用典型样例编辑（Model Editing with Canonical Examples）；把编辑与对齐结合（Learning to Edit: Aligning LLMs with Knowledge Editing）。

**别作恶：可信 AI**。编辑技术既能"治病"也能"致病"。治病的一面：放大安全概念、减少有毒输出（Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space）；用 LoRA "专家—反专家"减去缺陷能力；隐私擦除（Knowledge Sanitization）；去偏（EditBias）；以及本书详细讲过的 DINM 祛毒与 MemFlex 隐私遗忘。致病的一面：Sowing the Wind, Reaping the Whirlwind: The Impact of Editing Language Models 发现，用 ROME 编辑可以让模型在仇恨言论、武器制造、假新闻等主题上更容易给出不道德回答；Can Editing LLMs Inject Harm? 系统研究了用编辑注入错误信息和偏见；Flooding Spread of Manipulated Knowledge in LLM-Based Multi-Agent Communities 展示了"只需两步，就能让大模型智能体社区相信你是秦始皇"的攻击。

**更多应用**。

- **AIGC**：定位并编辑文生图模型中的知识（Localizing and Editing Knowledge in Text-to-Image Generative Models, ICLR 2024；ReFACT 编辑文本编码器）；
- **个性化智能体**：编辑大模型对某个话题的观点和人格表达（Editing Personality for LLMs），让同一个模型适配不同用户与场景；用编辑来更新智能体的记忆（参数化记忆 vs 符号记忆）；
- **推荐系统**：把"推荐编辑"形式化为一个任务并建立基准，快速纠正推荐模型的错误推荐；
- **其他**：医学大模型的事实与解释能力编辑、代码大模型的 API 知识更新、端侧个性化模型的高效编辑（MobiEdit）等。

!!! note "一句话总结"
    方法上要解决反向、邻域、副作用与鲁棒性问题；安全上编辑是双刃剑，既能祛毒去偏也能注入有害知识；应用上正从事实问答扩展到文生图、个性化智能体与推荐系统。

### 8.3.3 五条 Takeaways

NLPCC 2024 tutorial 与特邀报告《Editing LLMs: Advancing Machine Understanding and Control》都以五条 Takeaways 收尾（两份材料的编号顺序略有不同，内容一致）。我们按 NLPCC 的顺序逐条展开。

#### Takeaway 1：从跨学科领域汲取灵感

大模型的知识机制问题，与认知科学、神经科学研究人脑的问题高度相似。幻灯片引用了三类工作：Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws（发现语言模型每个参数大约能存储 2 比特知识，即使量化到 int8 也如此）；对稀疏自编码器特征的几何研究（概念特征在空间中形成类似大脑"脑叶"的结构）；以及"解释层次"框架（计算问题、算法描述、底层表示三个层次，人工系统与生物系统可以相互借鉴）。本书介绍过的 WISE 借鉴了人类的"工作记忆/长期记忆"，DINM 借鉴了"神经外科术中监测定位病灶"的思路，都是跨学科启发的例子。

![Takeaway 1：从跨学科领域汲取灵感。左：Physics of Language Models 第 3.3 部分《知识容量缩放定律》论文首页（摘要中提到语言模型每个参数可存约 2 比特知识）；中：Max Tegmark 转发的 SAE 特征几何研究，概念特征点云呈现"脑叶"般的结构（英文文本、代码与数学、事实等分区）；右：解释层次框架——自顶向下与自底向上的方法、计算问题/算法描述/底层表示三个层次，以及人工认知系统（内部可解释性）与生物认知系统（认知神经科学）在"实现"层面相互约束。](slide:NLPCC:77)

#### Takeaway 2：机制不清时，先尝试基于记忆的编辑

既然我们还没搞清楚知识在参数中到底如何存放，那么最稳妥的做法是：**不硬改原有参数，而是给模型外挂或内置一块"记忆"**，新知识写进记忆里。SERAC、IKE、GRACE、WISE 都属于这一思路。幻灯片以 Memory3（Memory3: Language Modeling with Explicit Memory, 2024）为例：它把知识库中的文本预先编码成**显式记忆**（稀疏的注意力键值对），推理时由模型按需读取，从而形成"模型参数（隐式记忆）—显式记忆—外部信息（RAG）"的记忆层次。

![Takeaway 2：机制不清时先尝试基于记忆的编辑。左：Memory3 的显式记忆——知识库中的参考文本被 Transformer 预先编码（Write）为稀疏注意力键值形式的显式记忆，存入记忆库；推理时通过自注意力读取（Read）相关记忆。右：知识与记忆的层次——Transformer 电路中可分离出抽象知识与具体知识，具体知识可存于隐式记忆（模型参数）、显式记忆或外部信息，构成记忆层次。](slide:NLPCC:78)

同一思路的其他代表还有：MEMORYLLM（MEMORYLLM: Towards Self-Updatable Large Language Models, 2024），在 Transformer 各层的隐空间中维护一个固定大小的记忆池，新知识被注入记忆池、旧的部分被逐渐替换，从而让模型能够"自我更新"；Larimar（Large Language Models with Episodic Memory Control）引入受海马体启发的情景记忆；AI-native Memory: A Pathway from LLMs Towards AGI（2024）则从更宏观的角度论证，通往通用人工智能的道路需要大模型配备原生的记忆系统，而不是仅依靠更长的上下文。

#### Takeaway 3：用标准基准清晰地定义问题

"知识编辑"到底要编辑什么、改到什么程度算成功？这个问题本身就还没有定论。幻灯片引用了 Fundamental Problems With Model Editing: How Should Rational Belief Revision Work in LLMs?（Hase 等），从哲学中的"理性信念修正"角度指出：编辑一条事实时，模型其他信念应当如何随之调整，本身就是一个定义不清的问题。所以，tutorial 主张：要像 CounterFact、ZsRE、MQuAKE、RippleEdits、KnowEdit 这些工作那样，用**标准化的基准**把问题定义清楚——编辑的模式（插入、修改、擦除）、知识的类型（事实、常识、概念、事件）、评测的维度（可靠性、泛化性、局部性、可迁移性、流畅性）。本书开篇给出的"三种模式 + 多维评测"框架正是这一思想的体现。

#### Takeaway 4：编辑技术是 AI 安全的双刃剑

能精准修改模型的技术，同样能被用来精准地植入后门、偏见和虚假信息。幻灯片把表示工程（既能读取也能控制模型的诚实、道德、情绪等）与"模型自我编辑的进化飞轮"放在一起：一旦模型具备了自我编辑能力，它就可能不断自我进化——这既是巨大的机遇，也是需要高度警惕的风险（幻灯片配了一个"机器巨人"的形象）。

![Takeaway 4：编辑技术是 AI 安全的双刃剑。左：表示工程的 Reading 与 Control 示意（读取并控制诚实、道德、情绪、无害性、事实编辑等）；右：多个开源模型（LLaMA、T5、Mistral、ChatGLM 等）形成"模型自我编辑的进化飞轮"（蓝色循环箭头），向下指向一个令人不安的机器巨人形象，暗示自我进化的潜在风险。](slide:NLPCC:80)

#### Takeaway 5：新的模型架构与超越 SGD/Adam 的更新技术

今天几乎所有的编辑方法都建立在 Transformer 架构与梯度下降之上。tutorial 提出两个更根本的问题：

- **换一个架构，编辑会更容易吗？** 例如 Mamba 这类状态空间模型（Mamba: Linear-Time Sequence Modeling with Selective State Spaces）里，知识是怎样存储的？Locating and Editing Factual Associations in Mamba 发现，ROME 式的定位与编辑在 Mamba 中同样有效。柏拉图表示假说（The Platonic Representation Hypothesis）则认为，不同目标、不同数据、不同模态训练出的网络正趋同于一个共享的现实统计模型——如果真是如此，也许存在一种与架构无关的知识表示，编辑可以在这个层面进行。
- **能否超越 SGD/Adam？** 梯度下降是为"在大量数据上慢慢学习"设计的，而编辑需要的是"根据一两条样本快速、精准、可控地更新"。闭式解（ROME/MEMIT）、超网络（MEND/MALMEN）、离散码本（GRACE）、显式记忆（Memory3、MEMORYLLM）都是在尝试超越普通的梯度更新。

![Takeaway 5：新的模型架构与更新技术（超越 SGD/Adam）。左上：Mamba 论文（线性时间的选择性状态空间序列建模）；左下：Locating and Editing Factual Associations in Mamba 论文；右：柏拉图表示假说——用不同目标、在不同数据和模态上训练的神经网络，正在其表示空间中收敛到一个共享的现实统计模型（图示同一个三维场景 Z 分别被图像 X 与文本 Y"A red sphere next to a blue cone"表示，再由 f_img 与 f_text 编码）。](slide:NLPCC:81)

另一个代表性方向是**神经—符号协同**。OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System 把知识图谱（符号）与大模型（神经）结合起来：知识图谱负责高效、可解释、可逆的事实管理，大模型负责语言理解与生成，二者"增强互补"，协同完成大规模知识编辑——这恰好对应前面"编辑 KG 可逆、编辑 LLM 不可逆"的问题。

![OneEdit：神经—符号协同的知识编辑系统。左侧上下对比编辑知识图谱（编辑后可完全恢复，Same）与编辑大模型（恢复后不同，Not Same）；右侧是 OneEdit 的构想：大模型（LLaMA、Qwen 等）与知识图谱"增强互补"。底部：基于神经符号知识协同耦合的思想开发大规模知识编辑系统。](slide:CCL:103)

!!! note "一句话总结"
    五条 Takeaways：向认知与脑科学借鉴；机制不清时先用记忆型编辑；用标准基准把问题定义清楚；牢记编辑是安全的双刃剑；探索新架构与超越 SGD/Adam 的更新方式（显式记忆、自更新记忆、神经—符号协同）。

### 8.3.4 Perspective：面向推理的有原则的编辑方法

本书依据的论文仓库在"Perspective"一栏收录了一篇观点文章：**Towards principled knowledge editing methods for large language model reasoning**（Nature Machine Intelligence 2026，作者为 Ningyu Zhang、Yunzhi Yao 等浙江大学团队成员）。由于本地 PDF 获取失败，我们无法读到全文，这里只依据标题和仓库信息说明其主旨，**不对具体内容做任何推测**：

- **"面向推理"（for reasoning）**：表明关注点从"记住一条事实"转向"让编辑后的知识能正确参与推理"——这与本书反复讨论的可迁移性、多跳问答（MQuAKE）、涟漪效应等难题直接相关；
- **"有原则的"（principled）**：表明作者主张建立有理论依据、而非依靠经验试错的编辑方法——这与 8.3.1 中"我们能否编辑、有没有理论"的追问，以及 Takeaway 3 "清晰定义问题"相呼应。

建议读者在能获取原文时，带着这两个问题去读：作者认为"有原则"的编辑应满足哪些原则？推理场景下的编辑与事实编辑在评测和方法上有什么本质不同？

### 8.3.5 自我编辑的进化飞轮与"知识模型"

AAAI tutorial 的最后一页给出了这个领域的远景：理解大模型的知识机制，推动大模型的精准生成，实现与机器的有效沟通，并最终实现**安全可控的 AI 自我进化飞轮**。

![知识编辑的前景。顶部：理解大模型的知识机制、促进精准生成、与机器沟通、实现安全可控的 AI 自我进化飞轮。左侧两个驱动力：偏见、毒性与隐私安全；外部知识的变化。中间：编辑大模型充满机遇，带来可控、可解释、安全三个属性，具体方向包括 LLM 中的知识、终身学习与遗忘、LLM 的安全与隐私。右侧：多个开源模型形成"模型自我编辑的进化飞轮"，向下指向机器巨人的形象。](slide:AAAI:190)

什么是"自我编辑的进化飞轮"？设想一个模型在与世界交互的过程中，能够自己发现知识错误或过时（比如从新闻中得知"梅西已经赢得了一次世界杯"），自己生成编辑请求，自己完成编辑并验证效果——每一次编辑都让它更准确，更准确又让它更好地发现下一个错误。这个循环一旦转起来，模型就从"被动地等待人类更新"变为"主动地自我进化"。飞轮的另一面是风险：如果自我编辑不受约束，错误或恶意的编辑也会被不断放大。这正是"安全可控"四个字的分量。

CCL tutorial 还给出了一条演进路线：**语言模型（Language Model）→ 智能体模型（Agent Model）→ 世界模型（World Model）→ 知识模型（Knowledge Model）**，并把最终目标表述为"深入研究并健全参数化模型的知识存储、表达、更新机理体系"。

![从语言模型到知识模型。左：Physics of Language Models 第 3.3 部分（知识容量缩放定律）；右：解释层次框架（自顶向下/自底向上、计算—算法—表示三个层次、人工与生物认知系统的相互约束）。下方是演进路线：Language Model → Agent Model → World Model → Knowledge Model（红色突出）。底部：深入研究并健全参数化模型的知识存储、表达、更新机理体系。](slide:CCL:107)

```mermaid
flowchart LR
    A["语言模型<br/>预测下一个词"] --> B["智能体模型<br/>规划与使用工具"]
    B --> C["世界模型<br/>理解世界如何运转"]
    C --> D["知识模型<br/>可存储、可表达、可更新"]
    D --> E["自我编辑飞轮"]
    E --> F["发现错误或过时知识"]
    F --> G["生成编辑请求"]
    G --> H["执行编辑并验证"]
    H --> E
    H -. "安全约束" .-> S["可控、可解释、安全"]
```

!!! note "一句话总结"
    知识编辑的远景是让模型成为"知识存储、表达、更新机理清楚"的知识模型，并在安全可控的前提下转动"自我编辑的进化飞轮"。

## 8.4 全书总复习

### 8.4.1 全书知识地图

下面的思维导图覆盖了全书的主要知识点。建议你对照它，尝试不看书把每个分支讲给别人听——讲不出来的地方，就是需要回头复习的地方。

```mermaid
mindmap
  root(("大模型知识编辑"))
    A["问题定义"]
      A1["三种模式：插入 修改 擦除"]
      A2["评测：可靠 泛化 局部 可迁移 流畅"]
    B["知识机理"]
      B1["FFN 键值记忆与知识神经元"]
      B2["因果追踪与知识回路"]
      B3["线性表示与表示工程"]
    C["保留参数的方法"]
      C1["记忆型：SERAC IKE MeLLo GRACE"]
      C2["附加参数：T-Patcher MELO WISE"]
    D["修改参数的方法"]
      D1["元学习：KE MEND MALMEN"]
      D2["定位编辑：KN ROME MEMIT PMET"]
      D3["微调与 LoRA 基线"]
    E["难点与分析"]
      E1["多跳与涟漪效应"]
      E2["终身编辑与遗忘崩溃"]
      E3["定位与编辑的脱节"]
    F["应用与安全"]
      F1["祛毒 去偏 隐私遗忘"]
      F2["多模态 多语言 智能体"]
      F3["编辑注入有害知识"]
    G["融合与工具"]
      G1["模型汤 TIES DARE 亲缘性"]
      G2["EasyEdit KnowEdit"]
```

### 8.4.2 方法家族时间线

下面按论文正式发表（或首次公开）的年份，把全书讲过的代表性方法排成一条时间线。读的时候注意观察三条主线的交替：**元学习（ENN、KE、MEND、MALMEN）**、**定位编辑（ROME、MEMIT、PMET）**、**记忆与附加参数（SERAC、IKE、T-Patcher、GRACE、MELO、WISE）**，以及 2024 年以后"终身编辑""任意知识编辑"成为新焦点。

```mermaid
timeline
    title 知识编辑方法家族时间线
    2020 : ENN 可编辑神经网络
    2021 : KE 超网络预测更新
    2022 : MEND 梯度秩一分解 : SERAC 外置记忆与范围分类器 : ROME 因果追踪加秩一编辑
    2023 : MEMIT 多层批量编辑 : T-Patcher 一个错误一个神经元 : IKE 上下文编辑 : MeLLo 多跳记忆编辑 : GRACE 离散键值码本
    2024 : MELO 动态 LoRA : PMET 精确定位注意力与FFN : MALMEN 大规模元学习 : DINM 祛毒编辑 : WISE 侧记忆与分片合并
    2025 : AnyEdit 长文本任意知识编辑 : UltraEdit 免训练终身编辑
```

| 年份 | 方法 | 家族 | 一句话核心思想 |
|---|---|---|---|
| 2020 | ENN | 元学习 | 训练时就让网络"易于编辑"，编辑时少量梯度步即可 |
| 2021 | KE | 元学习 | 训练超网络，把编辑请求映射为参数更新 |
| 2022 | MEND | 元学习 | 利用梯度的秩一结构，让超网络可扩展到大模型 |
| 2022 | SERAC | 记忆型 | 外置编辑记忆 + 范围分类器 + 反事实小模型 |
| 2022 | ROME | 定位编辑 | 因果追踪定位中层 MLP，对其做秩一闭式更新 |
| 2023 | MEMIT | 定位编辑 | 把更新分摊到多层，一次写入成千上万条事实 |
| 2023 | T-Patcher | 附加参数 | 为每个错误在最后一层 FFN 加一个"补丁神经元" |
| 2023 | IKE | 记忆型 | 用复制/更新/保持三类示例做上下文编辑 |
| 2023 | GRACE | 附加参数 | 在某层插入离散键值码本，命中则替换隐藏状态 |
| 2024 | MELO | 附加参数 | 按向量数据库索引动态激活 LoRA 块 |
| 2024 | PMET | 定位编辑 | 同时优化注意力与 FFN 的隐状态，只用 FFN 部分更新权重 |
| 2024 | MALMEN | 元学习 | 把超网络的参数更新聚合写成最小二乘问题，支持大规模编辑 |
| 2024 | WISE | 附加参数 | 侧记忆 + 路由 + 随机子空间分片 + TIES 合并 |
| 2025 | AnyEdit | 定位编辑扩展 | 自回归地分块编辑，处理长文本、任意格式的知识 |

### 8.4.3 30 道自测题

**一、概念题（第 1–10 题）**

1. 知识编辑的三种模式是什么？各举一个例子。
2. 可靠性、泛化性、局部性、可迁移性分别衡量什么？为什么"可靠性高"不足以说明编辑成功？
3. "FFN 是键值记忆"这一观点的含义是什么？它为 ROME 提供了怎样的理论依据？
4. 因果追踪（causal tracing）的三次运行分别是什么？它在 GPT 上得出了什么结论？
5. 保留参数的方法和修改参数的方法各有哪些子类？各举两个代表方法。
6. 什么是涟漪效应（ripple effect）？为什么它对现有编辑方法是一个挑战？
7. 什么是线性模式连通性？为什么同一基座微调出的模型通常可以直接平均？
8. 任务向量是什么？对它"取反""相加""类比"分别意味着什么？
9. TIES-Merging 要解决哪两类干扰？三个步骤分别是什么？
10. 模型亲缘性如何定义？论文对"亲缘性与合并收益"的最终结论是什么？为什么初步结论被修正了？

**二、推导题（第 11–20 题）**

11. 写出 ROME 的约束最小二乘问题，并推导其闭式解 $\hat W=W+\Lambda(C^{-1}k_*)^{\top}$ 中 $\Lambda$ 的表达式。
12. 从 $\min_W\|WK_0-V_0\|^2+\|WK_1-V_1\|^2$ 出发，推导 MEMIT 的批量更新公式。
13. 推导 RegMean 的闭式解，并说明它与第 12 题结果的对应关系。
14. 用拉普拉斯近似推导 Fisher 加权平均公式；说明在什么条件下它退化为简单平均。
15. 证明 DARE 的重缩放保证了 delta 参数的期望不变；并说明若不重缩放，某层输出的期望会如何变化。
16. 对于全连接层 $h=Wx$，证明单个样本的损失梯度 $\nabla_W\mathcal{L}$ 是秩一矩阵，并说明 MEND 如何利用这一点降低超网络的参数量。
17. 证明置换对称性：对两层网络 $y=W_2\sigma(W_1x)$，用置换矩阵 $P$ 变换后函数不变。
18. 设三个模型在某参数上修剪后的更新为 $+0.4,\ -0.1,\ -0.2$，分别计算简单平均、任务算术（$\lambda=1$，求和）与 TIES 不相交合并的结果。
19. 写出 $n$ 个模型的平均亲缘性公式；若 4 个模型两两之间的 PCC 分别为 0.9、0.8、0.7、0.6、0.5、0.4，求亲缘性。
20. WISE 用比例为 $\rho$ 的随机掩码生成 $k$ 个子空间。解释为什么任意两个子空间的重叠比例约为 $\rho^2$，并说明重叠在合并中的作用。

**三、设计题（第 21–30 题）**

21. 你需要每天为一个线上客服模型更新上百条产品知识，并要求可随时撤销。你会选择哪类方法？说明理由与风险。
22. 设计一个评测方案，检验"把美国总统改为拜登"的编辑是否具备可迁移性（至少包含三种不同类型的测试问题）。
23. 用 EasyEdit 对比 ROME、MEMIT、FT-L 在 100 次连续编辑下的表现，写出实验步骤、需要设置的关键参数和要报告的指标。
24. 你有一个数学模型和一个代码模型（同一基座 SFT 而来），希望得到一个两者兼顾的模型，但没有任何训练数据。请设计合并流程，并说明 DARE 与 TIES 各自起什么作用。
25. 你有三个结构不同的开源模型，希望把它们的知识融合到一个可部署的模型中。比较 FuseLLM、FuseChat、PackLLM 三种方案的优劣，并给出你的选择。
26. 如何用任务算术的思路设计一个"遗忘某位公众人物隐私信息"的方案？可能产生哪些副作用？如何评测？
27. 设计一个利用模型亲缘性的"迭代合并"策略，使其在有限的计算预算内尽量提升最终模型性能。
28. 有人声称"因果追踪显示知识存在第 18 层，所以只要编辑第 18 层就最好"。结合本书内容，你会如何反驳或验证这一说法？
29. 设计一个防御方案，检测某个开源模型是否被恶意编辑植入了虚假知识。
30. 结合 Takeaway 2 与 Takeaway 5，设想一个"可自我编辑"的大模型系统架构：它由哪些模块组成？如何保证自我编辑安全可控？

### 8.4.4 推荐阅读顺序

以下论文全部选自本书所依据的论文仓库（KnowledgeEditingPapers）。建议先读"入门 10 篇"建立整体框架，再按兴趣读"进阶 20 篇"。

**入门 10 篇**（按建议阅读顺序）：

| 序号 | 论文 | 为什么读 |
|---|---|---|
| 1 | Editing Large Language Models: Problems, Methods, and Opportunities（EMNLP 2023） | 问题定义、方法分类与评测的总览 |
| 2 | A Comprehensive Study of Knowledge Editing for Large Language Models（2024） | KnowEdit 基准与三阶段认知分类，配合 EasyEdit |
| 3 | Transformer Feed-Forward Layers Are Key-Value Memories（EMNLP 2021） | 理解"知识存在 FFN"的起点 |
| 4 | Knowledge Neurons in Pretrained Transformers（ACL 2022） | 知识神经元与积分梯度归因 |
| 5 | Locating and Editing Factual Associations in GPT（ROME, NeurIPS 2022） | 因果追踪 + 秩一编辑，全领域最核心的论文 |
| 6 | Mass-Editing Memory in a Transformer（MEMIT, ICLR 2023） | 从单条编辑到批量编辑 |
| 7 | Fast Model Editing at Scale（MEND, ICLR 2022） | 元学习编辑的代表 |
| 8 | Memory-Based Model Editing at Scale（SERAC, ICML 2022） | 记忆型编辑的代表 |
| 9 | Can We Edit Factual Knowledge by In-Context Learning?（IKE, EMNLP 2023） | 不改参数的编辑 |
| 10 | Evaluating the Ripple Effects of Knowledge Editing in Language Models（TACL 2024） | 认识编辑的真正难点 |

**进阶 20 篇**（按主题分组）：

| 主题 | 论文 |
|---|---|
| 早期与元学习 | Editable Neural Networks（ICLR 2020）；Editing Factual Knowledge in Language Models（KE, EMNLP 2021）；Massive Editing for Large Language Model via Meta Learning（MALMEN, ICLR 2024） |
| 附加参数与终身编辑 | Transformer-Patcher: One Mistake worth One Neuron（ICLR 2023）；Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors（NeurIPS 2023）；MELO: Enhancing Model Editing with Neuron-Indexed Dynamic LoRA（AAAI 2024）；WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models（NeurIPS 2024） |
| 定位编辑进阶 | PMET: Precise Model Editing in a Transformer（AAAI 2024）；AnyEdit: Edit Any Knowledge Encoded in Language Models（2025） |
| 多跳与记忆 | MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions（EMNLP 2023）；MEMORYLLM: Towards Self-Updatable Large Language Models（2024） |
| 机制与分析 | Dissecting Recall of Factual Associations in Auto-Regressive Language Models（EMNLP 2023）；Does Localization Inform Editing?（NeurIPS 2023）；Knowledge Circuits in Pretrained Transformers（NeurIPS 2024）；Knowledge Mechanisms in Large Language Models: A Survey and Perspective（EMNLP 2024 Findings） |
| 副作用与风险 | Unveiling the Pitfalls of Knowledge Editing for Large Language Models（ICLR 2024）；Model Editing at Scale leads to Gradual and Catastrophic Forgetting（2024）；Can Editing LLMs Inject Harm?（2024） |
| 应用与融合 | Detoxifying Large Language Models via Knowledge Editing（ACL 2024）；Editing Models with Task Arithmetic（ICLR 2023） |

### 8.4.5 自测题参考答案要点

**一、概念题**

1. 插入（新增模型从未见过的知识，如训练截止后发生的事件）、修改（把错误/过时知识改正，如"美国总统 → 拜登"或反事实"埃菲尔铁塔 → 罗马"）、擦除（删除有害或隐私知识，如让模型拒答某人的住址）。
2. 可靠性：编辑那句话本身是否改对；泛化性：编辑范围内的改写问法是否也对；局部性：范围外的无关输入是否保持不变；可迁移性：依赖新知识的推理问题是否答对。可靠性只覆盖一个点，模型可能只是"背住了这句话"，既不泛化、也可能伤及无关知识，更不能推理。
3. FFN 第一层的每一行像一个"键"，匹配输入中的模式；第二层对应列像"值"，被激活后把某种输出分布写入残差流。于是"主体 → 属性"的事实可看作 FFN 中的键值对，ROME 据此把 FFN 输出矩阵当作线性联想记忆，用最小二乘插入新的 $(k_*,v_*)$。
4. 干净运行（正常输入，记录各层隐藏状态）、破坏运行（给主体嵌入加噪声，正确答案概率下降）、破坏后恢复运行（在破坏运行中把某层某位置恢复为干净值，看概率恢复多少）。结论：中层 MLP 在主体最后一个 token 处对事实回忆起决定性作用，注意力则在末 token 处起作用。
5. 保留参数：记忆型（SERAC、IKE、MeLLo、GRACE 的码本也可归此）与附加参数型（T-Patcher、CaliNET、MELO、WISE）；修改参数：元学习（KE、MEND、MALMEN）与定位编辑（KN、ROME、MEMIT、PMET）。
6. 编辑一个事实后，与之逻辑相关的其他事实也应随之改变（如铁塔改到伦敦，则其所在国家、时区也变）。现有方法多只改了"那一条键值"，没有更新相关的推理链，所以涟漪类测试表现很差。
7. 两个解之间线段上的损失没有明显的"山脊"。同一基座微调出的模型处在预训练形成的同一个宽阔盆地中，微调只移动了一小步，所以连线仍在低损失区域。
8. $\tau=\theta_{\text{ft}}-\theta_{\text{pre}}$。取反：减去该能力（如去毒、遗忘）；相加：获得多任务能力；类比：用 $\tau_C+(\tau_B-\tau_A)$ 构造没有数据的任务 D 的向量。
9. 冗余小更新的稀释干扰、符号冲突干扰。修剪（保留前 k% 大的更新）、选举符号（按更新量求和取符号）、不相交合并（只平均与选举符号一致的非零更新）。
10. 亲缘性 = 两模型相对共同基座的 delta 参数的相似度（PCC、余弦）或距离（欧氏）。最终结论：亲缘性越低，合并收益的**波动**越大（可能大好也可能大坏）。初步结论"越不亲收益越高"受用户只上传好模型的幸存者偏差影响，改用收益绝对值后相关性更强、更显著。

**二、推导题**

11. 问题：$\min_{\hat W}\|\hat WK-V\|^2$ s.t. $\hat Wk_*=v_*$。拉格朗日法得 $\hat W=W+\Lambda(C^{-1}k_*)^{\top}$，其中 $C=KK^{\top}$；代入约束 $\hat Wk_*=v_*$，得 $\Lambda=\dfrac{v_*-Wk_*}{(C^{-1}k_*)^{\top}k_*}$，分子是"新值与旧输出之差"，分母是标量。
12. 求导置零：$(WK_0-V_0)K_0^{\top}+(WK_1-V_1)K_1^{\top}=0$，得 $W^{*}=(V_0K_0^{\top}+V_1K_1^{\top})(K_0K_0^{\top}+K_1K_1^{\top})^{-1}$；令 $V_0=W_0K_0$、$C_0=K_0K_0^{\top}$、残差 $R=V_1-W_0K_1$，整理得 $\Delta=RK_1^{\top}(C_0+K_1K_1^{\top})^{-1}$。
13. $W^{*}=(\sum_iW_iG_i)(\sum_iG_i)^{-1}$，$G_i=X_iX_i^{\top}$。取 $W_1=W_0,X_1=K_0$，以及满足 $W_2K_1=V_1$ 的假想模型、$X_2=K_1$，即得第 12 题结果——MEMIT 是"原模型"与"新事实模型"的 RegMean 合并。
14. 每个模型的对数后验近似为 $-\tfrac12(\theta-\theta_i)^{\top}F_i(\theta-\theta_i)$，加权求和后对 $\theta$ 求导置零得 $\theta^{*}=(\sum\lambda_iF_i)^{-1}\sum\lambda_iF_i\theta_i$，对角近似下为逐元素加权平均。当所有 $F_i$ 相同（或都为单位阵）时退化为简单平均。
15. 每个分量以概率 $1-p$ 保留：$\mathbb{E}[\tilde\delta]=\tfrac{(1-p)\delta}{1-p}=\delta$。不重缩放时 $\mathbb{E}[(1-m)\odot\delta]=(1-p)\delta$，该层输出的期望变化缩小为原来的 $1-p$ 倍，例如 $p=0.9$ 时只剩 10%，能力会明显丢失。
16. $\nabla_W\mathcal{L}=\dfrac{\partial\mathcal{L}}{\partial h}x^{\top}=\delta\,x^{\top}$，是两个向量的外积，秩为 1。MEND 的超网络不直接输出 $d_{out}\times d_{in}$ 的矩阵，而是分别变换 $\delta$ 与 $x$ 两个向量（参数量随 $d_{out}+d_{in}$ 而非其乘积增长），再取外积得到更新。
17. $W_2P^{\top}\sigma(PW_1x)=W_2P^{\top}P\sigma(W_1x)=W_2\sigma(W_1x)$，用到"逐元素激活与置换可交换"和 $P^{\top}P=I$。
18. 简单平均 $=(0.4-0.1-0.2)/3\approx 0.033$；任务算术求和 $=0.1$；TIES：总和 $+0.1>0$，选举符号为正，同号只有 $+0.4$，不相交合并结果 $=0.4$。（注意这个例子也说明 TIES 会让"少数派中力气最大者"胜出的情形：负方向的两个模型合起来只有 $-0.3$，敌不过 $+0.4$。）
19. $\text{kinship}=\dfrac{2}{n(n-1)}\sum_{i<j}\text{sim}(\delta_i,\delta_j)$。$n=4$ 时共 6 对，平均 $=(0.9+0.8+0.7+0.6+0.5+0.4)/6=0.65$。
20. 每个位置以概率 $\rho$ 被一个掩码选中，两掩码独立，同时被选中的概率为 $\rho^2$，所以期望重叠比例为 $\rho^2$；$k$ 个同时选中为 $\rho^k$。重叠参数在多个分片中都被训练，合并时充当对齐不同分片的"锚点"；但重叠处也可能出现冲突，需要用 TIES 的符号选举化解。

**三、设计题**（给出要点，答案不唯一）

21. 优先考虑记忆型或附加参数型（SERAC/IKE/GRACE/WISE 一类）：原参数不动、编辑可撤销、适合高频更新。风险：检索/路由出错导致泛化不足或误触发；记忆增长带来推理开销；需要定期评测局部性。
22. 改写问法（"Who holds the office of US president?"）；单跳推理（"美国第一夫人是谁？" → 吉尔·拜登）；反向关系（"拜登担任什么职务？"）；与时间相关的一致性（"2021 年以前的美国总统是谁？"应不受影响，用于检测过度泛化）；以及局部性对照（"美国国务卿是谁？"）。
23. 准备 ZsRE 的 100 条请求；三种方法各用对应 hparams，统一模型与层设置；开启连续编辑（`keep_original_weight=False`，或新版 `sequential_edit=True`）；在编辑 1、10、50、100 条时分别评测；报告可靠性、泛化性、局部性、可迁移性，以及通用能力（如在少量下游任务上的准确率）与编辑耗时、显存。
24. 计算两个 delta；对每个 delta 做 DARE（如 $p=0.9$）降低冗余与重叠；再用 TIES 合并（修剪、选举符号、不相交合并），最后选择缩放系数 $\lambda$（可用少量公开验证题手动调）。DARE 负责"稀疏化以减少碰撞"，TIES 负责"化解剩余的符号冲突"。
25. FuseLLM：效果好、得到单一模型，但需要语料与训练、词表对齐复杂；FuseChat：成对融合更灵活可扩展，最终通过 VARM 合并成一个模型，但训练成本仍在；PackLLM：免训练、可随时增删模型，但推理需同时运行所有模型。若部署成本敏感选 FuseChat/FuseLLM，若追求灵活与零训练选 PackLLM。
26. 收集包含该隐私信息的问答数据，在其上微调得到"隐私向量" $\tau_{\text{priv}}$，部署 $\theta-\lambda\tau_{\text{priv}}$（或用 F-Learning 先减后学"拒答"）。副作用：可能连带遗忘同名实体、相关领域知识或损伤通用能力。评测：隐私问题的泄露率、改写与多跳提问的泄露率（防止"换个问法就泄露"）、无关人物知识的局部性、通用基准。
27. 每轮用性能优先选择候选；计算候选对的亲缘性，保留一定比例的"低亲缘探索合并"以跳出局部最优；当候选集合两两亲缘性超过阈值（如 0.9）且连续若干轮提升小于阈值时早停；用亲缘性预筛代替昂贵的全面评测，节省预算。
28. 引用 Does Localization Inform Editing?：编辑成功与因果追踪的定位结果基本无关；同一关系不同事实的关键位置也不一致（A Comprehensive Study 的热图）。验证方法：在多个层分别编辑，比较可靠性、泛化性和局部性；同时考察不同句式、不同关系下的结果。
29. 思路包括：与官方权重做差，检查是否存在集中在少数层的低秩更新（ROME/MEMIT 的典型"指纹"）；用探测问题集对高风险事实做一致性测试（改写、多跳、反向问法）；参考 Has this Fact been Edited? Detecting Knowledge Edits in Language Models 等工作，利用隐藏状态或输出概率特征训练"编辑检测器"。
30. 可能的模块：错误发现（与可信来源对比、置信度监测）→ 编辑请求生成 → 编辑执行（优先写入显式/侧记忆，而不是直接改主参数）→ 自动验证（可靠性、局部性、安全测试）→ 人工或规则审核 → 回滚机制与审计日志。安全保证：编辑权限分级、高风险领域禁止自动编辑、所有编辑可追溯可撤销、定期做红队测试。

!!! note "一句话总结"
    本章把视野从"改一个模型"扩展到"合多个模型"，把理论落到 EasyEdit 的每一行代码，再把目光投向知识表示的基础问题与安全可控的自我进化；希望读者带着这张知识地图和 30 个问题，继续走进这个"道路曲折、前途光明"的领域。
