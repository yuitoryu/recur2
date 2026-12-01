# 循环 Transformer 层输出对比研究 · 文献核查

2026-11-28。按原 BibTeX 的 67 个引用键逐条核查。62 条定位到题名或可辨认版本相符的原文，另有 2 条编号对应其他论文，3 条匿名记录未能确认身份。核查针对研究对象、指标和结论的适用范围；优先级表示与本项目的匹配程度。下表保留原引用键，链接指向论文或原投稿入口。

## 当前实验究竟在比较什么

- 评估代码 `recur_model/evaluate_outputs.py` 的 `output_metrics` 对较早向量 x 和较晚向量 y 同时计算 cos(x,y) 与 ‖y−x‖₂/(‖x‖₂+10⁻⁸)。tokenwise 保留有效 token 的位置；whole 将同一样本的所有有效位置展平计算，所以高范数位置可能更有影响。较早向量的范数也会改变相对距离。
- `collect_batch` 对普通与 scaled plain 模型捕获完整层输出；对 Block AttnRes 的相邻层比较捕获缩放后的 dropout2 输出，即 FFN 分支写入。偶数 FFN 比较取同一轮的第 2→4、4→6 等层。Block 的循环边界另取下一轮首层或最终归一化之前的输入。跨轮图比较相邻轮或各轮与首轮；第二轮的两个比较按定义重合。
- 本地训练配置的 `use_model` 将 r2、r4 映射为 scaled plain，r6 映射为 plain，neo_fsr2/4/6 映射为 scaled Block AttnRes。六个配置均指定 ReLU。评估从 checkpoint 读取实际变体；归因到轮数或门控机制前应核对对应 checkpoint。目录名和模型展示名不足以确定变体。

## 优先阅读的图与问题

| 项目问题 | 首选文献 | 可对读的证据 |
|---|---|---|
| 同一个块多走一轮，表示还在移动吗？ | Blayney 等、Geiping 等 | 前者图3按块内物理层对齐并以远端轮次作参照，后者图11保留 token 位置。项目的前一轮与首轮分别量单步变化与累计偏离。 |
| 循环间相似来自哪里？ | Yao 等、Wang 等 | ARLoop 图3测可被深度注意力读取的残差块；Loop-μP 图3、5测连续两次整轮增量之间的方向。两者都需要先对齐张量定义。 |
| FFN 写了什么？写入对下一步有多大影响？ | Csordás 等、Geva 等（2022） | 前者比较子层写入和主流，并跳层验证；后者检查写入在词表上推动哪些概念。两篇可分别支撑幅度与功能分析。 |
| 相似意味着可跳层吗？ | Hinostroza 等、Gromov 等 | 前者直接检验余弦与删层损失之间的关系；后者结合角距离选块与实际剪除。只有干预能回答省略计算的代价。 |

## 逐条核查

| 序号 | 原引用键 / 来源 | 建议 | 原文证据及适用范围 |
|---:|---|---|---|
| 1 | [yao2026arloop](https://arxiv.org/abs/2611.05234) | 优先 | 图3右在 R=4 上比较不同循环残差块的逐 token 余弦，附录给出 512 条长度 2048 的验证序列。最接近本项目 Block 设计；核对每个残差块由哪些分支组成后再对读。 |
| 2 | [chen2026attnres](https://arxiv.org/abs/2603.15031) | 背景 | 提出跨深度注意力与分块近似，适合定义残差来源和聚合边界。技术报告首页署 Kimi Team。 |
| 3 | [wang2026depthbench](https://arxiv.org/abs/2609.32534) | 按问题选用 | 固定模型规模和训练配方，改变宽深比并比较残差设计。适合论证架构影响深度利用，实验也改变宽度。 |
| 4 | [pagliardini2024denseformer](https://arxiv.org/pdf/2402.02622) | 背景 | 学习当前及历史块输出的加权平均。适合交代跨层连接的先例，学习权重与输出余弦是两种量。 |
| 5 | [xiao2025muddformer](https://arxiv.org/abs/2502.12170) | 背景 | 动态多路稠密连接为不同子模块混合历史表示，适合架构相关工作。 |
| 6 | [hu2026mhc](https://arxiv.org/pdf/2512.24880) | 背景 | 用约束混合矩阵稳定多条残差流。PDF 首页首位是 Zhenda Xie，原条目的首作者有误。 |
| 7 | [wang2026loopmup](https://arxiv.org/abs/2606.18524) | 优先 | 图3和图5测整轮残差增量之间的方向对齐，分别覆盖初始化和训练后。适合 1/N 缩放动机；现有循环边界状态余弦需另算差分才可复现。 |
| 8 | [li2026deeploop](https://arxiv.org/abs/2607.13491) | 背景 | 在 Post-LN DeepNorm 框架中研究共享参数的重复访问和缩放。适合讨论缩放规则为何依赖架构。 |
| 9 | [he2026loom](https://arxiv.org/pdf/2610.01153) | 背景 | 在循环 MoE 中区分隐状态方差增长与专家选择退化；仅前者可直接启发稠密模型诊断。 |
| 10 | [balef2026loopicl](https://arxiv.org/abs/2609.36108) | 背景 | 单块反复用于表格上下文学习，任务和读出均有差异。 |
| 11 | [chen2026trainingfree](https://arxiv.org/abs/2605.23872) | 背景 | 在冻结模型推理时重复中间层组；适合比较训练时共享与事后重复的区别。 |
| 12 | [sander2022neuralode](https://arxiv.org/abs/2205.14612) | 背景 | 给出残差网络可视为 ODE 离散化的条件。仅在讨论步长和连续极限时使用。 |
| 13 | [kim2025imbert](https://arxiv.org/pdf/2505.06889) | 背景 | 用隐式 Euler 方法改造 BERT 并评估鲁棒性。与当前语言模型层输出图距离较远。 |
| 14 | [blayney2026mechanistic](https://arxiv.org/abs/2604.11791) | 优先 | 图3在相同物理层位置对齐各轮，以第128轮为参考测 L2 距离；图4测注意力模式，图5展示轨迹。Ouro 是持续漂移的对照。 |
| 15 | [labovich2026stability](https://arxiv.org/abs/2604.15259) | 按问题选用 | 在棋类、数独和前缀和上比较输入重注入、归一化与局部稳定性。理论结论依赖架构假设。 |
| 16 | [movahedi2026fprm](https://arxiv.org/pdf/2606.18206) | 按问题选用 | 为深循环推理设计残差与终止机制；适合说明显式追求稳定性的模型可作为对照。 |
| 17 | [yang2026stars](https://proceedings.mlr.press/v306/yang26t.html) | 按问题选用 | STARS 将循环轨迹、稳定性训练与超出训练深度的性能放在一起评估；适合讨论状态趋稳是否保留任务效果。 |
| 18 | [bai2019deq](https://arxiv.org/abs/1909.01377) | 背景 | 通过求根求解权重共享网络的平衡状态，可用来定义固定点。 |
| 19 | [bai2021stabilizing](https://arxiv.org/abs/2106.14342) | 背景 | 对平衡模型的 Jacobian 做正则化，检验稳定性与求解效率；适合解释局部扰动实验。 |
| 20 | [winston2020monotone](https://arxiv.org/abs/2006.08591) | 背景 | 用单调算子结构保证平衡解性质。保证依赖该参数化。 |
| 21 | [anil2022pathindependent](https://arxiv.org/pdf/2211.09961) | 背景 | 在不同初始路径上检查平衡解与额外推理计算的收益；适合提出初始化对照。 |
| 22 | [bansal2022overthinking](https://arxiv.org/abs/2202.05826) | 背景 | 在算法任务上研究增加递归步数后的过度计算和外推；任务与自然文本不同。 |
| 23 | [anonymous2026rethinking](https://openreview.net/pdf?id=kN54kfhdDB) | 身份待核 | 匿名原链接遇验证页。Huang 等有具名近题论文（见下方），无法据此认定为同一投稿。 |
| 24 | [preprint2026periodic1](https://arxiv.org/html/2610.31692v1) | 编号错配 | 编号实际为 Chaos and bifurcations in continuous language-model feedback；研究软 token 回馈，迭代轴不同。排除原引文。 |
| 25 | [preprint2026periodic2](https://arxiv.org/html/2611.21983v1) | 编号错配 | 编号实际为 Maor Farid 的 Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation。排除原题名和匿名署名。 |
| 26 | [viakhirev2026thinkshallow](https://arxiv.org/abs/2608.18222) | 按问题选用 | 用单步位移相对解码 margin 的关系刻画深度外推，在算法任务上验证；可说明位移与预测稳定需要分别测量。 |
| 27 | [krishna2026finishcomputing](https://arxiv.org/abs/2609.26487) | 按问题选用 | 在 1000 个困难数独上追踪首次解答前后位移，再用扰动区分沿轨迹收缩与其他方向扩张。 |
| 28 | [park2026finishesearlier](https://arxiv.org/abs/2610.18174) | 按问题选用 | 通过带旋转对称性的 QRR 区分商空间的解与持续振荡的原状态；结论受模型结构限制。 |
| 29 | [zhang2026convergenceselection](https://recurrent-circuits.stonezhang.com/paper.pdf) | 背景 | 用群字问题比较多组权重共享模型学到的算法；适合作为训练预算和收敛选择的任务限定案例。 |
| 30 | [fu2026thinkathard](https://arxiv.org/html/2511.08577v4) | 背景 | 按难度增加潜在迭代。当前 arXiv 正文题名为 Think-at-Hard: Dynamic Looped Transformers for Improved Reasoning；引用时匹配版本。 |
| 31 | [geiping2025huginn](https://arxiv.org/html/2502.05171v1) | 优先 | Huginn 图11逐 token 量到第128轮终态的距离并观察振荡。适合解读位置差异；正式会议为 NeurIPS 2025。 |
| 32 | [zhu2025ouro](https://arxiv.org/abs/2510.25741) | 背景 | Ouro 用熵正则目标学习深度分配，可作为具有不同训练目标的循环语言模型对照。 |
| 33 | [saunshi2025latentthoughts](https://arxiv.org/abs/2502.17416) | 背景 | 从表达能力研究潜在迭代，说明共享权重可承载多步计算。正文标注 ICLR 2025。 |
| 34 | [bae2025mor](https://arxiv.org/abs/2507.10524) | 背景 | 按 token 路由递归深度。适合讨论自适应计算，与观察所有 token 的固定轮数设计不同。 |
| 35 | [prairie2026parcae](https://arxiv.org/abs/2604.12946) | 背景 | 将注入参数的谱范数与残差爆炸联系起来，并训练受约束的循环模型。适合解释范数失稳的候选机制。 |
| 36 | [anonymous2026weighttying](https://openreview.net/pdf?id=vJgG20sjea) | 身份待核 | OpenReview 原链接和官方 API 均要求验证，精确题名检索未确认同一稿件。暂缓引用。 |
| 37 | [zhuang2026recurrenceeffective](https://arxiv.org/pdf/2609.36636) | 按问题选用 | 控制循环位置、训练和测试轮数以及条件注入，在知识与推理任务上观察到不同结果。适合控制实验设计。 |
| 38 | [wu2026haltingheads](https://arxiv.org/pdf/2610.32246) | 背景 | 对比停止头预测的迭代数与执行时实际迭代数。适合计算成本讨论。 |
| 39 | [li2026flyingstart](https://arxiv.org/html/2611.34492v1) | 背景 | 用前一个 token 的状态预测下一个 token 的循环初态。适合跨 token 热启动讨论。 |
| 40 | [anonymous2026loopedsurvey](https://openreview.net/pdf/a8fbc019e643def33acb6efef3c779c50077e882.pdf) | 身份待核 | 匿名综述的 PDF 只返回验证页，未找到可确认的同题公开稿。暂缓引用。 |
| 41 | [sun2025cursedepth](https://openreview.net/pdf?id=V1R21Ai2Lh) | 按问题选用 | 分析 Pre-LN 残差流随深度的方差增长及其对深层贡献的影响，可用来解释相对距离分母增长。 |
| 42 | [kapl2025depthgrown](https://arxiv.org/pdf/2512.08819) | 背景 | 比较逐渐加深与常规训练的模型，展示深度增长策略会改变残差结构；适合训练配方对照。 |
| 43 | [csordas2025depthefficiently](https://arxiv.org/abs/2505.13898) | 优先 | 并列测量 attention/MLP 写入相对主流的范数及其与主流的余弦，再做跳层干预。与偶数 FFN 两次写入间的余弦有明确区别。 |
| 44 | [gromov2025ineffectiveness](https://arxiv.org/abs/2403.17887) | 按问题选用 | 用层间角距离挑选连续层块，再检验剪层后的表现。适合普通残差主流和功能验证。 |
| 45 | [sun2025painters](https://arxiv.org/html/2407.09298v4) | 背景 | 通过跳层、重排、并行等干预比较冻结模型的不同层段；适合检验层间可替换性。 |
| 46 | [lad2024stages](https://arxiv.org/abs/2406.19384) | 背景 | 用删除及重排等实验研究推理阶段。新版首页包含 Jin Hwa Lee，原条目漏列。 |
| 47 | [figliolia2026nag](https://arxiv.org/pdf/2606.16112) | 按问题选用 | NAG 分开处理残差幅度与方向，适合讨论深层相对写入变小的架构原因。 |
| 48 | [zhang2026simulatedadoption](https://arxiv.org/pdf/2602.04918) | 背景 | 将反事实上下文造成的更新分为径向和角向，在特定冲突任务下测量。适合方法旁证。 |
| 49 | [gahtan2026effectivedepth](https://arxiv.org/pdf/2609.31098) | 按问题选用 | 式(4)用不同间隔的层间 CKA 汇总有效深度；正文和附录 S16 分析累计状态与单次写入。适合解释累积本身造成的相似度。 |
| 50 | [bercovich2025ffnfusion](https://arxiv.org/pdf/2503.18908) | 按问题选用 | 剪除部分注意力后，将成组 FFN 改为并行并实测准确率和延迟。适合从几何相似走向功能干预。 |
| 51 | [geva2021kvmemories](https://aclanthology.org/2021.emnlp-main.446/) | 背景 | 从键值记忆视角分析 FFN 激活和输出；适合给 FFN 写入赋予功能背景。 |
| 52 | [geva2022promotingconcepts](https://aclanthology.org/2022.emnlp-main.3/) | 按问题选用 | 将 FFN 写入投影到词表，分析它推动的概念。适合检验方向差异是否对应预测差异。 |
| 53 | [anonymous2026jacobianlens](https://arxiv.org/pdf/2609.01924) | 按问题选用 | 同题具名稿为 Wenlong Wang 和 Fergal Reid。通过虚拟展开、探针和因果实验研究 Ouro 与 Huginn，适合跨轮读出验证。 |
| 54 | [belrose2023tunedlens](https://openreview.net/attachment?id=5FS3yUsoWJ&name=pdf) | 按问题选用 | 为各层训练仿射变换以解码中间预测，适合比较几何变化与词表分布变化。新版正文作者顺序与书目有别。 |
| 55 | [lu2025latentcot](https://arxiv.org/html/2507.02199v2) | 按问题选用 | 在 Huginn 算术任务上比较 Logit Lens 与 Coda Lens，读出依赖块内位置和解码方式。正文注明 COLM 2025 workshop。 |
| 56 | [ethayarajh2019contextual](https://aclanthology.org/D19-1006/) | 按问题选用 | 分析上下文化表示的各向异性，为余弦引入随机配对基线提供动机。 |
| 57 | [timkey2021roguedims](https://arxiv.org/abs/2109.04404) | 按问题选用 | 少数异常维度可主导余弦等相似度；适合设计按维度标准化和移除异常维度的敏感性检查。 |
| 58 | [sun2024accs](https://arxiv.org/pdf/2410.12292) | 按问题选用 | 用上下文扰动与各向异性校正余弦分析长程信息。可借用基线设计，项目未施加同样扰动。 |
| 59 | [hinostroza2026beyondcosine](https://arxiv.org/abs/2605.14075) | 优先 | 直接比较余弦指标与删层后的性能损失，实测相关性常为弱至中等。适合限定“冗余”的含义；作者字段建议从会议页导出。 |
| 60 | [dam2026closedgates](https://arxiv.org/pdf/2610.39068) | 背景 | 分解相邻层写入的抵消并干预门控负区间。适合讨论门控 MLP 负向更新；项目隔一层的偶数 FFN 对不等价于相邻写入。 |
| 61 | [xiao2024attentionsinks](https://arxiv.org/html/2309.17453) | 背景 | 移除起始 token 的 KV 会影响流式建模；适合解释为何单列起始位置，需配合注意力测量。 |
| 62 | [sun2024massiveactivations](https://arxiv.org/abs/2402.17762) | 按问题选用 | 少量位置和通道出现极大激活，可能影响整序列范数及余弦。适合检查逐位置与整序列统计的差异。 |
| 63 | [barbero2024oversquashing](https://arxiv.org/abs/2406.04267) | 背景 | 研究因果注意力下信息过度压缩及任务后果，适合位置效应背景。 |
| 64 | [barbero2025firsttoken](https://arxiv.org/pdf/2504.02732) | 背景 | 分析首 token 吸引注意力的机制；要解释首位异常需有注意力或干预证据。 |
| 65 | [queipodellano2026compressionvalleys](https://proceedings.iclr.cc/paper_files/paper/2026/file/1734b19d9afe7d2c7f1154954eaf0d5a-Paper-Conference.pdf) | 背景 | 把注意力汇聚与表示压缩谷联系起来，适合同时测量注意力和表示秩时引用。 |
| 66 | [rizwan2026milliontoken](https://arxiv.org/abs/2609.08574) | 背景 | 研究百万 token 长上下文的 attention sinks；与本项目有限轮次、层间输出测量的重合度低。 |
| 67 | [zuo2024causalnope](https://arxiv.org/html/2501.00073) | 背景 | 研究无位置编码的因果 Transformer 如何利用邻近嵌入相似性表示位置。适合无位置编码对照。 |

## 引用时的版本处理

Huginn 请用 [NeurIPS 2025 正式记录](https://papers.nips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html)。Blayney 等的 [arXiv v2 记录](https://arxiv.org/abs/2604.11791)有作者填写的 NeurIPS 2026 录用说明。Hinostroza 等可从 [ICLR 2026 正式记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4aa5e0b33e6f774c0d34ab2e1bc3bced-Abstract-Conference.html)核对作者。ARLoop 和 Loop-μP 在本次筛选中按公开研究稿使用。

第 23 条检索到了 Huang 等的 [Towards Looped Models Done Right, Part II: Rethinking at Fixed Points](https://arxiv.org/abs/2610.06833)。如需引用其中的实验，应使用这份具名公开稿本身。第 36、40 条也停留在 OpenReview 验证页；没有将近似题名当作同一篇。第 24、25 条的链接可以访问，实际内容见表，应从“循环隐状态周期轨道的直接实证”引文中移出。

