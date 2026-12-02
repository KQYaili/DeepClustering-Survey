# 本轮完成记录

这份记录面向需要阅读、讲解和复现实验的人，按日期说明仓库做过的工作和验证结果。内部运行留痕单独保存在 `results/history/`、`results/provenance/` 和 `results/attempts/`，首页不展开内部校验字段。

## 2026-12-01

### 九张深度聚类神经网络架构图原生分 9 页复现（正文 34 页 + 附录 6 页，共 40 页）

- **一方法一页、全原生可编辑复现**：将全部 9 张方法架构图（非神经网络基线 + 8 种深度聚类模型）拆分并分别嵌入第 8–16 页独立页面，均由 `scripts/build_pptx.py` 使用 PowerPoint 原生形状、连接箭头、原生 OMML 行内公式与真实 MNIST 手写数字“3”缩略图（`presentation/assets/digit3_*.png`，由 `scripts/render_illustrations.py` 从 `strip_mnist.png` 生成）绘制：
  - **第 8 页（`S06d_basics_classic`）**：补充：非神经网络方法（K-means / PCA + K-means / GMM）结构图 + MLP/CNN/ViT 三部件速览；
  - **第 9 页（`S06e_ae_kmeans`，新增）**：1. AE + K-means（编码器/解码器 `784→500→500→2000→10`、数字“3”输入与重构、虚线二阶段 `z → K-means → 簇编号`）；
  - **第 10 页（`S07_dec`）**：2. DEC（预训练编码器、簇中心、Student-$t$ 软分配、平方锐化 $P$、$\mathrm{KL}(P\|Q)$ 与反向更新回路）；
  - **第 11 页（`S08_idec`）**：3. IDEC（A 聚类头 + B 解码器重构双分支与总损失拔河）；
  - **第 12 页（`S09_vade`）**：4. VaDE（变分编码器、$\mu/\log\sigma^2$、重参数采样、隐空间 GMM 先验、重构与后验、ELBO）；
  - **第 13 页（`S10a_simclr`，拆分独立页）**：5. SimCLR + K-means（双增强数字“3”视图、共享 `SmallCNN`、投影头 $g$、NT-Xent、二阶段 K-means）；
  - **第 14 页（`S10b_cc`，拆分独立页）**：6. CC 对比聚类（共享 `SmallCNN`、实例行对比头 + 簇列对比头 $N\times K$ 矩阵 $Y$ 与总损失）；
  - **第 15 页（`S11a_dinov2`，拆分独立页）**：7. DINOv2 + K-means（$224^2\times 3$、冻结 ViT-S/14、384 维、$L_2$ 归一化与 K-means）；
  - **第 16 页（`S11b_clip`，拆分独立页）**：8. CLIP + K-means（含“仅预训练阶段使用”文本编码器虚线框、冻结 ViT-B/32、512 维、$L_2$ 归一化、K-means 及 TAC/VLM4Cluster 前沿）。
- **合并本地手动精简并严格保留单一 PPT 文件**：依据 `research-ppt-skill` 的 `revision_audit.py` 逐页审计并合并了 37 页版中的全部手动精简修改（第 1 页“特征提取方式”、第 2–7/18 页精简标题与导语、第 34 页专注展示 4 条核心局限、第 40 页保留 12 篇核心论文），连同新增第 8–16 页共 40 页统一生成覆盖至唯一主文件 `presentation/deep-clustering-evolution-selection-guide.pptx`，移除多余的 `..._40slides.pptx` 副本；同步更新 `presentation/speaker_notes.md`、`.txt`、`.docx`、`presentation/outline.md`、`presentation/figure_registry.md` 及 `tests/test_audit_and_ppt.py`（40 页全检），并通过 `PptQA` 与云端导出逐页视觉核验。

## 2026-11-28

### PPT 全自包含重构（正文 31 页 + 附录 6 页）与 `.txt` 逐页口语讲稿导出

- **脱离仓库与论文依赖，零基础当场听懂**：
  - 将“T 恤平移 4 像素距离失配实证（`S04_pixel_distance`）”前置到第 3 页紧接“什么是深度聚类”，不再让听众往后翻页；
  - 新增第 8 页前置基石页 `S06d_basics_ae_classic`：用左侧三张卡片讲清 K-means / PCA / GMM（EM）三种经典基线，用右侧原生矢量沙漏图讲清自编码器（AE）“先压扁再还原 + SSE 重构误差”的直觉，并速览 MLP / CNN / ViT 三种看图网络部件；
  - 在各模型、推导与指标页现场补齐通俗翻译：DEC 重尾 Student-$t$ 与 KL 散度、VaDE 重参数化 $z = \mu + \sigma \odot \varepsilon$ 为何可求导、对比学习温度 $\tau$ 与 $N \times K$ 概率矩阵“行对比 vs 列对比”、$L_2$ 单位球面归一化、ARI 样本对直觉与轮廓系数边界；
  - 彻底清除幻灯片中全部对 `docs/*.md`、`configs/protocol.yaml`、`AGENTS.md`、`run_one`、`analyze.py`、`results/raw` 等仓库内部文件与编号（`E01–E05` 改为通俗中文 `实验 1–实验 5`）的跳转依赖，将末页二维码改为“延伸资料（可选）”。
- **新增动态 `.txt` 逐页口语讲稿导出**：扩展 `scripts/export_notes_docx.py` 同步生成 `presentation/speaker_notes.txt` 与 `presentation/speaker_notes.docx`，覆盖全部 37 页（31 页正文 + 6 页附录），全部数字动态绑定自 `results/tables/`，新增单元测试校验全篇零仓库跳转与 `.txt` 占位符零残留。

### PPT 全篇行内数学公式原生 OMML 化与本地版同步

- **新增跨平台纯 Python LaTeX → OMML 转换器（`src/visualization/omml.py`）**：将幻灯片正文、卡片、架构框与表格单元格中原本以纯文本下划线或 Unicode 书写的数学记号（如 `$L_{\mathrm{MSE}} + \gamma L_{\mathrm{KL}}$`、`$\lambda = 1/(\gamma D)$`、`$\sigma_{kd}^2$`、`$q^*(c \mid x) = p(c \mid z)$`、`$z \in \mathbb{R}^{10}$`、`$(p_{ij}-q_{ij})(1+\|z_i-\mu_j\|_2^2)^{-1}$`、`$f_\theta$`、`$g_\varphi$`、`$\tilde{x}_1$`、`$\hat{x}$`、`$K_{\mathrm{pred}} = K_{\mathrm{true}}$`、`$A_k, B_k$` 等）统一解析并嵌入 PowerPoint 原生可编辑公式节点（`<a14:m><m:oMath>`，Cambria Math 排版，继承周围字号、加粗与家族配色，消除纯文本拼写红线与下划线残留）。
- **同步本地保存的结构调整（正文 30 页 + 附录 6 页，共 36 页）**：保留用户在 PowerPoint 中移除 `S03_statistics_roots` 与精简封面右下角说明的修改，同步更新页码、讲稿、目录索引与回归测试（新增原生 OMML 元素校验测试）。

### 开篇叙事重构：先讲深度聚类定义、方法谱系、遴选理由与各自特点（第 2–5 页）

- **前 6 页叙事顺理成章（正文 29 → 31 页 + 6 页附录，总计 37 页）**：
  - **第 2 页**（前置 `S05_core_idea`）：先回答“深度聚类是什么”——无标签图像经编码器学出语义表示 $z$ 再聚类的定义、流程与两大核心设计问题；
  - **第 3 页**（前置 `S06_paradigms`）：再回答“深度聚类有哪些方法”——按 Zhou et al. (2025) Figure 1 呈现四类交互范式 + 外部预训练与经典统计基线；
  - **新增第 4 页 `S06b_why_methods`**：回答“为什么要选这 5 大类 11 种方法”——4 条遴选原则（谱系无盲区、同骨架控变量、直指核心命题、坦诚算力取舍）、5 大家族对照角色卡片及文献综述边界（DeepCluster / SwAV / TAC / VLM4Cluster）；
  - **新增第 5 页 `S06c_method_traits`**：回答“11 种入围方法各有什么特点”——11 行按家族着色对照表，逐一列出核心做法、突出优势与主要短板/实现边界；
  - **第 6–8 页**：在听众完全熟悉概念与方法后再提出“先改表示还是先换聚类器”三大命题（`S02_question`），衔接多元统计基石（`S03`）与像素距离失配实证（`S04`），其后依次展开逐模型架构、原始数学推导、数据集与实验设计及全部后置结果对比。
- 同步更新 `presentation/speaker_notes.md`、`presentation/speaker_notes.docx`、`presentation/outline.md`、`presentation/figure_registry.md`、`README.md`、`tests/test_audit_and_ppt.py` 与 37 页 PDF。

### 汇报与首页结构重组：原始数学推导与实验设计前置、各结果对比后置

- **扩充 4 页前置理论与实验设计页（正文 25 → 29 页 + 6 页附录，总计 35 页）**：
  - 新增第 13 页 `S11c_deriv_classical_dec`（K-means 各向同性噪声分解、PCA 线性重构等价、GMM EM 与像素对角方差轻噪坍缩、DEC Eq. 4–5 精确梯度、IDEC $\lambda = 1/(\gamma D)$ 等价换算）；
  - 新增第 14 页 `S11d_deriv_vade_contrast`（VaDE 平均场 ELBO 与闭式后验 $q^*(c\mid x)=p(c\mid z)$、对角高斯闭式 KL 与每图 SSE 边界、SimCLR InfoNCE 互信息下界、CC 行列对比与省略 $-H(Y)$ 边界、L2 归一化余弦等价）；
  - 新增第 15 页 `S12a_datasets`（MNIST / Fashion-MNIST / CIFAR-10 样例图、维度与分层切分、全部 10 类明细及三档难度阶梯）；
  - 升级第 16 页 `S12_setup`（五家族统一色标 + E01–E05 七组实验动态规模表 + 4 类受控扰动卡片）；
  - 新增第 17 页 `S12b_metrics_rules`（ARI / ACC / NMI / 宏观 Jaccard 精确公式 + Silhouette 同维边界 + 标签隔离/早停锁定/端到端耗时/分表报告四项实验铁律）。
- **全部实验结果对比统一后置**：第 18–26 页集中展示从零训练基准、t-SNE 几何、编码器×聚类器、像素 vs DINOv2、噪声鲁棒性、小样本、组件与 $\lambda$ 消融、成本前沿及无标签稳定性对比，随后第 27–29 页收束为命题回答与选型指南；同步重排 `README.md`，将理论推导、数据集与实验设计前置，将所有结果对比与主要结论置于后半部分。
- 新增 13 张 600 dpi 透明底 LaTeX 公式图（`scripts/render_equations.py` 共 23 张），同步更新 `presentation/speaker_notes.md`、`presentation/speaker_notes.docx`、`presentation/outline.md`、`presentation/figure_registry.md`、`tests/test_audit_and_ppt.py` 并导出 35 页 PDF。

### 原始数学推导、数据集与实验设计文档整理

- **重写 [数学基础与原始推导](mathematical_foundations.md)**：补齐统一符号表与教材章节映射、K-means 交替极小化与各向同性噪声保序证明、PCA 最大方差/最小重构等价证明、GMM 的 EM 推导与标准化像素对角协方差轻噪坍缩机理、DEC 原始梯度（Xie et al. Eq. 4–5）逐行求导、IDEC 权重换算证明（$\lambda = 1/(\gamma D)$）、VaDE 完整 ELBO 展开与最优簇后验 $q^*(c\mid x)=p(c\mid z)$ 证明、SimCLR NT-Xent/InfoNCE 与 CC 行列双对比及簇熵正则、L2 归一化余弦等价性，以及 ACC / NMI / ARI / 轮廓系数 / 簇均衡度 / E05 Macro Cluster Jaccard 精确公式，并逐节标注原论文与课程实现边界。
- **完善 [数据集介绍与实验协议](experiment_protocol.md)**：系统整理 MNIST / Fashion-MNIST / CIFAR-10 官方全量与确定性切分、全部 10 类标签与统计难度梯度、4 类数据扰动构造（同步更新 3 种子类别不平衡均值样本数 `20,000 / 5,749.3 / 3,901.3 / 2,422.3`）、E01–E05 七组对照实验全景矩阵（精确核对 `coverage.csv` 共 1,068 条成功记录 + 27 组 E05 `.npz`）、11 种模型架构与超参数边界总表及三套训练时间核算口径。

### 各模型网络架构图补齐与全览页新增

- **逐模型分层网络架构图（第 7–11 页，PowerPoint 原生可编辑矢量）**：对照 `src/` 实际模型代码与 `configs/protocol.yaml` 配置，全面重绘 DEC（两阶段 MLP `784→500→500→2000→10` / CIFAR ConvAE、阶段②丢弃解码器虚线分支、可学习簇中心与 KL 反向回路）、IDEC（对称自编码器沙漏结构 + 聚类/重构双分支）、VaDE（变分编码器 → `(μ, log σ²)` 双头 → 重参数 `z = μ + σ⊙ε` → 对称解码器 + 隐空间可学习 GMM 先验）、SimCLR & CC（共享 `SmallCNN 32→64→128→GAP→FC(128)` 骨干 + `MLP 128→128→128` 实例头 + `Linear 128→10+Softmax` 簇头）、DINOv2 & CLIP（`Resize 224²` → 冻结 `ViT-S/14 (384d)` / `ViT-B/32 (512d)` → `L2 归一化` → `K-means / Diag-GMM / DEC 头(D→64→10)` 三分支）。
- **新增第 12 页《各模型网络架构总览》（`S11b_architectures`）**：用 5 条按家族着色的横向泳道同屏对照全部 11 种实验模型的输入处理、表示骨干、输出头、损失目标，并从 `results/tables/e01_summary.csv` 动态绑定实测参数量（正文 25 页 + 附录 6 页共 31 页）。
- 同步更新 `presentation/speaker_notes.md`、`scripts/export_notes_docx.py`、`tests/test_audit_and_ppt.py`、`presentation/outline.md`、`presentation/figure_registry.md` 与 `README.md`。

### 汇报易懂度与图表可读性优化

- **直觉翻译与数学示意**：封面补充“看图方式（表示）”与“分组规则（聚类器）”直觉对照，并为右下角马赛克说明增加暗底条确保清晰；第 4 页高对比标注像素距离反常（11.3 > 4.8）并标注符号含义；第 6 页为四种交互范式增加一句话比喻；第 7 页 DEC 增加 `[0.70, 0.30] → [0.84, 0.16]` 数学示意卡解释平方锐化；第 8 页 IDEC 用“拔河比喻”说明 KL 与重构项权衡；第 9 页 VaDE 补充三步生成与 ELBO 通俗解释，并注明每图平方误差（SSE）实现口径；第 10 页具体化变形视图与 NT-Xent 分子分母直觉；第 11 页修正输入节点为三个数据集。
- **指标前置与图内引导**：第 12 页前置显著说明主指标 ARI 含义（0 瞎猜 / 0.5 成类 / 1.0 全对）；第 13、21 页补充 4 家族图例与底部读图总结；第 15 页修复 `representation_vs_clusterer.png` 左侧“从零训练 / 冻结预训练”裁切并标出 MNIST 自编码器最高分；第 16 页补充双马赛克视觉提示；第 17、18、19、20、21、A02 图表均新增方向/拐点/阈值引导标注，并将第 18 页右侧改为按家族着色的正面对照卡片；附录 A04 加粗各数据集最高分，A05 补充 Jaccard 直觉说明。
- **排版微调与讲稿同步**：全面消除行首孤立标点与单字换行，同步更新 `presentation/speaker_notes.md` 与 `presentation/speaker_notes.docx`，重新导出同名 PDF 并通过全部 25 项单元测试。

### 汇报重做

- 幻灯片按“一页一个结论”重写：标题直接写结论，正文给一张证据图；24 页正文 + 6 页附录，页面 ID 与讲稿一一对应。
- 颜色只表示方法家族，全篇一致；文字使用中性色。结果图按幻灯片上的实际尺寸绘制，图中文字不小于 11 pt。
- 新增三类插图：Fashion-MNIST 上“平移 4 像素的 T 恤比另一类图像离原图更远”的统计与示例；同一批 CIFAR-10 测试图在像素空间与 DINOv2 空间中的排列；三个数据集的样例与噪声示例。插图不读取测试标签。
- 公式改用 LaTeX 排版；概念示意图用 PowerPoint 原生形状绘制。
- 幻灯片和讲稿中的数字在构建时从 `results/tables` 读取，讲稿用 `{名称}` 占位符引用。

### 补充实验

以下设置在运行前登记到 `configs/protocol.yaml`：

- E02 与 E04 补跑种子 1、2；E04 从 CIFAR-10 扩展到 MNIST 和 Fashion-MNIST（5 种表示 × 3 种聚类器）。
- E03 的四个因素补跑种子 1、2（K-means、AE + K-means、DEC、IDEC）；CC 的数据增强在 CPU 上逐张进行，耗时过长，保持单种子。
- `E02_fixed`：关闭早停与追加轮次，每个 λ 训练 50 轮，把 λ 与训练轮数分开。
- 测试噪声评估覆盖 E01 的全部拟合和 E03 种子 0 的变体，与原始运行一致。
- 新运行在 Colab T4 与本机 CPU 上完成，记录中的 `device` 字段注明硬件；训练时间对比只使用原笔记本 GPU 上的 E01 记录。

## 2026-11-27

### 首页与文件命名

- 重写 GitHub 首页，先放深度聚类范式总览图，再用通俗语言说明研究问题、主要发现、实验规则和阅读顺序。
- 首页去掉提交编号、代码校验串和面向工具的过程描述，改为面向听讲者的导航。
- 汇报文件统一使用 `presentation/deep-clustering-evolution-selection-guide.pptx` 和同名 PDF，文件名直接说明内容。
- 历史备份和协议修复目录使用可读的日期与用途命名，便于人类查找。

### PPT 可编辑化

- LaTeX 公式从 PNG 改成 Cambria Math 原生文本框。公式中的变量、上下标、希腊字母和罗马字符可以直接编辑。
- K-means、DEC、IDEC、VaDE、KL 和帕累托公式改用原生文本，避免分数线、长横线和罗马字符在紧裁切时变短。
- 范式演进、四维分类、DEC/IDEC、VaDE、对比聚类和预训练解耦图改用 PowerPoint 原生文本框、矩形和连接线。图中文字、边框和连接线可以单独移动或修改。
- 实验数据图继续由 `scripts/analyze.py` 从结果表生成，作为完整数据图保留在 PPT 中。
- PPT 采用一页一目的的讲解顺序，逐页备注保存在 `presentation/speaker_notes.md`。

### 实验与文档

- 保留统一协议、标签隔离、早停规则和失败运行记录。
- 汇总表和科研图继续从 `results/raw/` 自动生成，避免在结果目录或 PPT 中手填数字。
- README、实验协议、文献综述、数学基础、分类框架和方法选型文档同步更新，补充实现边界和读者说明。
- Google Drive 继续保存模型权重、外部预训练缓存和完整运行归档，GitHub 保留代码、协议、表格、轻量嵌入、图表和汇报文件。

### 验证

已运行以下检查：

```text
python tests/test_core.py
python tests/test_experiment_execution.py
python scripts/analyze.py
python scripts/build_pptx.py
```

PPT 共 30 页，讲稿按 Slide ID 绑定。公式和主要概念图在导出预览中检查过，长公式和连接线没有再使用紧裁切的公式图片。

## 已知边界

- 实验数据图是由结果表生成的图片，适合保持整张图的坐标轴、图例和统计标记。需要修改数据时，应改原始结果或分析脚本后重新生成。
- SimCLR 和 CC 使用课程版小型 CNN，CC 省略原论文边际簇熵项。VaDE 使用每张图的平方误差，GMM 使用标准化后的对角协方差。
- 稳定性诊断与 CC 的敏感性实验为单种子；预训练路线包含外部数据预算。结论只适用于当前实验协议。
