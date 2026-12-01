# 汇报结构

正文 34 页，附录 6 页用于答疑（共 40 页）。全篇按 **“什么是深度聚类 → 像素距离失配实证 → 深度聚类有哪些方法 → 为什么要选这 11 种 → 每种方法各有什么特点 → 核心研究问题 → 9 张逐方法独立架构图（经典基线 + 8 种深度聚类方法分 9 页展示）与架构总览 → 原始数学推导 → 数据集、实验设计与指标铁律 → 全部实验结果对比 → 结论与实战选型”** 顺序组织，零基础听众无需提前翻阅论文或代码仓库即可全程听懂；所有实验结果对比统一放在后半部分。每页只讲一个结论：标题写结论，正文给证据。页面 ID 与 `presentation/speaker_notes.md` 一一对应，构建时校验并同步导出 `presentation/speaker_notes.txt` 与 `presentation/speaker_notes.docx`。

| 页 | 页面 ID | 部分 | 标题（结论） | 证据 |
| --- | --- | --- | --- | --- |
| 1 | `S01_cover` | 封面 | 深度聚类：范式演进、对照实验与方法选择 | CIFAR-10 测试图按 DINOv2 表示排列 |
| 2 | `S05_core_idea` | 概念与方法 | 深度聚类是什么？先学语义表示，再做无标签分组 | 编码器—表示—聚类流程、无标签定义与两个核心设计问题 |
| 3 | `S04_pixel_distance` | 概念与方法 | 直觉实证：为什么不能直接按原始像素聚类？ | 平移 4 像素的 T 恤与另一类图像的像素距离（99.9% 失配） |
| 4 | `S06_paradigms` | 概念与方法 | 深度聚类有哪些方法？四类交互范式与外部预训练并存 | Zhou et al. (2025) 四类交互范式 + 外部预训练与经典基线 |
| 5 | `S06b_why_methods` | 概念与方法 | 为什么选这 5 大类 11 种方法？覆盖完整谱系且严格控制变量 | 4 条遴选原则、5 大家族角色对照与文献综述取舍边界 |
| 6 | `S06c_method_traits` | 概念与方法 | 11 种入围方法各有什么特点？机制、优势与短板一览 | 11 种方法核心做法、突出特点与主要短板/实现边界总表 |
| 7 | `S02_question` | 研究问题 | 核心研究问题：先改表示，还是先换聚类器？ | 三个可检验命题与全篇五步路线 |
| 8 | `S06d_basics_classic` | 模型架构 | 前置基石：非神经网络方法与三种神经网络看图部件 | 补充：非神经网络方法（K-means / PCA+K-means / GMM）结构图与 MLP/CNN/ViT 速览 |
| 9 | `S06e_ae_kmeans` | 模型架构 | 1. AE + K-means：先用自编码器学语义特征，再离线聚类 | 1. AE + K-means 原生结构图（数字“3”输入/重构、$784\to 500\to 500\to 2000\to 10$、阶段二 K-means） |
| 10 | `S07_dec` | 模型架构 | 2. DEC：用自己最有把握的预测训练自己 | 2. DEC 原生结构图（预训练编码器、簇中心、Student-$t$、锐化 $P$、KL 与反传回路）+ 平方锐化示意 |
| 11 | `S08_idec` | 模型架构 | 3. IDEC：保留解码器，防止表示被聚类目标拉坏 | 3. IDEC 双分支原生结构图（A 聚类头 + B 解码器重构、总损失拔河与 $\lambda = 1/(\gamma D)$） |
| 12 | `S09_vade` | 模型架构 | 4. VaDE：把高斯混合模型搬进隐空间 | 4. VaDE 原生结构图（变分编码器、$\mu/\log\sigma^2$、重参数采样、隐空间 GMM 先验、重构与后验、ELBO） |
| 13 | `S10a_simclr` | 模型架构 | 5. SimCLR + K-means：同图两张变形照应当靠近 | 5. SimCLR + K-means 原生结构图（双增强视图、共享 SmallCNN、投影头 $g$、NT-Xent、阶段二 K-means） |
| 14 | `S10b_cc` | 模型架构 | 6. CC（对比聚类）：行对比学特征，列对比直接出簇 | 6. CC 原生结构图（共享 SmallCNN、实例行对比头 + 簇列对比头 $N\times K$ 矩阵 $Y$、总损失与实现边界） |
| 15 | `S11a_dinov2` | 模型架构 | 7. DINOv2 + K-means：冻结纯视觉大模型，直接划簇 | 7. DINOv2 + K-means 原生结构图（$224^2\times 3 \to$ 冻结 ViT-S/14 $\to$ 384 维 $\to L_2 \to$ K-means） |
| 16 | `S11b_clip` | 模型架构 | 8. CLIP + K-means：借用图文预训练视觉特征与前沿延伸 | 8. CLIP + K-means 原生结构图（含仅预训练用文本编码器虚线框、冻结 ViT-B/32、512 维、$L_2$）+ TAC/VLM4Cluster |
| 17 | `S11b_architectures` | 模型架构 | 各模型网络架构总览：从像素统计到预训练骨干 | 5 大家族 11 种模型的分层结构、目标函数与实测参数量对照 |
| 18 | `S11c_deriv_classical_dec` | 原始数学推导 | 原始数学推导（一）：经典统计基础与 DEC / IDEC 梯度 | K-means 抗噪分解、PCA 等价、GMM 像素塌缩、DEC 梯度与 IDEC 换算 |
| 19 | `S11d_deriv_vade_contrast` | 原始数学推导 | 原始数学推导（二）：VaDE 变分下界与对比学习 / 余弦几何 | VaDE 闭式后验与 KL、InfoNCE 互信息下界、CC 熵项边界与 $L_2$ 余弦等价 |
| 20 | `S12a_datasets` | 数据与实验设计 | 三个基准数据集构成从灰度笔画到自然图像的难度阶梯 | MNIST / Fashion-MNIST / CIFAR-10 样例条、维度划分、10 类全称与难度梯度 |
| 21 | `S12_setup` | 数据与实验设计 | 五组对照实验设计：从零基准、消融、压测到特征分解 | 5 家族色标、实验 1–5 规模矩阵与 4 类受控扰动构造 |
| 22 | `S12b_metrics_rules` | 数据与实验设计 | 评价指标通俗解释与四项防泄密实验铁律 | ARI / ACC / NMI / 宏观 Jaccard 直观解释、轮廓系数边界与四项铁律 |
| 23 | `S13_benchmark` | 实验结果对比 | 从零训练：DEC 与 VaDE 领先，CIFAR-10 上全部失效 | `results/figures/benchmark_ari.png` |
| 24 | `S14_geometry` | 实验结果对比 | 非线性表示先把类拉开，DEC 再把每个簇压紧 | `results/figures/embeddings_tsne.png` |
| 25 | `S15_representation_vs_clusterer` | 实验结果对比 | 换表示与换聚类器带来的 ARI 变化（数值随结果表更新） | `results/figures/representation_vs_clusterer.png` |
| 26 | `S16_pixels_vs_dinov2` | 实验结果对比 | 同一批 CIFAR-10 图像：像素空间按颜色排，DINOv2 空间按物体排 | `presentation/assets/mosaic_*.png` |
| 27 | `S17_noise` | 实验结果对比 | 加噪后排名反转 | `results/figures/noise_robustness.png` |
| 28 | `S18_sample_size` | 实验结果对比 | 训练样本很少时，联合优化不如 K-means | `results/figures/sample_size.png` |
| 29 | `S19_components` | 实验结果对比 | IDEC 组件消融与重构权重 λ | `results/figures/components_lambda.png` |
| 30 | `S20_cost` | 实验结果对比 | 精度与训练成本 | `results/figures/cost_frontier.png` |
| 31 | `S21_stability` | 实验结果对比 | 没有标签时，“稳定”选不出“正确” | `results/figures/stability_vs_ari.png` |
| 32 | `S22_verdict` | 结论与选型 | 三个命题的回答 | 关键数值 |
| 33 | `S23_selection_guide` | 结论与选型 | 方法选择：先问表示从哪里来，再问数据和预算 | 选择流程 |
| 34 | `S24_limits_and_close` | 结论与选型 | 局限与展望 | 局限、前沿与可选延伸资料二维码 |

## 附录

| 页 | 页面 ID | 内容 |
| --- | --- | --- |
| A01 | `A01_benchmark_table` | 从零训练基准：三个数据集的 ACC、NMI、ARI |
| A02 | `A02_ablations` | IDEC 隐空间维度；λ 在早停与固定 50 轮下的对照 |
| A03 | `A03_sensitivity` | 簇数设错、训练集混入噪声图、类别不平衡 |
| A04 | `A04_encoder_clusterer_table` | 编码器 × 聚类器完整数值 |
| A05 | `A05_stability_table` | 无标签稳定性诊断完整记录 |
| A06 | `A06_references` | 参考文献 |

## 视觉规则

- 颜色只表示方法家族，全篇一致：灰色经典方法，蓝色自编码器系，紫色生成式，绿色对比学习，橙色外部预训练。文字一律中性色。
- 字号：标题 27 pt，正文 9.8–20 pt，图中文字不小于 11 pt；图表按幻灯片上的实际尺寸绘制；行内数学符号全部以原生 PowerPoint OMML 公式插入。
- 所有数字在构建时从 `results/tables` 读取，讲稿中的 `{名称}` 占位符同样在构建时填入。
