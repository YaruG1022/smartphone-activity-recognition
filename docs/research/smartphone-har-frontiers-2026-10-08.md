# 手机人体活动识别的近期深度学习研究

查阅日期：2026-10-08。范围为手机惯性传感器（inertial sensors）的人体活动识别（human activity recognition, HAR），重点检索 2025–2026 年原论文、出版社页面及作者代码。这里的活动包括走路、上下楼、坐立等，不是以视频为输入的动作识别（video action recognition）。本文是研究记录，不代表 HARSS 已实现或验证这些方法；检索不是完整系统综述（systematic review）。

## 主要判断

本次检索显示，近期创新已经延伸到自监督学习（self-supervised learning）、跨域适应（domain adaptation）、状态空间模型（state-space model）、传感器与语言对齐（sensor-language alignment）、开放集识别（open-set recognition）及端侧个性化（on-device personalization）。这些方向的目标不同，不能用不同论文的准确率（accuracy）直接排名。以下区分手机专门研究、包含手机数据的通用传感器研究，以及尚待进一步验证的预印本（preprint）。

## 1. 2026：手机专门的自监督学习大规模比较

论文：*Benchmarking Encoders and Self-Supervised Learning for Smartphone-Based Human Activity Recognition*。IEEE Access，2026-03-02；DOI：10.1109/ACCESS.2026.3669412。[出版社页面](https://ieeeaccess.ieee.org/featured-article/benchmarking-encoders-and-self-supervised-learning-for-smartphone-based-human-activity-recognition/)

作者比较 11,232 个训练模型：六种编码器（encoder）、四种自监督学习方法、不同标注量及冻结和全量微调（full fine-tuning）。时间与频率一致性（Time-Frequency Consistency, TF-C）在少标注条件下突出；每类 25–50 个标注样本可达到峰值准确率的 95% 以上。CNN-PFF 与 TF-C 在多数配置中表现最好，ResNet-SE-5 总体更稳健，全量微调通常好于冻结。这不是“所有数据都由 Transformer 胜出”的证据。[出版社摘要](https://ieeeaccess.ieee.org/featured-article/benchmarking-encoders-and-self-supervised-learning-for-smartphone-based-human-activity-recognition/)

手机相关性很强：作者的 DAGHAR 统一输入为六通道、60 个时间点；包含 KuHar、MotionSense、RealWorld Thigh、RealWorld Waist、UCI-HAR、WISDM。作者公开了模型权重（model weights）和复现说明（replication guide）。局限：结论限定于统一处理的数据及所比较方法，尚不能推断自由生活条件下的电量或实时性能。[官方代码与数据说明](https://github.com/H-IAAC/benchmarking-encoders-ssl-har)

## 2. 2026：LAGOON，以跨域适应解决用户和设备差异

论文：*Contrastive domain adaptation with time-lag attention for wearable sensor time-series*。Expert Systems with Applications，2026；DOI：10.1016/j.eswa.2026.131087。[出版社摘要](https://www.sciencedirect.com/science/article/abs/pii/S0957417426000011)

LAGOON 使用对比式无监督域适应（contrastive unsupervised domain adaptation）。TraMixer 使用因果、按通道的时间滞后注意力（causal channel-wise time-lag attention）；教师与学生（teacher-student）框架结合移动平均教师（moving-average teacher）与逐步增强的对齐，降低伪标签噪声（pseudo-label noise）。出版社列出的评估包括 UCI-HAR、HHAR、WISDM、SSC，报告平均宏平均 F1 分数（macro-averaged F1 score）提升 6.38 个百分点。[出版社摘要与亮点](https://www.sciencedirect.com/science/article/abs/pii/S0957417426000011)

边界：这是包含手机数据的传感器研究，不能称全部数据都是手机；HHAR 还可能含手表。此次只能读取出版社摘要和亮点，完整划分、SSC 设备组成及代码未核实，因此这里不把提升数字当可直接复现的手机结论。

## 3. 2025：SensorLLM，把时序信号接入大型语言模型

论文：*SensorLLM: Aligning Large Language Models with Motion Sensors for Human Activity Recognition*。EMNLP 2025 正式论文，DOI：10.18653/v1/2025.emnlp-main.19。[正式论文页面](https://aclanthology.org/2025.emnlp-main.19/)

先把时间序列模型 Chronos 的表示与自动生成的趋势描述对齐，再进行任务感知调优（task-aware tuning）；通道特殊标记（channel-specific special tokens）保留不同传感器的信息。官方实现支持 Chronos 和 LLaMA，并提供两阶段训练；这不是只把原始数字写进提示词（prompt）。[作者代码](https://github.com/cruiseresearchgroup/SensorLLM)

五个数据中只有 UCI-HAR 是明确的手机直接证据，其余 USC-HAD、PAMAP2、MHealth、CAPTURE-24 属于更广义佩戴传感器。正式论文表 2 中，UCI-HAR 宏平均 F1 分数为 91.2%，低于 Attend 的 93.2%；四个其他数据上领先并不等于手机上最优。表 5 的跨数据实验仍有目标任务调优，不能当完全零样本识别（zero-shot recognition）。论文比较 3B 和 8B 版本，但未据此证明普通手机可低耗电运行。[正式论文表 2、表 5 及第 5 节](https://aclanthology.org/anthology-files/pdf/emnlp/2025.emnlp-main.19.pdf)

## 4. 2025：ActivityMamba，卷积与状态空间模型混合

论文：*ActivityMamba: A CNN-Mamba Hybrid Neural Network for Efficient Human Activity Recognition*。IEEE Transactions on Mobile Computing，2025-02-24 在线发表，24(8): 6797–6811；DOI：10.1109/TMC.2025.3544573。[出版社原文页面](https://ieeexplore.ieee.org/document/10899893/)

SE-Mamba 模块结合卷积神经网络（convolutional neural network, CNN）的局部特征和视觉 Mamba（visual Mamba）的全局上下文建模，以较少参数和浮点运算（floating-point operations）比较视觉 Transformer、视觉 Mamba 和卷积模型。五个数据跨三类感知方式，包含手机 UCI-HAR 和 UniMiB；出版社摘要报告 UCI-HAR 准确率 98.59%、F1 分数 98.65%。它说明 Mamba 已用于手机相关数据，不能把所有结果都视为手机结果。[出版社摘要](https://ieeexplore.ieee.org/document/10899893/)

限制：此次未读取完整实验协议，未核实该 F1 分数的平均方式、划分及手机实机耗电，不能和 SensorLLM 数字直接排名。模型计算量小也不自动等于端侧延迟低。

## 5. 2026：生成式重建补全缺失手机传感器

论文：*Generative AI-driven sensor fusion for missing-modality and open-set smartphone activity recognition*。Discover Computing，2026-08-11；DOI：10.1007/s10791-026-10408-2。[出版社全文](https://link.springer.com/article/10.1007/s10791-026-10408-2)

双向跨模态条件生成对抗网络（Cross-Modal Conditional Generative Adversarial Network, CM-CGAN）用加速度估计缺失陀螺仪信号，或反向重建。随后提取人工时域和频域特征（engineered temporal and spectral features），以随机森林（Random Forest）分类，并用校准的最大后验概率阈值（calibrated maximum-posterior threshold）拒绝未知活动。因此深度学习负责重建，分类器不是端到端神经网络。评估基于 UCI-HAR 的受试者不重叠划分（subject-disjoint split），在官方划分内选取 8,650 个窗口。[全文第 3–4 节](https://link.springer.com/article/10.1007/s10791-026-10408-2)

作者明确限制为腰部手机、六种脚本化活动，开放集实验是在同一个数据内留出活动；不能据此断言已覆盖真实未知活动、任意放置方式或异质硬件。[全文第 7 节](https://link.springer.com/article/10.1007/s10791-026-10408-2)

## 6. 2026-08：HALO，异质感知与语言对齐的基础模型

论文：*HALO: A Heterogeneity-Aware Language-Aligned IMU Foundation Model for Open-Set Human Activity Recognition*，arXiv:2608.27233v1，2026-08-27 预印本；本文标注代码和权重将于正式发表后公开。[作者全文](https://arxiv.org/html/2608.27233v1)

技术为掩码自编码（masked autoencoding）、片段级对比学习（patch-level contrastive learning）、适应不同采样率的自适应池化（adaptive pooling）、按通道共享处理，以及传感器位置文字条件化（sensor-placement text conditioning）。第二阶段与冻结的 Sentence-BERT 对齐，以同义词感知软对比学习（synonym-aware soft contrastive learning）缓解不同数据标签命名冲突；识别通过文字标签的余弦相似度（cosine similarity）检索。它可以在部署前缓存文字表示，不必每个窗口运行生成式大型语言模型（large language model）。[全文第 4–5 节](https://arxiv.org/html/2608.27233v1)

作者用 10 个训练数据和 7 个留出数据，含手机及身体佩戴设备；因此是跨设备基础模型（foundation model），不是纯手机模型。限制尤其重要：两个严重域外（out-of-domain）数据上全部模型的零样本结果崩溃；主比较的采样率和描述信息也有差异。约 35M 是可训练参数，含冻结文字编码器的推理总量约 58M，不能混用。[全文第 6 节与表 2](https://arxiv.org/html/2608.27233v1)

## 7. 2026-09：EdgeHAR，紧凑基础模型与少量目标数据适配

论文：*EdgeHAR: An Edge-Native Compact Sensor Foundation Model for Human Activity Recognition*，arXiv:2609.14498v1，2026-09；全文标注 UbiComp Companion ’26，会议为 2026-10-11–15，DOI：10.1145/3798063.3837321。截至查阅日优先按可读作者预印本分析，不把它称已核实的期刊长文。[作者全文](https://arxiv.org/html/2609.14498v1)

核心是将活动语义（activity semantics）、运动动态（motion dynamics）和采集上下文（acquisition context）拆分为三种潜在表示（latent representations），再用轻量适配模块（lightweight adaptation modules）处理新用户、设备、位置或活动。跨数据评估含 UCI、MotionSense、HHAR、Shoaib，另以 PAMAP2 评估新活动；适配实验通常使用 2% 目标数据。[全文第 2–3 节](https://arxiv.org/html/2609.14498v1)

表 6 报告部署版本 1.086M 参数、4.14 MB、中央处理器（central processing unit, CPU）推理 79 ms，但正文未清楚交代该表硬件，不能转为具体手机承诺。表 5 某个跨位置零样本结果只有 6.00%，虽然少样本适配后较高，也不能说无标注即可稳健换位置。方法细节和复现资源仍需进一步核实。[全文表 5–6](https://arxiv.org/html/2609.14498v1)

## 8. 2026：ZARA，以证据检索支持语言模型推理

论文：*ZARA: Training-Free Motion Time-Series Reasoning via Evidence-Grounded LLM Agents*。ACL 2026 正式长文，2026-07，DOI：10.18653/v1/2026.acl-long.684。[正式论文页面](https://aclanthology.org/2026.acl-long.684/)

ZARA 将参考信号中的统计规律提炼为文字知识库（textual knowledge base），再以检索增强（retrieval augmentation）的智能体（agent）迭代选择区分活动的证据。它避免只让语言模型猜测原始数字，技术重点是基于证据的推理（evidence-grounded reasoning），而非新训练一个大型编码器。[正式摘要](https://aclanthology.org/2026.acl-long.684/)

主研究者核查正式全文和作者代码后确认：八个评估数据中包含手机 UCI-HAR、Shoaib、WISDM；免训练（training-free）指推理时不微调语言模型，并不等于无需带标签参考数据，系统仍使用带标签支持集（labeled support set）和 AutoGluon 先验（prior）。官方实现使用 Gemini 的应用程序编程接口（application programming interface, API），不能据此声称手机完全离线运行。该方向适合开放活动解释与推理，是否适合持续后台低功耗识别仍需测量。[正式全文](https://aclanthology.org/2026.acl-long.684.pdf)、[官方代码](https://github.com/zechenli03/ZARA)

## 与 HARSS 的关系：工程判断与可选练习

若先做能在手机工作的原型（prototype），更可操作的顺序是：固定受试者独立评估（subject-independent evaluation），比较小型卷积基线（baseline）、卷积与 Mamba 混合，再加入自监督预训练（self-supervised pretraining）；语言对齐基础模型适合研究跨数据及新标签能力。这个顺序是工程判断，尚无 HARSS 实测依据。

可选机器学习工程（machine learning engineering）练习：亲手复现 IEEE Access 论文的一个公开权重，在相同数据划分上报告准确率、宏平均 F1 分数及混淆矩阵（confusion matrix）；再限制每类标注量比较从头训练和微调。完成标准是保存数据版本、随机种子（random seed）、配置与结果，能由别人复跑；这些可以成为可核实的复现实验和误差分析（error analysis）证据。未经选择，不为此扩大项目实现范围。

## 检索边界

另发现 SensorLM 的大规模传感器语言预训练（sensor-language pretraining），但其原始声明为可穿戴传感器（wearable sensors），不能把规模和零样本能力直接当手机证据。[作者摘要](https://arxiv.org/abs/2506.09108)

另查到 2026 CCDC 的 *Multi-Branch Cross-Receptive Field Network for Wearable Human Action Recognition*，结合小波增强 Mamba（wavelet-transform-enhanced Mamba）和多核深度卷积（multi-kernel depthwise convolution），评估含 UCI-HAR、WISDM、UniMiB-SHAR；此次只有会议摘要可读，未将其数值或性能结论列入主证据。[会议官方页面](https://cmsweb.com.sg/rps2prod/ccdc2026/epro/html/MonBIS-21.html)
