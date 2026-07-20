# 相关文献与设计依据

检索日期：2026-07-19。检索使用 Crossref、PubMed 和 arXiv 官方 API，按 DOI 优先去重。
下表区分同行评审论文与预印本；预印本不等同于临床验证。

| 方向 | 文献 | 对本项目的直接启示 |
|---|---|---|
| 围术期数据 | Lee et al., *VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients*, Scientific Data (2022), [DOI](https://doi.org/10.1038/s41597-022-01411-5) | VitalDB 适合构建时间同步多参数数据，但必须区分 numeric track 与原始 waveform track。 |
| ECG QA | Oh et al., *ECG-QA*, NeurIPS 2023, [DOI](https://doi.org/10.52202/075280-2893), [arXiv](https://arxiv.org/abs/2306.15681) | ECG 问答应覆盖读取、比较和推理，并保留信号而不只依赖截图。 |
| ECG + LLM | Li et al., *ECG-LM: Understanding Electrocardiogram with a Large Language Model*, Health Data Science (2025), [DOI](https://doi.org/10.34133/hds.0221) | 说明原始 ECG 细节很重要；本项目不采用其专用 encoder，而用 short/long 多尺度渲染尽量保留这些细节供 Qwen 识别。 |
| 通用 VLM 局限 | Zhu et al., *Multimodal ChatGPT-4V for Electrocardiogram Interpretation: Promise and Limitations*, JMIR (2024), [DOI](https://doi.org/10.2196/54607) | 通用 VLM 的零样本 ECG 表现不能直接视为临床可靠，必须做领域微调和专家评估。 |
| ECG 对话模型 | Zhao et al., *ECG-Chat*, preprint (2024), [arXiv](https://arxiv.org/abs/2408.08849) | 提供 ECG-language 对齐的另一实现方向，但其预印本证据等级低于同行评审外部验证。 |
| 胸片 MLLM | Lee et al., *CXR-LLaVA*, European Radiology (2025), [DOI](https://doi.org/10.1007/s00330-024-11339-6) | PubMed 摘要报告内部/外部六类 finding 平均 F1 从 0.81 降至 0.56，说明外部域测试是硬门槛。 |
| 生物医学 VLM | Li et al., *LLaVA-Med*, NeurIPS 2023, [DOI](https://doi.org/10.52202/075280-1240) | 领域图文指令微调可显著改变通用 VLM 的医学交互能力，但不能替代专科数据。 |
| 胸片定位报告 | Bannur et al., *MAIRA-2: Grounded Radiology Report Generation*, preprint (2024), [arXiv](https://arxiv.org/abs/2406.04449) | 报告与区域证据应联合标注，不能只评自由文本相似度。 |
| 胸片基础模型 | Chen et al., *A Vision-Language Foundation Model to Enhance Efficiency of Chest X-ray Interpretation* (CheXagent), preprint (2024), [arXiv](https://arxiv.org/abs/2401.12208) | 胸片任务需要专门数据、任务拆分和细粒度评测，不宜直接沿用通用 VQA。 |
| 超声视频 | Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*, Nature (2020), [DOI](https://doi.org/10.1038/s41586-020-2145-8) | 超声是视频任务；完整心动周期和时序增强优于单帧基准。 |
| TEE 切面 | Strand et al., *Deep learning for transesophageal echocardiography view classification*, Scientific Reports (2024), [DOI](https://doi.org/10.1038/s41598-023-50735-8) | TEE 应先建立切面分类与质量控制，再做解剖/病变定位和描述。 |
| 多视频超声 VLM | Vukadinovic et al., *EchoPrime*, preprint (2024), [arXiv](https://arxiv.org/abs/2410.09704) | 完整 study 的多视图视频聚合比孤立帧更接近临床超声解释流程。 |
| Qwen-VL | Wang et al., *Qwen2-VL*, preprint (2024), [arXiv](https://arxiv.org/abs/2409.12191) | 可变分辨率与视觉定位能力适合作为屏幕 OCR/grounding 工程基线。 |
| Qwen-VL | Bai et al., *Qwen2.5-VL Technical Report*, preprint (2025), [arXiv](https://arxiv.org/abs/2502.13923) | 当前代码选择的通用视觉底座；其能力声明不是医疗安全证据。 |

## 综合判断

已有工作形成了几条可借鉴的工程信号：医学图像需要领域图文指令微调，原始 ECG 的细节必须
被保留，超声需要多帧/多视频，胸片报告需要 grounded evidence。按本项目“全部由 Qwen 识别”
的约束，WaveQA 使用可复现的 short/long 多尺度波形渲染和 Qwen 多图输入，不引入第二种模型。
这种取舍必须通过分辨率、窗口、绘图主题和外部设备测试验证，不能预先假定折线图等价于原始
波形理解。

## 检索局限

本次是面向方案设计的定向多源检索，不是 PRISMA 系统综述。模型版本和预印本状态会变化；
正式论文中引用前应再次核验版本、作者、页码和许可。TEE 专用视觉语言模型证据仍明显少于
TTE/胸片/ECG，这也是 benchmark 可以产生增量价值的部分。
