# WaveQA 技术路线

## 1. Benchmark 定义

不要把所有任务压成一个自由文本问答分数。核心是围术期诊断 track，其他任务用于拆解能力并
定位失败原因。报告每个子任务、
模态和医院/设备域的结果。

| Track | 输入 | 标准输出 | 主指标 |
|---|---|---|---|
| 麻醉事件诊断 | 同步短窗/长窗波形图 + 数值趋势图 + 检索条款 | 主诊断、严重度、证据、鉴别、病因、紧急度、建议 | 对冻结 Qwen weak 标签的分层准确率/F1 |
| 参数提取 | 监护仪截图/趋势图 | value、unit、alarm low/high、status、bbox | 数值准确率、单位准确率、字段召回率 |
| 波形理解 | 原始信号及标准化渲染图 | channel、morphology、rhythm、quality、时间段 | macro/micro F1、event-F1、AUROC |
| 视觉定位 | 屏幕、TEE、胸片、ECG | 标签 + normalized bbox；视频加时间段 | mAP、IoU、pointing accuracy |
| 视觉描述 | TEE/胸片/ECG | findings、impression、evidence region | 结构化 finding F1、临床图指标、专家评分 |

完整流程如下：

```text
raw ECG/ABP/Pleth/EtCO2       monitor/CXR/ECG/TEE image or video
             |                              |
 deterministic event-panel rendering    frame/clip sampling
             +---------------+--------------+
                             |
                  WaveQA common JSON schema
                             |
             Qwen-VL (one model, image/video inputs)
                             |
     patient/site/device held-out evaluation + human audit
```

麻醉事件样本统一以 `T0=0` 为判断时点。短窗、长窗、趋势和治疗时间线都只能显示 T0 以前的
信息。T0 后实际干预与结局单独保存在 `outcome_audit`，不进入 Qwen 输入或训练答案。完整定义
见 `ANESTHESIA_DIAGNOSIS_BENCHMARK.md`。

## 2. 推荐模型结构

### 唯一模型路线：Qwen-VL

将监护仪截图、胸片、12 导联 ECG、TEE 帧/视频和标准化波形图全部输入
`Qwen/Qwen2.5-VL-7B-Instruct`。先做 zero-shot/few-shot，再用同一 Qwen-VL 做 LoRA SFT。
代码不引入独立时序 encoder，所有任务都通过 Qwen 识别。

为了避免单张缩略图抹掉 QRS、dicrotic notch、Pleth 上升支和 capnogram phase，原始波形
统一生成两张输入图：短窗保留形态，长窗保留节律/趋势。渲染时保留通道名、单位、采样率、
时间轴和预注册 y 轴范围，并用 min-max envelope 降采样以保留尖峰。`scripts/render_waveform.py`
已经提供这一接口。Qwen 同时接收 short/long 两张图；原始数组只用于可追溯和重新渲染，
不送入其他模型。

训练顺序为：

1. 当前趋势图做 Qwen-VL zero-shot 基线；
2. 参数抽取 LoRA SFT；
3. 加入原始波形的短窗/长窗图，继续多任务 LoRA；
4. 加入监护仪、胸片、ECG 图和 TEE clip，按任务均衡采样；
5. 固定指南/说明书版本、教师模型、prompt、分辨率和 checkpoint 后生成 weak test。

## 3. 数据建设顺序

### P0：现有 VitalDB 趋势子集

- 使用当前 1,667 条 silver 参数读数样本建立 Qwen-VL zero-shot 与 LoRA baseline；
- 保持 795 个 `subjectid` 的患者级 split；
- 新增不同字体、颜色、DPI、通道顺序和遮挡的 robustness test；
- 从 test 中抽取至少 200 张，由两名标注者独立人工读数并裁决，形成 gold test。

### P1：原始生理波形

- 从 VitalDB 重新拉取原始 ECG II/V5、ART/ABP、PLETH、CO2 waveform，而不是 HR、SBP、
  SpO2、EtCO2 numeric trend，并全部渲染为 Qwen 可见图像；
- 保存原采样率、设备、单位、增益、滤波、缺失段和 case/time window；
- 同时生成短形态窗口与长上下文窗口。窗口长度应按任务确定，不应统一重采样后丢弃原始索引；
- 标签分为 morphology、rhythm/event、signal quality、artifact 和 `insufficient_evidence`；
- 事件切分以 onset/offset 和病例为单位，严格防止相邻窗口跨 split。

### P2：监护仪截图与报警

- 在不同设备主题上合成屏幕仅用于预训练；gold test 必须来自真实或受控采集界面；
- 标注参数值、单位、报警阈值、颜色/闪烁、导联脱落、传感器断开、校零和静音状态；
- 每个字段同时给文本值与 bbox，设置 OCR-only、grounding-only、joint extraction 三种问法；
- 建立跨厂商、跨分辨率、反光、倾斜、模糊和局部遮挡 test。

### P3：胸片和 12 导联 ECG

- 先接入具有明确许可的公开数据，按患者级拆分，检测与报告任务分开；
- 胸片同时保留 finding label、报告和区域证据，不只用 BLEU/ROUGE；
- ECG 同时保留原始多导联信号与纸面/数字图，单独测试 OCR、测量、节律和形态；
- 公开数据训练后必须设外部数据集测试，报告域迁移下降。

### P4：TEE 视频

- 第一步做 view classification 和图像质量；第二步做解剖结构定位；第三步才做病变描述；
- 以完整 study 为单位输入多段视频，保留角度、Doppler 模式和时间轴；
- bbox 不足以描述瓣膜运动时，使用 segmentation 或 keypoint；
- TEE 临床结论必须由具备资质的超声/麻醉专家双人复核。

## 4. 训练与实验矩阵

至少包含以下基线，才能回答“Qwen-VL 是否真的学会波形”而不是只记住布局：

| 实验 | 训练数据 | 测试目的 |
|---|---|---|
| Qwen-VL zero-shot | 无 | 通用 OCR/视觉先验 |
| Qwen-VL LoRA | trend images | 当前数据上限 |
| Qwen-VL short-only | 形态短窗图 | 细节识别能力 |
| Qwen-VL long-only | 长上下文图 | 节律/趋势能力 |
| Qwen-VL multi-image | short + long | 多尺度输入是否增益 |
| shuffled/blank image control | 破坏视觉证据 | 检测文本先验和捷径 |
| external device/site test | 未见设备/机构 | 泛化能力 |

每个结果报告 95% bootstrap CI；阈值在 validation 固定，test 只运行一次。关键消融包括
short-only/long-only、去掉患者背景、随机化通道顺序、改变绘图主题、统一/变化 y 轴范围和
blank-image control。所有消融仍使用 Qwen-VL。

## 5. 评价与发布门槛

- 参数数值：按参数预注册绝对/相对容差；当前默认仅为 `max(1, 2%)`，正式版本需由临床
  任务决定，不能所有参数共用一个容差。
- 报警阈值：只有画面中真实可见时才评分；由病例规则推断的阈值不能冒充 OCR 真值。
- 波形事件：同时报告窗口 F1 与 event onset/offset tolerance F1。
- 定位：bbox mAP@0.5 和多 IoU 阈值；小结构需额外报告 point/segmentation 指标。
- 描述：结构化 finding F1 + 胸片领域指标 + 盲法专家审阅；词面相似度不能单独决定优劣。
- 失败分析：按模态、设备、图像质量、标签置信度和人群亚组分层。

模型输出是研究用途的结构化预测，不应直接驱动治疗。上线前需要外部验证、校准、拒答策略、
日志审计和临床责任边界。
