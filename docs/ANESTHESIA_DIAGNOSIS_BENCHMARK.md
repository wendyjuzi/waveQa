# 麻醉波形诊断 Benchmark 设计

## 1. 核心任务

本 benchmark 的核心不是单通道形态分类，而是让同一个 Qwen-VL 根据围术期多图像证据，
输出可逐字段核对的诊断 JSON：

```text
ECG + ABP + Pleth + CO2/AWP 波形图
        + 5--10 min 数值趋势图
        + T0 前药物/呼吸机变化图（可选）
                         |
                    Qwen-VL
                         |
      事件诊断 + 严重度 + 证据 + 鉴别 + 病因 + 紧急度 + 建议
```

所有信号都先确定性渲染成图片，模型只走 Qwen-VL 视觉链路。生成图片时使用原始数组，
评测时不把数组、规则特征或事件标签作为额外模型输入。

## 2. 一个样本包含什么

以临床判断时点 `T0=0` 为索引，每个事件建议使用三张必选图和一张可选图：

| 图片角色 | 时间范围 | 目的 |
|---|---:|---|
| `short_waveform` | T0 前 10 s | QRS、动脉波切迹、Pleth、capnogram 等细节 |
| `context_waveform` | T0 前 60 s | 节律、持续性、通道间一致性和伪差 |
| `numeric_trend` | T0 前 5--10 min | MAP、SpO2、EtCO2、HR、BIS 的演变与严重度 |
| `therapy_timeline` | 仅 T0 之前 | 药物泵、通气参数或手术事件的先后关系 |

图片必须显示通道名、单位、相对时间轴、合理的 y 轴范围和缺失段。不得把诊断名称、事件框、
规则命中结果或答案区域画到输入图里。`visible_until_sec` 必须小于等于 0；任何 T0 后操作和
结局都不能进入模型输入。

## 3. 诊断 JSON

标准实现见 `configs/anesthesia_diagnosis.example.json`。模型需要返回：

- `primary_diagnosis`：受控词表中的主要围术期事件/综合征；
- `status`、`severity`、`certainty`：是否存在、严重度和证据确定性；
- `observable_findings`：图中可直接核验的原子事实；
- `evidence`：通道、发现、相对 T0 的时间段和可选 bbox；
- `differential_diagnoses`、`likely_causes`：鉴别和最可能原因；
- `urgency`、`recommended_actions`：处置优先级和建议；
- `limitations`：缺失通道、伪差或证据不足。

实际干预和后续反应位于样本根部的 `outcome_audit`，不属于模型应答，也不进入 SFT target。
它只用于回顾性分析，例如判断医生是否采取了措施、波形是否恢复。实际发生的操作不自动等于
正确处理。

## 4. 首版受控诊断词表

主诊断应优先描述当前可观察的事件或综合征，把机制放在 `likely_causes`，避免把不确定病因
伪装成图像真值。证据不足时使用 `diagnostic_family=indeterminate`，而不是强制猜测家族。

| 家族 | 首版建议主诊断 |
|---|---|
| `arrhythmia` | sinus_bradycardia、sinus_tachycardia、atrial_fibrillation、frequent_ectopy、supraventricular_tachycardia、ventricular_tachycardia、ventricular_fibrillation、asystole |
| `hemodynamic` | intraoperative_hypotension、severe_hypotension、intraoperative_hypertension、narrow_pulse_pressure、marked_pulse_pressure_variation |
| `oxygenation_perfusion` | hypoxemia、progressive_desaturation、poor_peripheral_perfusion、pulse_oximetry_signal_loss |
| `ventilation_airway` | apnea_or_absent_capnogram、hypoventilation、hyperventilation、rebreathing_pattern、obstructive_capnogram、bronchospasm_pattern、airway_or_circuit_disconnection_suspected |
| `anesthesia_depth` | probable_inadequate_anesthetic_depth、probable_excessive_anesthetic_depth |
| `equipment_artifact` | overdamped_abp、underdamped_abp、arterial_line_flush_artifact、abp_transducer_or_zeroing_problem、ecg_lead_off_or_noise、pleth_motion_artifact、capnography_sampling_artifact |
| `combined` | 同时存在两个需要独立处理的主要事件，具体事件写入 `secondary_diagnoses` |

词表定义来自预先选定并冻结版本的临床指南、共识和设备说明书。每个术语记录适用条款、
纳入条件、排除条件、最短持续时间和常见混淆项。不能只靠阈值区分真实低血压与 ABP 阻尼，
也不能只靠 SpO2 数值区分低氧与 Pleth 信号差。

## 5. 从 VitalDB 构造样本

事件挖掘规则只负责找候选窗口，诊断 JSON 由指南增强的 Qwen-VL 生成：

1. 用 MAP、SpO2、EtCO2、HR、BIS 和泵/呼吸机轨道高召回检索候选事件。
2. 从每个候选点提取同步 ECG、ART/ABP、Pleth、CO2、AWP 和数值趋势。
3. 生成短窗、上下文窗、趋势图及可选的 T0 前治疗时间线。
4. 按事件类型、设备型号和可见通道，从冻结的指南/说明书库检索相关条款。
5. 将波形图片、检索条款和固定 JSON schema 一起送入 Qwen-VL，温度设为 0，生成诊断标签。
6. 保存模型、prompt 版本、每条检索文本的 ID、文档版本、章节和 hash。
7. 可使用同一 Qwen 教师模型的第二次结构化核对剔除 JSON 不完整、证据越过 T0 或引用不匹配的样本。
8. `outcome_audit` 只用于后续分析，不回填模型标签。

VitalDB Arrhythmia Database 的专家节律标签可作为节律事件的高质量起点。完整 VitalDB 用于
低血压、低氧、通气、麻醉深度和设备伪差等多通道事件。当前 `Anes_Dataset/images` 主要是
5 分钟数值趋势图，不能单独支持 ECG/ABP/Pleth/CO2 形态证据，应作为 `numeric_trend`，而非
原始波形图。

## 6. 指南与说明书知识库

文档先转换成带版本的结构化片段，每个片段至少包含 `reference_id`、文档类型、标题、发布机构、
版本、章节、原文摘录、来源地址和文件 hash。不要把整本 PDF 无差别塞入 prompt；先按诊断家族、
设备厂商/型号和通道检索，再把少量相关原文交给 Qwen。

建议分四类管理：围术期血流动力学/低血压指南、困难气道与通气监测指南、心电节律相关指南、
具体监护仪/压力模块/呼气末二氧化碳模块说明书。说明书主要约束设备状态和伪差，临床指南主要
约束事件定义、紧急度和建议处理，二者不能互相替代。

## 7. 标签等级

| JSON 区域 | 默认来源 | 标签等级 |
|---|---|---|
| 数值事件、持续时间、可见趋势 | VitalDB 对齐和确定性计算 | `silver` |
| VitalDB Arrhythmia 原始节律标签 | 原数据集标注 | 保留原数据集等级 |
| 波形形态、伪差类型 | 图片 + 说明书 + Qwen-VL | `weak` |
| 主诊断、严重度、确定性 | 图片 + 指南 + Qwen-VL | `weak` |
| 鉴别诊断、可能病因 | 图片 + 指南 + Qwen-VL | `weak` |
| 紧急度、建议处理 | 图片 + 指南 + Qwen-VL | `weak` |
| 实际干预、反应和结局 | T0 后记录 | 仅 `outcome_audit` |

`provenance.field_label_tiers` 逐字段保存等级。Qwen 自动生成的字段不能标记为 `gold`；必须记录
`annotation_model`、`annotation_prompt_version` 和 `knowledge_reference_ids`。这种 test 衡量的是
对冻结伪标签的复现能力，不代表临床真值准确率。

## 8. 评测与数据划分

按患者划分 train/validation/test；同一病例的相邻窗口不得跨集合。对每个主事件加入正常对照、
伪差对照和相似鉴别事件，防止模型只学阈值颜色或固定布局。

分别报告三个层级，不用一个自由文本相似度掩盖错误：

- 观察层：status、主诊断、家族、严重度、可见 finding F1、通道证据 F1；
- 推理层：certainty、differential F1、likely-cause F1；
- 处置层：urgency accuracy、recommended-action F1。

所有指标按诊断家族、图像质量、设备来源和标签等级分层。测试中加入 short-only、context-only、
乱序通道、空白图、改变颜色/布局和外部设备数据，用于验证 Qwen 是否真正利用视觉证据。

同一个 Qwen checkpoint 不应既生成 test 标签又作为被测模型，否则结果会偏向教师自身表达。
建议用服务器上的较大 Qwen-VL 作为固定教师生成 weak 标签，用不同规模或不同 checkpoint 的
Qwen-VL 做训练和测试，并报告 teacher-agreement，而不是 clinical accuracy。

## 9. 推荐的首版规模

先自动构造约 1,000 个事件窗口验证检索、渲染、JSON 合法率和类别覆盖，再扩展到 5,000--20,000
个 weak 样本。每个主要类别保留正常对照、困难阴性和设备伪差；按患者拆分，冻结文档版本、
教师模型和 prompt 后再生成 test，避免一边看测试结果一边改伪标签。

## 10. 代码接口

`waveqa.datasets.build_anesthesia_diagnosis_sample` 接收同步波形数组、可选数值趋势和检索到的
`KnowledgeReference`。传入 `diagnosis=None` 时生成 `annotation_status=unlabeled` 的候选样本。

Qwen 推理继续使用现有服务器接口：

```powershell
waveqa infer --manifest artifacts/anesthesia_candidates.jsonl `
  --output artifacts/anesthesia_predictions.jsonl `
  --backend openai --base-url http://server:8000/v1 --model qwen-vl
waveqa promote-annotations --manifest artifacts/anesthesia_candidates.jsonl `
  --predictions artifacts/anesthesia_predictions.jsonl `
  --output artifacts/anesthesia_weak_labels.jsonl `
  --prompt-version anesthesia-diagnosis-v1
waveqa evaluate --manifest artifacts/anesthesia_weak_labels.jsonl `
  --predictions artifacts/anesthesia_predictions.jsonl
```
