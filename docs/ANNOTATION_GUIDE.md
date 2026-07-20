# 标注规范

## 通用原则

每条样本必须有 `patient_id`、`study_id`、模态、源文件、时间窗、标签来源、标签等级和许可。
标签等级分为 gold（双人复核并裁决）、silver（由可靠结构化源自动对齐）、weak（规则或模型
生成）。公开 test 只发布输入和 schema；gold 答案单独保管。

无法从输入确认的字段必须为 `null`/空列表并给出 `abstain_reason`，不能按临床常识补全。
当前麻醉诊断 track 使用指南/说明书增强的 Qwen-VL 自动标注，所有模型生成的诊断与治疗字段
统一标记为 `weak`，不声明为临床 gold。病例后续实际发生的操作不能自动视为正确治疗建议。

## 麻醉事件诊断

诊断任务以 `T0=0` 为临床判断时点。输入图片只能包含 T0 及以前的信息；所有证据时间段必须
结束于 0 秒或更早。主诊断优先描述可观察的围术期事件/综合征，病因、鉴别、紧急度和处理建议
分字段标注。

- `observable_findings` 和 `evidence` 必须能在输入图片中直接核对；
- 数值阈值事件可自动对齐为 silver，但波形形态不能从单个 numeric 值反推；
- `likely_causes`、`urgency` 和 `recommended_actions` 由 Qwen 根据图片和检索条款生成，并标记为 `weak`；
- T0 后实际干预、反应和结局只写入 `outcome_audit`，不进入模型输入或输出真值；
- 每个字段的来源等级写入 `provenance.field_label_tiers`。
- 每次自动标注保存模型、prompt 版本、指南/说明书片段 ID、文档版本和 hash。

详细样本定义和首版词表见 `ANESTHESIA_DIAGNOSIS_BENCHMARK.md`。

## 参数提取

逐字段标注 `name`、`value`、`unit`、`alarm_low`、`alarm_high`、`status` 和 bbox。

- value 必须是画面当前显示值；趋势统计值与当前值分开建任务；
- unit 以屏幕可见文本为准，同时保留标准化单位；
- alarm limit 只有可见时标注；设备默认阈值或病区规则不能代填；
- status 使用受控词表，例如 normal、alarming、lead-off、sensor-off、zeroing、paused、
  silenced、invalid、unknown；
- bbox 包围字段的完整视觉证据，坐标统一为 normalized xyxy。

## 波形理解

每个窗口记录原采样率、通道、单位、增益、滤波、起止时间和缺失掩码。标签分为：

- morphology：形态特征；
- rhythm/event：节律或临床事件；
- quality/artifact：运动、冲洗、阻尼、导联脱落、饱和、基线漂移等；
- insufficient evidence：窗口长度、质量或通道不足。

标签必须带 onset/offset。自动算法标签只能作为 silver/weak，gold test 需要对应领域专家复核。
ABP、Pleth 与 EtCO2 的形态词表需由麻醉/重症专家预注册；不要从单个 numeric 值反推形态。

## 视觉定位

- 屏幕使用 bbox；胸片病变优先 bbox/segmentation；TEE 动态结构可使用 keypoint、mask 和时间段；
- 一个标签有多个不连续区域时分别标注；
- 标注可见证据，而不是推测的病因；
- 每 50 条插入重复样本计算一致性，低于预设 IoU/类别一致性门槛时返工。

## 视觉描述

输出拆为 `findings`、`impression` 和 `evidence_regions`。findings 使用可审核的原子陈述，
每条尽量对应证据区域；impression 可以综合，但不得加入画面外信息。胸片、ECG 与 TEE 使用
各自独立词表和专家组，不共享含糊的“abnormal”标签。

## QA 流程

1. 标注员 A/B 独立标注；
2. 自动检查单位、坐标、数值范围和时间边界；
3. 不一致样本由专家 C 裁决；
4. 冻结 gold test 后计算 hash，不再用于 prompt 调试；
5. 所有修订保留版本、人员、原因和时间戳。
