# V2 离线粗剪试点

目标是固定 2–4 机位访谈、会议的人工复核粗剪。**保留多轨和连续音轨，不接直播切换台。** 弱监督只表示某一时刻有人单独发言，不表示应该切过去。真实播出、导演审美、叙事和跨场景泛化必须单独验收。

## 1. 首次安装

在项目根目录的 Python 3.11 环境运行。基础版不需要新增依赖。测试环境使用 torch 2.7.0 和 torchvision 0.22.0。

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-perception.txt
.venv/bin/python scripts/fetch_perception.py --list
# 确认模型、数据来源和用途许可后，显式获取缺失文件
.venv/bin/python scripts/fetch_perception.py --download
.venv/bin/python scripts/fetch_perception.py
```

最后一条只核对 SHA-256。资源位于 `data/perception_v2/assets`，任何不匹配都会阻止加载，不替换已存在的权重，不在训练、网页或推理时下载。Hash 只验证版本，不等于获得商用或分发许可。SyncNet 网络实现的出处和许可在 `camix_director/syncnet_v2.py`。使用前分别核实模型代码、权重、来源数据和录制授权。

## 2. 网页与 CLI

已有训练进程结束后正常重启本地 Studio。不要为了升级强制中断正在运行的任务。

1. 在 `/v2` 确认源文件、音轨、时间偏移、人物与机位关系。只做回放可用预览索引。研究训练需要独立的 train、validation 原始事件，且有人审、可用授权和标注。不得将同一活动切开充作多场。原始人物、场地、导演与活动还需要在分组时人工隔离。
2. 对每场用相同的视觉编码器与权重生成基础特征。在 `/v2-model` 第 0 步选“基础”并填入，核对处理权限和语言，生成增强特征。原缓存不变。未审核的增强特征仍不能训练。CLI 等价命令如下，INDEX 和 HASH 为原索引与基础缓存 ID。生成结果使用新目录。
3. 只勾选同版本、同语言、同权重的增强特征，创建语料，配置会填入维度。旧 V2 权重和基础缓存仍可配套使用，不能跨特征空间直接接入。新权重需要重新训练。选择微调时先读取父模型配置。恢复仅适用于原计划、代码和数据不变的整轮边界。
4. 只有混音或不能核实麦克风映射时，请另选[公共混音跟随分支](V2_SHARED_MIX.md)，不与五组增强叠加。`aligned_mics` 默认关闭。只有每个机位确有对应的独立麦克风时才启用。用逐人报号、静音、换座和重新连接核对顺序。所有人共用一条混音、麦克风与人物不对应、一个人多机位时不要启用。独立耳麦策略的评估、回放、影子需逐次勾选确认，CLI 加 `--confirm-aligned-mics`。不同文件哈希不能证明物理接线正确。
5. 在独立场次运行评估，再做单事件回放。查看逐点切镜、与原时间线 ±0.5 秒的一对一匹配、快速回切、漏拍与信号异常。原时间线不一定是专家答案。生成纠正草稿，返回审片页选择草稿，可在播放头插入、替换或移除切点，支持本次编辑内 20 步撤销。保存新修订后再标注、审核；改切点本身不自动成为训练目标。
6. 只有可完整表示且没有无画面时点的学习策略回放才尝试生成 `rough-cut.csv`。按事件时间与源视频时间列出左闭右开片段，单位秒。仅是镜头表，不是合成成片或帧精确 EDL。保留连续音频，在剪辑工具核对源帧、同步、关键动作和声音。网页直接预览取决于浏览器解码能力，AVI 须用可解码的播放器另行审看。

```bash
.venv/bin/python -m camix_director.stages_v2 enrich --index INDEX --cache-id HASH \
  --language zh --output runs/v2/NEW/feature-report.json
```

## 3. 因果输入与缺失

- 每 2 秒发布一组历史窗。使用全部来源中最大的声明延迟再加 0.5 秒模拟处理预算。没有额外延迟时，第一组最早在 2.5 秒可读。这个预算不是实测速度。输入还需携带 `perception_end_s` 和 `perception_available_s`。未就绪、缺失或不可靠的组不写入特征；无组时两项时间为 -1。未来值、非法掩码、缺失组残留非零值拒绝。
- 基础视觉之后依次拼接 384 维语音文本、4 维口型与音轨同步、515 维动作与物体、512 维视频表征、6 维技术画质，最后附 5 个可用标记，总共增加 1426 维。模型为每组设置独立投影和门控。声画关联来自匿名人脸轨迹和 SyncNet 的同步距离、时移及相对分数，不输出身份或经过校准的“正在说话”概率。
- Whisper tiny 转写最近最多 6 秒的可用音轨等权混音，MiniLM 将文本转成共享向量。R3D-18 提取时间片段特征和动作分布，SSDLite 提供物体与框。亮度、对比度、暗亮比例、清晰度和帧差不是审美打分。多人、遮挡、侧脸、小物体及安静片段须分开评估。
- 明文转写、匿名人脸轨迹、物体记录仅保存在本地缓存 `.cache/v2/features/<id>/perception.jsonl` 或弱监督输出的 JSON 中。处理前确认权限，限制访问和留存；不提交到 Git。训练输入不读取这些记录里的原始文字、标签或未来事件。
- 训练仅按训练划分中无歧义的保持/切换计数给切换正例加权，平方根比例限制在 1–10。推理先判断是否切换，再排除无效与当前机位选目标，不用多个机位分摊后的概率与保持竞争。

## 4. AMI 研究路径

仅适用于已校验的 AMI 原分辨率源及 `prepared_224_4x60`。需提供有非重叠训练履历的本地 V1 视觉编码器。这里的示例权重来自本机历史训练，不随 Git 交付。每次换一个空输出目录。

```bash
PY=.venv/bin/python
ENC=runs/ami_normalized_balanced_20261112/best.pt
OUT=runs/v2/new-weak-trial
$PY -m camix_director.ami_pretrain_v2 --allow-weak --output "$OUT/inputs" prepare --encoder "$ENC" --seconds 16
$PY -m camix_director.ami_pretrain_v2 --allow-weak --output "$OUT/policy" train --inputs "$OUT/inputs" --epochs 25
$PY -m camix_director.ami_pretrain_v2 --allow-weak --output "$OUT/validation" prepare --encoder "$ENC" --seconds 60 --validation-only
$PY -m camix_director.ami_review_v2 --inputs "$OUT/validation" --checkpoint "$OUT/policy/best.pt" --output "$OUT/replay"
```

仅 ES2006a、ES2007a 训练，ES2008a 选轮与诊断。ES2009a 不用于这些命令。预训练权重始终标为 `weak_ami_only`。按 4 种起播机位重复并不增加独立样本量。镜头表按 clip 和 initial 各选一条路径，不能把四种开场拼起来。每段第 1 秒开始有决策，之前保持起播机位。后段承接前段记忆，并非独立测试。`mixed_audio` 将各路 RMS 设为相同，模拟失去独立声道差异，不是实际房间混音。

## 5. 安全与验收

`StreamingDirector.step` 只返回建议。逐人耳麦模型每步需传经外部核对的 `confirmed_mic_order` 机位 ID 列表。上游音轨重排必须重新验线，不能复制期望顺序当作物理检测。媒体超过 1 秒、时间倒退、音画偏差超过 0.5 秒会屏蔽对应通道。基础视觉特征连续完全相同 5 秒视作疑似冻结，也可能是正常静止镜头。现节目失效时允许指定有效 `backup_camera`。无画面或 `operator_override=True` 不提供选镜。显示建议前调用 `suggestion_current` 核对代次、节目状态、人工接管与到期时间，最长 0.5 秒；永远不授权 TAKE。Core ML 只含模型前向，不含这些保护或感知编码器。

**离线研究门槛**检查真实审核训练与独立测试、报告/轨迹身份、视觉/记忆/增强贡献、基线比较、逐点切镜 F1、事件覆盖、质量偏好、导出和记录式影子。三个独立事件、逐场切镜 F1 ≥ 0.5 等均为项目研究下限，不是商用标准。无证据则阻止晋级。

**试点放行另审**。先用有授权的同场多轨、实际 PGM、导演允许切点、禁止切换区间、关键事件和同源 A/B 做训练。将独立评审场次的算法来源随机隐藏，按活动比较人工原流程、平滑音量、V1 和 V2。记录每小时素材修正用时、严重误切、漏拍、每位主体召回、短回切与盲评偏好，提前约定可接受范围。若未节省修正时间、弱势人物明显退化或关键事件更差，保持人工流程。直播另需完整采集链路、目标硬件时延和温升、漂移、掉线、冻结、重连、接管和回滚演练，以及权重、材料与交付许可核查。任何本工具生成的报告均不能自行放行。
