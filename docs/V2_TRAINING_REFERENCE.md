# V2 数据、策略训练与评估参考

本手册描述网页与命令行共用的数据协议、模型接口和评估方法。首次操作可使用 [双机位训练教程](V2_FIRST_TRAINING.md)。部署包和人工版本的操作见 [演练与导演纠正](V2_MONITOR_GUIDE.md)。

## 场次与审核

在「事件与审片」导入工作区 `data/` 下的媒体清单。一个原始场次包含同步机位、音轨、起播机位、实际切换记录、训练划分和来源授权。V1 清单导入媒体及 PGM，V2 镜头标注和审核按事件修订保存。

| 标注 | 记录内容 | 用途 |
| --- | --- | --- |
| 镜头区间 | 合适机位集合、可接受切点区间、可选当前 PGM 条件与意图 | 监督保持、切换与选镜 |
| 关键事件 | 内容、时间、可见机位、重要性 | 学习可见性和评估事件覆盖 |
| 片段 A/B | 同一段素材上的两条剪辑时间线、偏好、理由与比较人 | 偏好训练与离线质量评估 |

保存修订后核对源文件、对齐和标签，审核仅对该版本有效。预览索引支持未审核场次，训练使用已审核的研究样本索引。身份、时钟或标注变更后重新审核，按新修订建立索引、提取缓存。

## 索引与特征

基础特征提取器在 CPU 上以冻结权重运行。视觉输入可选择 `v1_visual` 或 `mobilenet_v3_small`，后者需要与 torchvision 版本兼容的本地权重，输出 576 维池化特征。每个机位还记录过去 250 ms 的 16 kHz 音频 RMS、覆盖率、内容时间和可用时间。公共混音与完整多模态模式各自生成配套缓存。[增强特征与处理权限](V2_OFFLINE_PILOT.md) · [公共混音](V2_SHARED_MIX.md)

| 路径 | 内容 |
| --- | --- |
| `data/v2/projects/<id>/rev-000001.json` | 修订内容、媒体身份和审核记录 |
| `runs/v2/<任务>/index.json` | 修订、采样时钟和分块索引 |
| `.cache/v2/features/<cache_id>/` | 按内容身份保存的特征分块 |
| `runs/v2/<任务>/feature-report.json` | 缓存 ID、编码器和输入覆盖率 |

严格实时模式只使用决策时刻已到达的内容。固定延迟模式可在声明的延迟预算内观察后续内容，两种模式应分别评估。教师 PGM 取决策前状态，闭环回放则沿自身选镜更新 PGM 和持镜时长。`EventFeatureSequences` 按事件顺序分块提供观测、目标和状态，支持 `DataLoader(dataset, batch_size=None, num_workers=0)`。

## 语料与划分

`corpus_v2.py` 的清单格式是 `camix_feature_corpus_v2`，每个成员引用一个索引与一个 cache_id。样例：

```json
{"format":"camix_feature_corpus_v2","name":"my-reviewed-corpus","entries":[
  {"index":"runs/v2/EVENT_JOB/index.json","cache_id":"EXACT_64_HEX_CACHE_ID"}
]}
```

模型必须匹配相同编码器权重、提取/预处理代码、环境及特征维度的 feature-space 身份。只看维度相同不足以复用策略。语料校验拒绝同一原始事件或相同源内容跨划分、重复成员与混用特征空间。同一源内容换成不同事件 ID，即使同划分也不能充当独立事件证据。

同一原始训练事件可加入不同已审核的纠正轨迹，但必须同源、同划分、有不同且可追溯的 replay 来源；不能用同一 PGM 的冲突标签版本充数。验证/测试不允许重复原始事件抬高样本数。父模型/教师曾训练过的事件不能再当独立验证事件；测试与所有训练/模型选择历史核对。

测试指标以原始事件为独立单位；不足三个事件不生成跨事件 bootstrap 区间，三个也不是充分统计/专业证据。冻结编码器预训练数据是否碰过评估素材还需要额外审计，项目不能仅凭权重哈希证明。

## 模型与输入

`model_v2.py` 的 `FeatureDirector` 使用：

- 视觉特征投影、音频对数能量、缺失掩码、媒体年龄、实际 PGM 和保持时长；
- 同时刻共享跨机位注意力，无固定机位编号类别；
- 三组显式有限记忆：每步更新的短记忆、实际已提交切换才更新的镜头记忆、按声明时间间隔更新的慢摘要；
- 切换 logit、共享候选机位 logit、意图分布、事件可见性辅助头；
- KEEP 与非当前机位 CUT 的合法动作分布，当前机位 CUT 与 KEEP 不重复。

`style.name/notes` 仅保存为元数据，程序不声称理解自由文本。可选 `pace`、`reaction_bias`、`detail_bias`（各 -1～1）通过三维条件投影进入策略，不是按场景写切播阈值。没有相应条件覆盖的数据就不能声称风格控制有效；流运行时改变风格需显式新 generation。

缺失/不确定标签不变成 KEEP。可接受切换区间不是“每一帧必须切”：区间外的非当前候选不会被强制当当前目标，也不自动发明 KEEP。多个可接受动作使用集合概率质量；切换辅助仅在保持/切换判断不歧义时启用。没有意图或事件标注，对应辅助损失不启用。

模型输入只取观察与请求条件。事件文本、偏好标签、审核姓名、未来镜头不进入策略。教师 PGM 使用决策前状态，同一时刻的示范切换不能提前成为输入。

## 训练与恢复

| 目标 | 训练依据 |
| --- | --- |
| `supervised` | 可接受动作集合，以及有标注的切换、意图和可见性目标 |
| `preference` | 已审核的片段 A/B 与冻结参考模型 |
| `director` | 导演纠正轨迹与基准轨迹的分歧，各场独立汇总 |
| `distill` | 同一时刻可用的因果观察，教师与学生各自维护记忆 |

默认设备为 CPU，可选择实际可用的 MPS 或 CUDA。训练在同一事件内连续读取分块，保留数值记忆并在块间截断梯度。

`best.pt` 保存验证最优的主策略。恢复原计划时使用 `last.pt`，其中含最后已提交整轮的模型、优化器、随机状态及实验身份。中断轮次重新计算。更换语料、模型结构、代码、教师、设备或训练计划时，应检查兼容性并创建新的微调实验。输出还包括 `training-report.json`、`run-manifest.json` 和源码快照。

## 偏好与离线质量

每个 A/B 路径分别重建决策前 PGM、保持时长和记忆，不能套用共同专家 PGM。前缀只读历史；有界片段内保留梯度。策略偏好片段最多 128 个决策步，质量模型片段最多 512 步；不能把一个长片段的偏好随意拆成多个伪标签。

质量模型使用整段被选画面、同时刻候选池化特征、声音、切换与时长、已知风格条件做离线 GRU 评分，不读事件/胜负标签作为输入。平局保留，不确定不训练。它可以看到完整比较片段，所以不能直接作为实时策略特征或非因果教师。

`corrections_v2.py` 校验索引、源版本、回放报告和逐时刻轨迹哈希、PGM 连续性、可用机位与切换列表后创建草稿。模型路径标为 `offline_policy`，不冒充真实导演记录。旧相对标签、A/B 和审核被清除；事件事实仅保留供重审。没有新动作/有效片段标注，不能把该纠正草稿提升成策略训练成员。

## 评估与部署接口

独立测试按原始场次统计可接受机位命中、漏切、快速回切和事件覆盖。对照保持、瞬时音量和平滑音量基线，再逐项屏蔽视觉、音频或记忆。比较各策略时保持机位、输入时钟和最短持镜条件一致。不同起播机位及相邻时点仍属于同一场次。

策略步可导出为 TorchScript 或在 Mac 上导出 Core ML。部署端须匹配特征空间、时钟和机位映射，并反馈实际 PGM。记录式影子从本地特征包读取观测，报告策略步时延。采集、解码、特征提取和设备温升须另行测量。[模型包、模拟故障与计时](V2_MONITOR_GUIDE.md)

## 命令行示例

以下命令从项目根目录运行，占位符替换为实际路径、修订号和哈希。为每次实验指定新的输出目录。

### 导入、索引与基础特征

```bash
.venv/bin/python -m camix_director.v2 --workspace . status

# 显式导入媒体与 PGM，不导入 V1 标签与审核。
.venv/bin/python -m camix_director.v2 --workspace . import-v1 \
  --manifest data/your-event/session.json

# 如无素材，可独立生成合成流程样例；不会做人审。
.venv/bin/python -m camix_director.v2 --workspace . demo \
  --output data/v2_demo_manual --accept-synthetic

# 基于一个已保存修订创建预览索引；输出不得已存在。
.venv/bin/python -m camix_director.v2 --workspace . index \
  --project PROJECT_ID --revision 2 --output runs/v2/manual/index.json \
  --decision-hz 2 --chunk-steps 64 --purpose preview

.venv/bin/python -m camix_director.v2 --workspace . extract \
  --index runs/v2/manual/index.json --encoder v1_visual \
  --weights runs/your-run/best.pt --weights-sha256 EXACT_SHA256 \
  --output runs/v2/manual/feature-report.json

.venv/bin/python -m camix_director.v2 --workspace . replay \
  --index runs/v2/manual/index.json --cache-id CACHE_ID \
  --policy audio_rms --min-hold-s 2 --output runs/v2/manual/replay
```

示例中的 `--purpose preview` 用于基线回放。训练时对已审核修订使用 `--purpose training`。

### 主策略、评估与导出

```bash
# MEMBERS.json 是索引/cache_id 数组或含 entries 的对象。
.venv/bin/python -m camix_director.stages_v2 --workspace . corpus \
  --entries data/MEMBERS.json --output runs/v2/MY_CORPUS/corpus.json

.venv/bin/python -m camix_director.stages_v2 --workspace . train \
  --corpus runs/v2/MY_CORPUS/corpus.json --config data/POLICY_CONFIG.json \
  --output runs/v2/MY_SFT --mode supervised --epochs 10

.venv/bin/python -m camix_director.stages_v2 --workspace . train \
  --corpus runs/v2/MY_CORPUS/corpus.json --output runs/v2/MY_PREF \
  --mode preference --teacher-checkpoint runs/v2/MY_SFT/best.pt --epochs 5

.venv/bin/python -m camix_director.stages_v2 --workspace . train \
  --corpus runs/v2/MY_CORPUS/corpus.json --config data/SMALL_STUDENT_CONFIG.json \
  --output runs/v2/MY_STUDENT --mode distill \
  --teacher-checkpoint runs/v2/MY_PREF/best.pt --epochs 5

.venv/bin/python -m camix_director.stages_v2 --workspace . evaluate \
  --checkpoint runs/v2/MY_STUDENT/best.pt --corpus runs/v2/MY_CORPUS/corpus.json \
  --output runs/v2/MY_EVALUATION --split test

.venv/bin/python -m camix_director.stages_v2 --workspace . quality-train \
  --corpus runs/v2/MY_CORPUS/corpus.json --output runs/v2/MY_QUALITY

.venv/bin/python -m camix_director.stages_v2 --workspace . export \
  --checkpoint runs/v2/MY_STUDENT/best.pt --output runs/v2/MY_EXPORT --coreml
```

合成流程必须显式加 `--allow-synthetic`。CLI 的 `--help` 列出 replay、correct、quality-evaluate、packets、shadow、gate 和 smoke；网页提供同样入口。教师/学生机位槽上限需一致，学生可减少隐藏宽度/层数/记忆。

## 验证范围

研究候选检查同一权重的独立审核事件、消融、回放、策略步数值对齐和影子报告。历史合成工作区 `runs/v2/20261113_123638_2528fcd4/` 完成了监督训练、偏好、蒸馏、质量评估及导出。该样例在 Mac CPU 上的 12 步 FP32 对齐最大绝对差约为 6.26 × 10⁻⁷，研究门槛为 `blocked`。历史协议和报告保存在本地 `reports/v2-foundation/` 和 `reports/v2-stages/`。

跨节目验证应独立划分人物、场地、设备和原始录制，分别报告场景覆盖、导演偏好分歧、故障降级和保护触发率。AMI 发言时间用于弱监督诊断。正式审评还需独立导演盲评、概率校准、目标设备端到端测量，以及实际影子运行中的接管与回滚记录。
