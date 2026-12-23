# V1 音视频模型训练指南

**基础工具 · V1** 使用原始 RGB 画面和 PCM 音频训练机位排序模型。V1 也可为 V2 提供冻结视觉编码器。使用事件索引和特征缓存训练导播主策略时，参阅 [V2 训练入门](docs/V2_FIRST_TRAINING.md)。

## 素材、标注与版本

1. 将授权视频和音轨放入工作区 `data/raw/`，进入 **审片与标注**，创建项目，填写原始场次 ID、划分、来源、片段起点和长度，并逐路指定媒体。每个片段 2～120 秒，起始 1 秒用于输入预热。同一录制的所有片段保留相同场次 ID 和划分。
2. 检查媒体覆盖，试听音轨并调整偏移。源时间等于 `start_seconds + session_time + offset`。MP4/H.264 和 WAV 可用于网页预览。对浏览器无法解码的源可生成短代理，训练仍读取原片。修改偏移后需重新核对代理。
3. 在播放头标注可接受、较差或不确定的候选。按 **P** 记录偏好，**U** 记录不确定，空格播放或暂停。用「记录实际切换」单独记录实际节目机位（PGM）。保持当前机位记为 KEEP。
4. 审核人核对对齐和偏好，保存审核修订。使用「将审核版本准备为训练数据」生成独立 `.npz`。偏移、PGM 或标签变化后需重新审核。无标签素材可用「仅准备未标注回放包」生成 `preview_only` 包，用于查看模型建议。
5. 在 **质量与版本** 检查源内容重复、跨划分泄漏和标注冲突。每个片段选择一个审核版本，再冻结数据。版本清单记录成员和用途，训练加载时按哈希核验。历史数据缺少修订证据时，质量报告会注明。

## 训练与恢复

在 **模型训练** 选择包含独立 train、validation 场次的数据和匹配配置。真实人审、AMI 弱监督、合成测试使用各自的来源标记。

| 方式 | 输入与恢复范围 |
| --- | --- |
| 从头训练 | 选择模型结构与媒体维度，按配置初始化权重 |
| 微调 | 加载结构匹配的 `best.pt`，重新初始化优化器，建立新训练计划 |
| 完整恢复 | 从兼容的 `last.pt` 恢复模型、优化器、调度器、AMP、随机状态、采样位置、指标和最佳权重 |

完整恢复以已保存的优化器更新边界为准。验证阶段中断时重做该轮验证，保留已完成的参数更新。训练与验证数据、模型、核心代码、设备及计划轮数等关键设置必须一致。仅有 `best.pt`、希望增加轮数或更换训练计划时使用微调。实验目录保存 `source_snapshot/`、配置、父检查点和环境信息。

压缩数据包按内容展开到 `.cache/sequences`，训练通过 mmap 按窗口读取。缓存默认保留至少 256 MiB 磁盘余量。单片段预处理预计展开超过 512 MiB 时，需缩短片段或降低采样规格。内存占用受批次、序列长度、模型和活跃映射影响。

CPU 为默认设备，MPS 路径使用 FP32，AMP FP16 需要可用的 CUDA 环境。资源栏显示进程 CPU、RSS 峰值、设备内存、学习率、吞吐和预计剩余时间。学习率调度支持固定值、Cosine 和 Plateau。跨实验比较验证损失时应使用相同的数据与标注版本。

## 命令行示例（macOS）

在项目根目录执行。AMI 试验需要先获取对应的授权数据，脚本将最近一次成功的训练目录写入 `runs/LATEST_AMI_RUN.txt`。[AMI 素材恢复](AMI_ORIGINALS_GUIDE.md)

```bash
bash download_ami.command
bash train_ami.command
bash export_coreml.command
```

自有素材可从 [素材清单模板](examples/session.template.json) 开始，填写来源、同步机位、偏移、场次和划分。用 `program-events.jsonl` 记录实际节目切换，用 `preferences.jsonl` 记录导演的相对偏好。准备各场次时指定不同的输出文件。下例假设工作区已有所列素材。

```bash
.venv/bin/python -m camix_director.prepare data/raw/session_a/session.json \
  --config examples/pilot-config.json --output data/custom/prepared/session_a.npz
# 以同一配置准备独立的验证场和测试场后执行训练
bash train_custom.command data/custom/prepared examples/pilot-config.json
```

成对偏好可以写成 `{"time_s":5.2,"preferred":"cam_b","rejected":["keep"]}`，前提是当时的 PGM 不是 B。连续分值如 `{"time_s":10.0,"scores":{"keep":0.2,"cam_b":0.8}}` 用于确定候选排序。未标注的候选保持缺失。原分辨率 AMI 的 224 像素训练包使用 [配套配置](examples/ami-originals-224-config.json)。改变分辨率或模型维度后应重新检查数据与权重兼容性。

数据质检、独立评估和 Core ML 导出示例如下，将 `runs/my_run` 替换为实际训练目录。评估命令使用含独立 test 场次的目录。

```bash
.venv/bin/python -m camix_director.inspect_data --data data/ami_pilot/prepared \
  --config examples/pilot-config.json --out reports/data-qa --allow-weak-supervision
.venv/bin/python -m camix_director.evaluate --checkpoint runs/my_run/best.pt \
  --data data/custom/prepared --output runs/my_run/evaluation
.venv/bin/python -m camix_director.export --checkpoint runs/my_run/best.pt \
  --output runs/my_run/coreml_fp32 --precision fp32 --parity-steps 12
```

## 评估与历史基准

`keep_value` 和 `take_value` 表示相对偏好，`switch_gain` 表示切换相对保持的差值。评估按原始事件合并片段，并报告完整模型、清空记忆、静音、抹除视觉及机位断开条件下的表现。模型单步耗时仅覆盖推理。输入时钟、状态重置和掩码定义见 [V1 模型接口](docs/MODEL_CONTRACT.md)。

V1 的早期 AMI 试验使用约 45 秒的两机位会议片段，以人工转写中的发言时间作为弱标签。初版在 ES2004a 上的 51.7% 与始终切换基线相同。调整 PCM 归一化及 KEEP/TAKE 训练权重后，使用 ES2003a 选轮，ES2004a 用于诊断，冻结检查点后以 ES2005a 评估。该组结果衡量会议发言跟随。复核原留出协议需要本地的 `reports/fresh-holdout-protocol.json` 与对应数据和检查点。

```bash
.venv/bin/python -m camix_director.evaluate \
  --checkpoint runs/ami_normalized_balanced_20261112/best.pt \
  --data data/ami_fresh_holdout/prepared \
  --output runs/ami_normalized_balanced_20261112/evaluation_fresh --allow-weak-supervision
```

研究候选检查核对同一模型的哈希、至少三个独立场次、真实审核证据、视觉与记忆消融及离线回放。通过后标记为 `offline_candidate`，商用评审仍需独立导演盲评和目标设备验证。
