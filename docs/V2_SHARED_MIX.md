# V2 公共混音 · 离线说话人跟随

这是与完整多模态、独立麦克风分开的**可训练研究分支**。适合机位固定、脸部清楚、希望跟随发言的访谈粗剪；不负责无人切播、跨视角认人、专家叙事或自动判断谁值得出镜。跟随发言人不一定是导演想要的画面。

## 先确定声音来源

- 已有一条对齐的公共节目音轨：在事件清单中只声明这条音频，其他机位不声明音轨。所有机位仍需正确的视频偏移量和延迟。
- 有多条音轨：所有不同内容的已声明音轨经时间对齐后，按样本等权平均成一条 16 kHz 单声道波形，再做特征提取。同一文件内容按 SHA-256 去重；同内容不同偏移拒绝处理。不要把现成混音和它的分轨一起声明。不同增益、相位和延迟会影响结果，需事先校正。
- 这不是将每人音量取平均，也不是从画面恢复多路独立麦克风。缺少任一已声明声源的完整窗口时，该时点没有有效混音。对所有机位发布同一套音量、起效时刻、截止时刻和有效标记。缓存与影子入口拒绝机位间不一致的声音信息。

## 安装与数据边界

在项目虚拟环境安装训练依赖和 `requirements-perception.txt`。可先只查看地址和 SHA-256。只有确认权重、输入素材、语音和人脸处理权限后才下载并运行。原有五组感知权重不在此命令的安装范围内。

```bash
.venv/bin/python scripts/fetch_perception.py --shared-mix --list
.venv/bin/python scripts/fetch_perception.py --shared-mix --download
.venv/bin/python scripts/fetch_perception.py --shared-mix
```

本地路径 `data/perception_v2/active-speaker`。同名旧文件校验失败会拒绝替换。代码与模型分别参见 [YuNet 许可](third-party/YuNet-LICENSE.txt)、[Light-ASD 许可](third-party/Light-ASD-LICENSE.txt)；推理实现改编自 Liao 等人的 Light-ASD，具体提交见源码与下载清单。保留许可通知，权重、训练数据及实际分发授权需另行核对。本地处理不代表天然取得商用授权。

本分支不生成转写，不保存人脸裁剪、独立话筒电平、身份向量或跨窗人物编号到增强缓存。原素材、基础缓存、既有其他分支不会因此被删除或匿名化。增强特征、轨迹表、源文件路径和审片记录仍应按敏感数据管理。

## 使用自己的项目

1. 正常重启已有 Studio 服务以加载新代码。在 V2 审片页完成活动、机位、时间、声源、授权和人工审核。先生成基础特征。未审核预览不能训练。
2. 进入 `/v2-model`，选一份**基础**特征，点“填入所选事件”。勾选“公共混音”，确认本地处理，再生成增强特征。选择此模式会禁用转写语言。CLI 等价命令如下，输出选新目录：
   ```bash
   .venv/bin/python -m camix_director.stages_v2 enrich --shared-mix \
     --index "$INDEX" --cache-id "$BASE_CACHE" --output "$NEW_RUN/feature-report.json"
   ```
3. 为同一特征版本、同一基础编码器的独立活动创建语料。使用 `shared_mix=true`、`perception=false`、`aligned_mics=false`，视觉维度为原始维度 + 6。弱监督候选为 32 + 6 维、4 个机位槽。不能用旧 1458 维权重直接恢复本分支。若要微调，先读取对应父模型的完整配置（包括 speaker_prior）。不要从别的实验手工复制先验。
4. 按 [策略训练参考](V2_TRAINING_REFERENCE.md) 训练和回放。按活动、人物和场地隔离数据。审核标签与弱标签是两条独立路径，人工审片集合不自动按人脸轨迹删除。回放中连续至少 2 秒缺少所选主画面人脸轨迹时提醒复核，并阻止研究门槛直接通过；这可能是遮挡、离席、物体近景、无音频或检测失败，不能等同于空镜。
5. 影子只回放已记录特征。导出仅策略步，不含解码、混音、人脸检测、轨迹关联、外部保护或控制台操作。所有结果不允许自动执行。

## 输入、决策和时间

每个决策时点按最慢音视频声明延迟向前取整到 25 Hz，使用之前 1 秒的 25 帧与同一段 PCM。双向 GRU 只在已完成的过去窗口内运行。前 1 秒不补未来内容。匿名检测轨迹允许一次短漏检，匹配冲突时中断。每个机位最多保留一组候选的近期、整窗声画分，近期、整窗视觉分，检测置信度和有效标记。检测到脸不表示一定是标签中的人。共用近 250 ms RMS 不是逐路信号。

策略学习跨机位选择与记忆，正常换机要求目标有有效人脸和声音，并通过证据强度与候选差距检查。当前主画面失效时优先考虑可用备机，无视频时请求人工介入。人工操作优先。设备和网络的实际处理延迟不包含在离线声明时钟里。

## 复现 AMI 弱标签诊断

需先按素材指南准备对应文件、4×60 秒包及历史可核实的 V1 编码器。以下示例仅允许 ES2006a、ES2007a 训练及 ES2008a 验证。输出必须为空；改名重跑，不清理原文件。

```bash
D=runs/v2/shared-mix-repro
P=.venv/bin/python
"$P" -m camix_director.ami_shared_v2 --allow-weak --output "$D/inputs" prepare \
  --encoder runs/ami_normalized_balanced_20261112/best.pt --seconds 16
"$P" -m camix_director.ami_shared_v2 --allow-weak --output "$D/policy" train \
  --inputs "$D/inputs" --epochs 15
"$P" -m camix_director.ami_shared_v2 --allow-weak --output "$D/review" review \
  --inputs "$D/inputs" --checkpoint "$D/policy/best.pt"
"$P" scripts/review_shared_mix.py --inputs "$D/inputs" --review "$D/review" --output "$D/audit"
```

默认只用训练集有目标人脸轨迹的标签估计四个分数的相对权重和计算监督损失；保留无轨迹的历史观察与原始标签。选择固定末轮，验证全量计分。对照训练可另开目录加 `--unfiltered-baseline`，使用旧固定先验和全部弱标签，两项因素同时变化，不能分离各自收益。

报告比较四种起播机位、直接取整窗声画最高分、保持、用视觉分替换声画分、关联音频延后 0.5 秒、关闭说话人组及逐步清除记忆。视觉替换保留原候选与公共音量，并非纯视觉另训；延迟对照只改变关联窗口，首时点历史不足置空。说话人组关闭会触发保持保护。单场重复起播不是独立测试。粗剪表为视频建议，保留原连续音频，出点不含，事件段各自独立。审片优先看主画面失去轨迹、发言人离席、短发言与快速回切，再决定是否改镜头。
