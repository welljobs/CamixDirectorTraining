# V2 访谈空镜与离席保护

这是[公共混音跟随策略](V2_SHARED_MIX.md)的可选外部保护。针对固定机位、以人物为主的访谈，**不适用于应当长时间拍摄商品、白板、舞台空景或幻灯片的镜头**。不改变模型权重和特征维度，不允许执行切播。不是人员身份识别、真实直播或安全认证。

## 如何开启

1. 确认对本次活动的素材、人体和人脸有处理权限。在原训练环境安装感知依赖。已有公共混音特征时，仅需以下两个检测权重。先列出固定来源和摘要，确认许可后才使用下载命令：
   ```bash
   .venv/bin/python scripts/fetch_perception.py --scene-guard --list
   .venv/bin/python scripts/fetch_perception.py --scene-guard --download
   .venv/bin/python scripts/fetch_perception.py --scene-guard
   ```
   复用本地 SSDLite 和 YuNet，不获取其他语义或时序权重。只用本地视频帧；记录检测分数、时间、图像可用状态和机位 ID，不另存人脸图、身份或新音视频。
2. 在无任务时正常重启训练台，进入 `/v2-model`。第 0 步填入公共混音特征对应的索引和缓存，选匹配的公共混音策略。每秒至少决策 1 次，建议 2 次。第 3 步勾选“访谈空镜保护”。
3. **安全全景**：填操作员确认的全景机位 ID，不是序号或屏幕位置。**应急近景**：可选，按允许的优先级填写机位 ID，用英文逗号分隔。该列表只授权在失去有效画面时临时使用，不能保证这些人正在发言。不要把未授权的观众、现场监视器或私密画面作为应急镜头。所有备机都必须在该事件机位列表内、占用模型机位槽。系统不会自动创造第五路全景。
4. 两栏可都留空。此时仍可正常跟随已验证的新发言人，但不会因失去画面随意挑一个人。在无法给出安全建议时返回人工介入，建议为空且不再有效。操作员接管优先。回放里出现未解决区间时，不给出完整粗剪表和自动纠正轨迹。
5. 确认本次处理授权后运行回放。第 5 步生成记录包时也需勾选空镜保护。包中只有观测、没有备机授权；运行影子需重新指定并确认。相机重连、换映射或换事件必须新建记录与保护实例。标准包和带保护的包不能混用。记录影子不连接切换台。

## 判定规则

- 先执行既有视频健康与时钟检查。只读与原策略同机位、同采集帧、同发布时间的画面；拒绝未来、缺路、越界或与原缓存错位的观测。连续证据按采集帧计时，不靠同一帧反复上报累积。
- 人体分至少 0.60 或脸部分至少 0.80，并稳定至少 0.5 秒、至少两帧，才允许切入。转头、侧脸和短时遮挡不能仅因丢失说话人轨迹就断言空镜。
- 人体分低于 0.20、脸部分低于 0.50 且没有有效说话轨迹，持续至少 1.5 秒、至少三帧，标记疑似无人；此前稳定见人则记作疑似离席。门槛是项目试验值，不是经跨场景校准的概率。黑白屏、极低细节或不可用视频会立即进入保护。离席后须重新稳定见人才恢复可用。
- 当前机位失效时优先考虑已确认有人、信号健康的指定全景；其次为已经通过模型和说话人检查的正常换机；再按顺序考虑同时有人体和脸部证据的已授权应急近景。都不满足就请求人工处理。非故障时，刚切入的备机至少保持 2 秒。人工介入、备机故障和无视频优先于保持限制。
- 保护层只追加验证或改写建议，真实节目画面由调用方提供。记录包保留原模型意见、保护前后机位及原因。原始动作分数不是应急处理的置信度。回放将有视频但拒绝推荐的已标注时点算作机位未命中；切镜 F1 分开列出未参与判断的时点。

## 命令行

以下变量指同一活动的已审核索引、公共混音缓存和匹配策略。输出请选择未占用路径，示例机位名必须换为本次审核通过的 ID。没有真实全景时省略 `--safe-wide`，没批准应急近景则省略 `--cover-camera`。可重复提供后者。命令行的 `--scene-guard` 表示已确认可进行本地处理。

```bash
P=.venv/bin/python
D=runs/v2/guard-demo
"$P" -m camix_director.stages_v2 replay --index "$INDEX" --cache-id "$CACHE" \
  --checkpoint "$POLICY" --scene-guard --safe-wide room --cover-camera host --output "$D/replay"
"$P" -m camix_director.stages_v2 packets --index "$INDEX" --cache-id "$CACHE" --scene-guard \
  --output data/v2_packets/guard-demo.jsonl --report "$D/packets-report.json"
"$P" -m camix_director.stages_v2 shadow --packets data/v2_packets/guard-demo.jsonl \
  --checkpoint "$POLICY" --scene-guard --safe-wide room --cover-camera host --output "$D/shadow"
```

标准独立评估、同条件基线、模型导出与训练不自动包含本保护层。门槛拒绝混用启用不同保护的证据。本次不把原始视频解码、人体检测、人脸检测或保护逻辑计入 Core ML 策略步的速度。

## 复现四近景验证

实验使用公共混音说话人跟随基线的共享波形特征与冻结策略。只对 ES2008a 验证素材产生场景观测，未录制全景。用四种起播机位对比不保护、无授权备机、模拟按 A/B/C/D 顺序授权应急近景。重复起播不是新增活动，预览镜头表只用于人工审片。

```bash
D=runs/v2/scene-repro
M=runs/v2/shared_mix_20261217
P=.venv/bin/python
"$P" -m camix_director.ami_scene_v2 --allow-weak --inputs "$M/inputs" --output "$D/obs" prepare
"$P" -m camix_director.ami_scene_v2 --allow-weak --inputs "$M/inputs" --output "$D/check" review \
  --scenes "$D/obs" --checkpoint "$M/tracked-policy/best.pt"
```

`timeline.csv` 记录每个时点原建议、保护后建议及假定无人响应时保留的主画面。疑似空镜时长是检测器代理指标，须结合原片和未延时的低证据时长复核。不能用同一检测器确认“零空镜”。自动生成的时点不替代导演审核。
