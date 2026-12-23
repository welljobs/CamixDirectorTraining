# V2 人物移动与活动镜头分支（离线实验）

用于**固定机位访谈**：有人离开原座位，在另一机位背景演示或与嘉宾互动，按座位跟随发言人不再可靠。该分支独立训练，不重写已有 V2 导播策略、V1 编码器或原片。只产生可选的另一版粗剪，不连接切换台、影子或自动执行。它不做身份确认、白板文字识别、情绪识别或通用动作分类。

## 操作顺序

1. 准备已授权的机位视频和本地人体检测权重，沿用[访谈空镜保护](V2_SCENE_GUARD.md)与[公共混音](V2_SHARED_MIX.md)环境。对人体、衣物色彩和短时动作分析确认权限。标准使用频率 2 Hz。
2. 在 V2 审片页标注同一类事件，例如“演示者与操作过程可见”。开始/结束使用左闭右开区间，勾选所有可用的机位，不要求唯一正确答案。可见机位留空且重要度大于零，表示明确没有机位拍到目标；没有事件行或重要度为零的时点不参与训练。主动补充无演示时段、仅路过、他人站立、空座等负例。不要混入含义无关的标签：分支不理解自由文本。
3. 审核并生成研究索引和对应公共混音缓存。用不同活动准备训练、验证集，在第 1 步只选两种划分，不加封存测试集。不允许同一活动的多次改剪重复加权。不能把自动预览当人审标签。
4. 正常重启空闲 Studio，在 `/v2-model` 第 2b 步，选择语料、确认本地处理权限，启动独立训练。输出 `activity.pt` 和 `activity-training.json`。这不是主模型的 `best.pt`，不能互换。已有语料如果缺少活动负例，需补标，不能以无标注部分代替。
5. 回放先仅启用空镜保护和[对话节奏](V2_INTERVIEW_RHYTHM.md)作为对照。再选择同一组策略/事件，填活动权重、明确允许用于演示镜头的机位 ID，勾选本次备选粗剪授权，实验概率门槛为 0。应急近景、全景和活动机位各自独立授权。仅填写路径不会自行启用。原事件、原轨迹和原始标签不被修改。
6. 比较两份 `replay-report.json` 的 `event_duration`、切镜、快速回切、无建议时点及人物覆盖。时间覆盖按标注事件重要度对决策点加权，信号丢失或未建议也计入分母，空目标集合不参与正事件时长计算；`by_event` 保留每个事件的采样数、可用数、命中数和首次命中的延迟。旧的“至少命中一次”仍单列。检查 `value-trace.jsonl` 的 `pre_activity_camera`、`pre_activity_reason`、`activity_scores`、`activity_candidate`、`activity_link` 与 `activity_review_cut`，逐次审查备选镜头。纠正草稿需重新审核，不拿模型输出给自己当答案。

## 训练和决策边界

- 取与缓存时间对齐的 SSDLite 人体、常见物件得分和运动变化。单机位用相邻检测框重叠追踪第二个人。跨机位关联使用空位、额外人体出现及短时衣物颜色一致性；最多保留 10 秒的历史衣物色彩参考，丢路或间隔过长则重置。不保存截图、人脸、身体裁剪或色彩图谱。
- `vacancy_context` 只说明观察到别处空位及此处多出一人；`possible_transfer` 还需近期原机位样本和较强衣色一致性，但仍非身份；多个空位或多个目标返回 `ambiguous`。画面从空座起播时不能凭机位编号猜人。衣色、构图、背景和光线变化会造成误判。
- 每路 14 个观测量，拼接因果指数平滑历史及其余有效机位的对称汇总。权重在机位间共享，不输入机位名、转录、固定座位标签、剪辑结果或未来帧。两层网络联合学习可见性二分类和多目标相对排序；按重要度加权，多个同权可见机位同时为正样本，目标全部不可用的正事件不当负例。
- 审核语料分支按固定轮数训练，验证数据只计分。不能把合成模型用于实拍，不能用参与训练的视频做验证回放。研究分数不是校准置信度，不用于商用验收。
- 仅允许在已确认有人、当前建议保持、原主画面持有超过 3 秒且满足动态时长、没有明确发言证据或多人竞争时提出备选切镜。最高分需至少 0.65，领先至少 0.15，并在不同视频帧上连续保持约 1 秒。切入当帧还要有第二个人体，不能凭历史高分切到已经走空的机位。未授权最高机位不会换成次优机位。若备选镜头确实上了模拟主画面，第二个人物持续消失约 1.5 秒后，可返回原来已授权、当前有人且存在轨迹的机位。希望自动生成返回候选时，须明确把允许返回的原机位也加入活动机位列表；未授权或超过 4 秒仍无法返回，只提示复核，不事后补切。接管、空镜故障处理、节奏拦截和已提出的发言人切换优先。
- 限制：重复解码和检测有离线计算开销；该分支未随策略步导出至 Core ML。对重复服装、多人穿行、移动摄像机、商品特写、空讲台等没有可靠的独立验收。

## CLI

以下示例仅在已获授权后运行，变量指向同一环境下的已审核公共混音索引和权重。所有输出选择新目录。

```bash
P=.venv/bin/python
D=runs/v2/activity-demo-01
"$P" -m camix_director.stages_v2 activity-train --confirm-activity \
  --corpus "$CORPUS" --epochs 80 --output "$D/head"
"$P" -m camix_director.stages_v2 replay --scene-guard --rhythm \
  --index "$INDEX" --cache-id "$CACHE" --checkpoint "$POLICY" \
  --activity-checkpoint "$D/head/activity.pt" --activity-camera "$DEMO_CAMERA" \
  --output "$D/alternative"
```

可重复传入 `--activity-camera`。没有授权时省略活动权重和活动机位两类参数，回放仅原节奏策略。影子包不包含本分支的身体观测。

## AMI 开发实验复现

使用本地 AMI Meeting Corpus（AMI Consortium）原有视频和转录。许可边界见[来源说明](../LICENSES_AND_DATA.md)。动作窗口是对抽帧的开发标记，不是 AMI 的官方动作标注，也不是人工导演背书。开发验证已参与问题定位，不能解释为盲测。研究入口与正式审核训练隔离，未读取封存测试视频。先完成此前公共混音、空镜与节奏实验。

```bash
P=.venv/bin/python
M=runs/v2/shared_mix_20261217
S=runs/v2/scene_guard_20261217
R=runs/v2/rhythm_20261217
D=runs/v2/activity-reproduction-01
"$P" -m camix_director.ami_action_v2 --allow-weak --inputs "$M/inputs" --output "$D/features" prepare
"$P" -m camix_director.ami_action_v2 --allow-weak --inputs "$M/inputs" --output "$D/weak-head" \
  train --features "$D/features"
"$P" -m camix_director.ami_action_v2 --allow-weak --inputs "$M/inputs" --output "$D/matched" \
  review --features "$D/features" --scenes "$S/observations" --motion "$R/motion" \
  --policy "$M/tracked-policy/best.pt" --head "$D/weak-head/activity.pt" --reference "$R/matched"
```

四组回放都按各自建议更新主画面。基线要求与对话节奏基线逐时点一致。第二组直接使用第二人体检测得分；第三组在同一学习模型推断时移除其他机位的汇总及跨机位特征，并非重新训练；第四组使用完整活动模型。所有活动组共用安全约束和模拟机位授权。比较覆盖变化、误触发、发言人损失、快速回切和即时低证据时长，不能仅选最有利的一项。
