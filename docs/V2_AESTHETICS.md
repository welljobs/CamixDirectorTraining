# V2 视觉偏好与逐镜审片

**默认关闭，只有本地离线审片，不替代主策略。** 解决两个问题：把一版节目中的构图、画面和切点风险定位到秒；有真实审核 A/B 后，学习同一段节目两个版本的相对视觉偏好。不要把分数解释为导演等级、镜头通过率或切换指令。

## 使用步骤

1. 正常重启空闲的 Studio。需要本地可用的 OpenCV 和已校验的 YuNet 文件 `data/perception_v2/active-speaker/yunet.onnx`，沿用[公共混音环境](V2_SHARED_MIX.md)。不需额外语音模型，不自动下载。只在已获授权的素材上运行；新增分支不保存人脸裁剪、原始关键点、声纹或身份库。数值测量和审片资料仍按项目权限管理。
2. 在 `/v2` 第 4 步填写相同区间的两版初始机位与切换，保存草稿后同步观看。推荐先让两版都拍到需要的内容，再选 A、B、平局或不确定，勾选比较依据并更新草稿。**不要把拍错人和构图不好混成同一个视觉标签**。比较人的身份是本地声明，并非资质核验。要做盲评，请另行隐藏版本来源、平衡顺序，保留不同导演的分歧。
3. 保存、审核、重建研究索引和冻结特征。只用不同原始事件和不同源视频组成训练、验证两组。进入 `/v2-model` 第 1 步创建只含这两组的语料，不要选封存测试。使用同一套特征配置，推荐同为 2 Hz。第 2c 步显式确认单次人脸与运动处理，训练 80 轮，输出 `aesthetic.pt`、`aesthetic-training.json`。这是单独的评分分支，不是策略 `best.pt`，也不替代第 4 步整段质量模型 `quality-best.pt`。
4. 第 3 步选择原 V2 策略、事件索引与缓存，填入评分权重并勾选单次授权，执行回放。未勾选不运行。可以和[空镜保护](V2_SCENE_GUARD.md)、[对话节奏](V2_INTERVIEW_RHYTHM.md)和[活动分支](V2_ACTIVITY.md)同时使用。每个采样点等原决策写入后才记录所选镜头，不改变授权、剪点、主画面或接管。可对比两次回放的 `trace_sha256`。
5. 打开 `replay-report.json` 的 `aesthetic` 查看摘要、前十个提示和测量覆盖；打开同目录 `shot-audit.csv` 按秒复核。该文件是审片记录，不是剪辑执行表。出现人工空段时保留空机位，整段分数为空。不要用模型意见自动生成新的人审标签。

## 学到了什么

- `reviewed_visual_research`：只收有明确理由且理由全部属于 `technical / aesthetics / continuity` 的已审核比较。A、B 用相对分数差的 logistic 排序损失；tie 约束两版等分；uncertain、不填原因、含覆盖/叙事/节奏/其他原因的比较跳过。每组都需要可区分的方向样本。每个事件等权，固定轮数，验证不参与更新。
- 两版共用一次解码、同一时间窗，按各自实际选中机位取值。相邻切点比较上一拍选中机位与当前拍新机位，不用旧机位的未来画面。22 维逐帧特征和 6 维切换特征按时间平均，学习带 L2 约束、无截距的线性相对分；系数可在报告检查。没有机位名、音频或文字标签输入。首帧不与片段外机位强造转场。每条限 1–512 个决策时点，漏采的插切、任一侧缺帧或两版特征相同不用于拟合。
- `weak_technical_only`：只训练边缘细节、暗区、亮区、亮度距中点和对比度五个量，其他系数必须为零。可用来做技术敏感性实验，不能说模型学过专业构图。审片提示由测量与显式规则产生，不是学习得出的导演意图。
- `synthetic_smoke_only`：仅人工生成的工程样例，禁止给实拍打分。训练视频不能作为本分支验证或测试回放。检查点绑定测量字段、代码、依赖和检测权重；禁止与旧质量模型或策略混用。不进入记录式影子、Core ML 策略导出或商用门槛。

## 如何解释审片表

- `event_in_s / event_out_s` 为事件局部秒，右端不含。按所选机位连续分段。不能把同一个镜头几十拍当成几十次独立证据。手工间隙不跨越计算连续性。存在漏测时 `mean_score` 仅统计有测量的拍，`complete_score` 不出分。
- 读取与特征缓存捕获时刻一致的 224 像素缩略帧，按视频尺寸排除补边。超过采样目标 250 ms 的旧帧或重复捕获不计；发现未来帧、时钟不符即终止。缩略图不适合做原片级对焦、闪烁和编码质量认证。
- `detail / shadow / highlight / contrast` 描述整体画面。亮或暗区域超过 40% 等情况提示复核，白墙、窗帘或舞台黑幕也会触发，**不是主体曝光判决**。`background_edges` 为脸框外边缘密度，包含身体和物件。`background_shift` 用脸框外光流的一致位移，低纹理无足够点时留空；镜头移动不一定是抖动。
- `face_ticks / face_size / center_x / eye_line / face_top` 为最大可见脸框的有效拍数、相对高度、横向位置、眼高、框顶留白。它不一定是说话者或演示者，框顶不等于发顶。`turn / look_room` 用五点几何估计横向朝向与留白；`mouth_change` 为相邻、位置和尺度相近时的嘴角相对距离变化，**不识别情绪、表情类别或人物身份**。`edge_crop / face_overlap` 提示边缘与脸框重叠，不是遮挡分割。完全遮挡、侧背身、无脸近物都可能缺测；空值不表示画面差。
- `light_delta / size_delta / eye_delta / similar_framing` 是入镜切点的亮度、脸框景别、眼高差和相近构图提示。缺任一侧脸框不比较几何，不能由类似构图判定跳切、越轴或叙事错误。`check_activity_visibility` 请人确认演示内容是否清楚；它来自既有活动切入事件，不是物体语义识别。

## CLI

在已授权本地工作区运行；所有输出使用**新的空目录**。

```bash
P=.venv/bin/python
D=runs/v2/visual-demo-01
"$P" -m camix_director.stages_v2 aesthetic-train --confirm-aesthetic \
  --corpus "$CORPUS" --epochs 80 --output "$D/head"
"$P" -m camix_director.stages_v2 replay --checkpoint "$POLICY" \
  --index "$INDEX" --cache-id "$CACHE" --output "$D/replay" \
  --aesthetic-checkpoint "$D/head/aesthetic.pt" --confirm-aesthetic
```

## AMI 画质压力测试复现

只用本地 AMI Meeting Corpus（AMI Consortium）的原有开发包，见[素材说明](../LICENSES_AND_DATA.md)。需要已有共享混音输入和 活动镜头备选粗剪时间线，实验不会写回原片或旧权重。故意退化的是内存中的灰度帧，不生成训练视频；同帧原图优于退化图只是实验假设，不是人审偏好。

```bash
P=.venv/bin/python
D=runs/v2/visual-weak-demo-01
I=runs/v2/shared_mix_20261217/inputs
R=runs/v2/activity_20261217/final
"$P" -m camix_director.ami_aesthetics_v2 --allow-weak --confirm-aesthetic \
  --inputs "$I" --output "$D/features" prepare
"$P" -m camix_director.ami_aesthetics_v2 --allow-weak --confirm-aesthetic \
  --inputs "$I" --output "$D/head" train --features "$D/features"
"$P" -m camix_director.ami_aesthetics_v2 --allow-weak --confirm-aesthetic \
  --inputs "$I" --output "$D/review" review --features "$D/features" \
  --checkpoint "$D/head/aesthetic.pt" --reference "$R"
```

应同时看 `technical_validation`、`detail_only` 和 `control`。前两项回答“能否识别人为退化”，第三项检查“脱离内容约束，只按画质选镜会丢掉什么”。它们都不是独立导演偏好证据。
