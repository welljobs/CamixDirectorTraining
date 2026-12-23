# CamixDirectorTraining 文档导航

本目录属于独立的 PyTorch 训练项目，不是 Camix iOS App 的运行或真机测试报告。
仓库不附带视频、数据包、模型权重、设备日志或本地会话；这些文件由使用者在本机生成。

## 安装与日常使用

- [第一次训练教程](V2_FIRST_TRAINING.md) 从合成练习到导入真实录制、标注、训练和回放。
- [平台功能与术语速查](STUDIO_FIELD_GUIDE.md) 按网页入口查参数、权重、专项训练、指标和常见错误。
- [项目介绍与运行边界](../README.md)
- [Studio 0.3 完整工作流](../STUDIO_GUIDE.md)
- [本地网页训练台](../WEB_CONSOLE.md)
- [Windows 安装与限制](../WINDOWS.md)
- [AMI 原分辨率素材下载与准备](../AMI_ORIGINALS_GUIDE.md)
- [第三方来源与数据许可](../LICENSES_AND_DATA.md)

## V1 可复现研究基线

- [模型与流适配器契约](MODEL_CONTRACT.md)：输入输出、有限记忆、监督及导出边界。
- V1 仍是研究模型；能够训练和数值导出，不等于专业节目质量或真机性能已达标。

## V2 长事件与节目偏好

- [P6 导演纠正与独立对比](V2_DIRECTOR_FEEDBACK.md)：人工接管、A/B 复核、主策略微调和留出场次对比。
- [P5 本地部署演练与导播监看台](V2_REHEARSAL.md)：打包、流式模拟、故障演练和验收边界。

- [整体改造路线](DIRECTOR_V2_REDESIGN_PLAN.md)：目标、阶段、数据与验收思路。
- [P0/P1 基础工作流](V2_FOUNDATION_GUIDE.md)：事件协议、标注审核、冻结特征、完整事件基线。
- [V2 视觉偏好与逐镜审片](V2_AESTHETICS.md)：区分画质退化对照、视觉 A/B 学习和逐镜复核。
- [V2 人物移动与活动镜头](V2_ACTIVITY.md)：可训练的活动可见性排序、离座演示备选镜头与时长覆盖对照。
- [V2 访谈对话节奏](V2_INTERVIEW_RHYTHM.md)：短发言、竞争信号、回切抑制、头部动作复核及同条件对照。
- [V2 访谈空镜保护](V2_SCENE_GUARD.md)：区分转头和离席、指定安全全景和应急近景、人工接管及回放验证。
- [V2 公共混音跟随](V2_SHARED_MIX.md)：单轨/多轨混音、弱标签过滤、跟随对照和空镜风险复核。
- [V2 多模态与离线粗剪试点](V2_OFFLINE_PILOT.md)：安装、增强缓存、弱监督预训练、故障保护和试点验收。
- [P2–P6 可执行研究链路](V2_STAGES_GUIDE.md)：策略训练、多尺度记忆、偏好、蒸馏、评估、导出和记录式影子。
- 感知仍以本地冻结视觉特征和音频能量为主；强音视频语义、真实导演证据、实际流接入与端侧性能不因工程测试通过而自动成立。

## 历史设计与来源快照

- [最初的 PyTorch 记忆导播提案](PYTORCH_MEMORY_DIRECTOR_PROPOSAL.md)：2026-11-11 的历史设计，不是当前实现或配置的权威说明。
- [Windows PyTorch 安装来源快照](sources/windows-pytorch-install.json)
- [Windows wheel 可用性来源快照](sources/windows-wheel-availability.json)

## 结果应如何解读

运行后产生的 `runs/`、`reports/` 和 `.cache/` 不提交到源码仓库。合成冒烟与工程测试只证明对应路径可执行；专业能力仍需要独立原始事件、真实导演评审、因果边界以及目标设备的端到端验证。所有当前研究输出均未批准真实节目控制。
