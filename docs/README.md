# 文档索引

## 安装与首次训练

| 文档 | 适用任务 |
| --- | --- |
| [项目 README](../README.md) | 项目范围、平台选择、启动命令 |
| [V2 训练入门](V2_FIRST_TRAINING.md) | 从双机位合成样例开始，完成真实素材导入、监督训练和回放 |
| [平台功能与术语](STUDIO_FIELD_GUIDE.md) | 查询按钮、标注字段、训练参数、指标和常见错误 |
| [本地训练台](../WEB_CONSOLE.md) · [Windows 安装](../WINDOWS.md) | 配置工作区、端口、设备环境和任务控制 |
| [AMI 素材恢复](../AMI_ORIGINALS_GUIDE.md) · [数据来源与许可](../LICENSES_AND_DATA.md) | 获取原片和预处理包，核对来源及使用条件 |

## V2 工作流

| 环节 | 技术文档 |
| --- | --- |
| 场次、时钟、标注与审核 | [事件协议、索引和冻结特征](V2_TRAINING_REFERENCE.md#场次与审核) |
| 主策略、偏好训练与蒸馏 | [模型输入、训练目标、恢复条件和独立评估](V2_TRAINING_REFERENCE.md) |
| 感知与离线粗剪 | [多模态特征](V2_OFFLINE_PILOT.md) · [公共混音与说话人跟随](V2_SHARED_MIX.md) |
| 访谈选镜 | [人物与活动](V2_ACTIVITY.md) · [空镜与应急全景](V2_SCENE_GUARD.md) · [对话节奏](V2_INTERVIEW_RHYTHM.md) |
| 审美与叙事 | [视觉偏好与逐镜审片](V2_AESTHETICS.md) · [访谈联合训练与连续性复核](V2_NARRATIVE.md) |
| 演练与纠正 | [部署演练与监看台](V2_MONITOR_GUIDE.md#创建与载入演练) · [导演纠正与策略对比](V2_MONITOR_GUIDE.md#导演纠正与独立对比) |

## V1 基线与参考资料

- [V1 训练与命令行](../STUDIO_GUIDE.md) · [输入输出与记忆接口](MODEL_CONTRACT.md)
- [初版 PyTorch 模型设计提案](PYTORCH_MEMORY_DIRECTOR_PROPOSAL.md)
- Windows 依赖来源快照：[PyTorch 安装来源](sources/windows-pytorch-install.json) · [可用 wheel 记录](sources/windows-wheel-availability.json)
