# CamixDirectorTraining

CamixDirectorTraining 是基于 PyTorch 的多机位自动导播训练平台。V2 主策略根据同步的画面、声音、当前节目机位和切镜历史，决定保持镜头或切换机位。平台覆盖素材标注、策略训练、独立场次评估和本地导播演练。

**训练 V2 主策略，从「导播工作流 · V2 → 策略训练」进入。** V1 用于原始音视频基线实验，其视觉编码器可供 V2 提取基础特征。平台运行于本机，监看台操作仅作用于模拟节目。当前模型的生产批准状态为 `production_approved=false`。

## 快速开始

在项目根目录执行下列命令。推荐使用 Python 3.11，Windows 使用 x64 版本。

| 平台 | 首次安装 | 启动训练台 |
| --- | --- | --- |
| macOS | `bash setup.command` | `bash start_web.command` |
| Windows | `setup_windows.bat` | `start_web_windows.bat` |

在启动器打开的授权标签页中操作。首页 **配置训练** 进入 V2，**任务中心** 显示进度、日志和输出目录。首次使用可按教程完成两轮合成训练，再导入真实录制。[V2 训练入门](docs/V2_FIRST_TRAINING.md) · [功能与术语](docs/STUDIO_FIELD_GUIDE.md) · [本地服务配置](WEB_CONSOLE.md) · [Windows 安装](WINDOWS.md)

## V2 训练流程

| 步骤 | 网页入口 | 产物 |
| --- | --- | --- |
| 1. 导入与标注 | **事件与审片**，按原始录制划分训练、验证和测试场次，标注可接受机位、关键事件或 A/B 偏好 | 已审核的事件修订 |
| 2. 提取特征 | **事件与审片 → 索引与特征**，生成研究样本索引并提取特征。可在 **策略训练 → 特征与语料** 增强特征、创建语料 | 事件索引、特征缓存、`corpus.json` |
| 3. 训练主策略 | **策略训练 → 监督式多任务导播**，选择语料和训练参数 | 验证最优权重 `best.pt`、整轮恢复检查点 `last.pt`、训练报告 |
| 4. 评估与演练 | **评估回放** 检查选镜、漏切和关键事件覆盖。**部署演练** 打包后可从 **导播监看台** 回看和接管 | 评估报告、切镜时间线、演练记录 |
| 5. 导演偏好微调 | 在监看台记录人工版本，复核 A/B 并重新审核、提取特征。在 **导演偏好** 训练候选并与基准比较 | 候选权重和独立场次对比报告 |

基础特征包含冻结视觉特征和音频能量。完整多模态模式另行提取语音语义、声画关联、动作与物体、视频时序及技术画质特征。单条公共混音的访谈可选择轻量说话人跟随模式。训练与回放须使用匹配的编码器、预处理和特征类型。[特征与策略](docs/V2_TRAINING_REFERENCE.md) · [访谈联合训练](docs/V2_NARRATIVE.md)

## 素材与实验产物

| 路径 | 内容 |
| --- | --- |
| `data/` | 本地素材、清单、标注及训练数据 |
| `.cache/` | 按数据或特征身份生成的缓存 |
| `runs/` | 模型权重、训练与评估报告、演练记录。V2 产物位于 `runs/v2/` |
| `.web/jobs/` | 网页任务状态与运行日志 |
| `examples/` | 配置和素材清单模板 |

源码仓库与素材独立分发。AMI 原分辨率视频、音轨和预处理包可按需下载并校验。AMI 发言时间提供弱监督标签，专业选镜质量需在独立真实场次上结合导演评审判断。[素材 Release](https://github.com/welljobs/CamixDirectorTraining/releases/tag/ami-originals-576-20261116) · [下载与恢复](AMI_ORIGINALS_GUIDE.md) · [来源与许可](LICENSES_AND_DATA.md)

## 开发与参考

macOS 环境安装后运行 `bash test.command` 执行回归测试。V2 支持导出策略步和本地数值校验，Core ML 导出在 macOS 执行。端侧采集、实时切播和整机性能需在目标设备上单独验证。

[文档索引](docs/README.md) · [V1 训练与命令行](STUDIO_GUIDE.md) · [V1 模型接口](docs/MODEL_CONTRACT.md) · [V2 部署演练](docs/V2_MONITOR_GUIDE.md#创建与载入演练) · [导演纠正与对比](docs/V2_MONITOR_GUIDE.md#导演纠正与独立对比)
