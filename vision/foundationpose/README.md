# 中财管件 RGB-D 检测与 6D 位姿跟踪

本仓库是面向 Orbbec Gemini RGB-D 相机的管件感知应用，组合 **YOLO11m、ConvNeXt-Tiny、SAM2.1 与 FoundationPose**，完成候选目标检测、类别确认、实例分割、6D 位姿注册和连续跟踪。它不是 NVIDIA FoundationPose 官方仓库的原样副本；FoundationPose 上游源码及本项目补丁位于 `third_party/FoundationPose/` 和 `patches/`。

Spark 已部署并验证此联合识别版本。本地工作树同步自 Spark 部署代码，基线为 Git 提交 `a48b537`；Spark 联合识别所需的模型文件与 TensorRT 引擎现已同步到本地；文件清单及设备兼容说明见 [`LOCAL_DOWNLOAD.md`](LOCAL_DOWNLOAD.md)。

Spark 桌面另有**独立运行副本** `/home/zentek/Desktop/FoundationPose`：Orbbec ROS overlay 已内置于副本的 `.runtime/` 目录，启动脚本不引用 `robot_stack/sources` 下的任何其它工程；仅共用 `~/robot_stack/envs/fdpose-unified` Conda 环境与系统 `/opt/ros/jazzy`。即使移除 `robot_stack/sources` 下的工程，该副本仍可运行。

> **目录路径说明**：`/home/fan/djlab_github_code/FoundationPose` 是开发电脑上的绝对路径，不是 Spark 上的同一路径；两台机器的文件系统彼此独立。本地目录已包含联合识别模型文件，但 Spark 构建的 TensorRT 引擎针对 Spark 的 GB10/TensorRT 环境，不能假设可直接在其它电脑运行。若要直接在 Spark 上运行且不经过 `robot_stack/apps` 快捷入口，可在 Spark 终端执行：
>
> ```bash
> cd /home/zentek/Desktop/FoundationPose
> ./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
>   --show --target '中财PVC110弯头'
> ```
>
> 这样程序从 Spark 桌面的独立副本启动；Gemini 相机、ROS、CUDA/TensorRT 和模型仍须在 Spark 上可用。若要让 Spark 直接使用开发电脑中的副本，需要先把代码同步到 Spark 的一个目录，并准备目标机运行环境与模型文件；单凭本机绝对路径不能远程访问 Spark 硬件。

## 识别流程

```text
Gemini RGB-D
    ↓
YOLO11m：生成候选框（不先按 YOLO 类别筛除候选）
    ↓
ConvNeXt-Tiny：确认中财类别，仅接受选定目标
    ↓
SAM2.1：根据候选框生成目标掩膜
    ↓
FoundationPose：CAD 模型注册、逐帧位姿跟踪、深度校验与恢复
    ↓
相机坐标系下的目标 6D 位姿 T_camera_target_m
```

这种级联方式允许 ConvNeXt 纠正 YOLO 的类别误判，同时沿用 YOLO 的位置候选框。每次会话跟踪一个目标；同类多目标需要单独调度多条位姿跟踪会话。

### 目标类别

| ID | 中文类别 |
|---:|---|
| 0 | 中财PVC50弯头 |
| 1 | 中财PVC50三通 |
| 2 | 中财PVC50斜三通 |
| 3 | 中财PVC75*50斜三通 |
| 4 | 中财PVC110直接 |
| 5 | 中财PVC110直弯 |
| 6 | 中财PVC110弯头 |
| 7 | 中财PVC110三通 |

类别名称和顺序必须与 YOLO、ConvNeXt 两个模型的训练及导出元数据一致。每一类通过 `config/parts/` 关联相应 CAD 网格与坐标变换；类别映射和默认零件不应仅凭 ID 顺序猜测。

## 漏检恢复与跟踪安全

- FoundationPose 跟踪期间会周期性用检测框和深度渲染复核当前位姿；异常时尝试最近一次确认位姿恢复、局部重定位或重新注册。
- YOLO + ConvNeXt 暂时没有有效检测结果时，默认保留最近通过校验的位姿状态 **1.2 秒**。等待期间不发布未经重新校验的新位姿；重新检测到目标后先从已有状态恢复，并重新做投影及深度校验。
- 可通过 `--detector-grace-s 0` 关闭短时漏检等待。真正的 RGB-D 相机断流会重置跟踪，不会当成普通检测漏帧处理。
- RGB 与深度需要正确对齐。位姿输出平移单位为米；实际定位精度仍需使用现场标定件和独立真值验收。

## 在 Spark 上运行

Spark 运行的是设备上的部署副本，而非开发电脑的同步目录。推荐使用桌面独立副本 `~/Desktop/FoundationPose`（Orbbec overlay 内置于 `.runtime/`，不依赖其它工程）。默认会优先接入已经在发布的同一台 Gemini 相机；找不到可用驱动时才尝试启动新的驱动。在 Spark 执行：

```bash
cd ~/Desktop/FoundationPose
./scripts/run_spark_yolo11m_convnext_foundationpose.sh --list-targets
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --show \
  --target '中财PVC110弯头'
```

旧的 `~/robot_stack/apps/yolo11_spark_deploy` 快捷入口仍指向 `robot_stack/sources` 下的原部署目录，需要该入口时按原方式使用。

`--show` 打开桌面实时画面，窗口顶部下拉菜单可以切换 8 个中文类别；无图形桌面的 SSH 会话不要使用 `--show`。指定初始类别时传入完整中文类名，包含星号的类别也应加引号，例如：

```bash
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --target '中财PVC75*50斜三通'
```

其他常用选项：

```bash
# 不启动相机，只验证参数、类别及文件
./scripts/run_spark_yolo11m_convnext_foundationpose.sh --check \
  --target '中财PVC110直弯'

# 提高 ConvNeXt 接受阈值；YOLO 候选框阈值与分类阈值互相独立
CLASSIFIER_THRESHOLD=0.75 YOLO_CONFIDENCE=0.60 \
  ./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --target '中财PVC110直弯'

# 关闭 1.2 秒短时检测漏帧等待
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --target '中财PVC110直弯' --detector-grace-s 0

# FoundationPose refine 后端回退为 PyTorch
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --target '中财PVC110直弯' --refine-backend pytorch
```

Spark 相机、ROS overlay、Conda 环境、日志路径及部署细节见[部署说明](docs/Spark_YOLO11m_ConvNeXt_Tiny_FoundationPose部署说明.md)。
Spark 上桌面副本的迁移问题、`mycpp` ABI/段错误处理、相机重试及本次验证边界记录在[部署说明第 11 节](docs/Spark_YOLO11m_ConvNeXt_Tiny_FoundationPose部署说明.md#11-spark-桌面目录独立运行与移植记录2026-12-15)。
移动时检测断续的代码风险、已加入的恢复搜索/日志诊断和现场复测方案见[部署说明第 12 节](docs/Spark_YOLO11m_ConvNeXt_Tiny_FoundationPose部署说明.md#12-管件移动时检测断续原因分析与代码改进2026-12-15)。

## 运行环境与模型文件

完整实机运行需要 ROS 2 Jazzy / Orbbec 相机驱动、与 `rclpy` ABI 相匹配的 Python、CUDA、CUDA 版 PyTorch/TorchVision、TensorRT、OpenCV，以及 FoundationPose 和 SAM2 所需依赖。Spark 使用 Python 3.12 的统一 Conda 环境。ROS、GPU 与 TensorRT 组件须按目标设备配置，普通 `pip install -r requirements.txt` 不能替代 CUDA/ROS 环境安装。

运行时还需要相应的 YOLO/ConvNeXt TensorRT 引擎、ConvNeXt 元数据、FoundationPose checkpoints 和 SAM2.1 checkpoint。TensorRT engine 与 GPU、TensorRT 版本相关，不保证跨设备可用。Spark 联合识别资源已同步到本地，但其它设备仍须准备匹配的 ROS、相机和 GPU 运行环境；详细文件清单见 [`LOCAL_DOWNLOAD.md`](LOCAL_DOWNLOAD.md)。

FoundationPose TensorRT FP16 refine 引擎应在目标设备上，用本机权重构建并做 parity 检查：

```bash
python scripts/export_foundationpose_refine.py \
  --foundationpose third_party/FoundationPose \
  --output var/engines/foundationpose_refine_fp16.engine
```

注册短名单等 FoundationPose 修改通过 `config/upstream.json` 中列出的补丁应用；refiner 的 TensorRT 化只替换 refine 网络，不代表整个 FoundationPose 都在 TensorRT 上运行。可以用 `--refine-backend pytorch` 回退到 PyTorch 实现。

## 代码结构

```text
config/parts/                 类别到 CAD 网格/坐标变换的映射
config/geometry/              CAD 坐标系到目标坐标系的变换
patches/                      FoundationPose 上游补丁及相应许可
scripts/                      实时运行、Spark 入口与 TensorRT refiner 构建脚本
src/fdpose_perception/        RGB-D、检测、分割、注册、跟踪与恢复逻辑
src/yolo_standalone/          独立 YOLO 检测与深度坐标工具
src/fdpose_bringup/           ROS 2 bringup 接口
third_party/FoundationPose/   FoundationPose 上游源码及本地补丁版本
third_party/sam2/             SAM2 源码
assets/mesh/                  管件网格
assets/weights/               SAM2 checkpoint、YOLO 标签与引擎
models/                       YOLO/ConvNeXt Spark TensorRT 引擎与元数据
tests/                        离线单元及漏检恢复回归测试
```

## 本地开发与检查

安装与当前 ROS/Python ABI 相容的项目依赖后，可进行基础环境检查：

```bash
bash scripts/run_live.sh --check
```

运行离线回归测试：

```bash
python -m unittest discover -s tests -v
```

检查 Python 代码格式和静态规则（需要 Ruff）：

```bash
ruff format --check src tests scripts
ruff check src tests scripts
```

本地同步过程中已保存原有未提交改动于 Git stash，条目名为 `before Spark a48b537 sync 2026-12-15`。项目自有 Python 源码按 Ruff 统一格式整理；`third_party/` 上游代码保留其原有格式。

## 输出、日志与许可证

Spark 默认将本次运行日志写入 `var/export/spark-时间戳/`，相机日志为 `camera.log`，位姿结果通常保存在 `poses/poses.jsonl` 与摘要文件中。JSON 中的 `T_camera_target_m` 为相机坐标系下的齐次位姿矩阵，平移单位米。

本项目尚未声明独立许可证。FoundationPose、SAM2、Orbbec SDK 等上游依赖遵循各自的许可证；`patches/` 中包含适用的补丁许可文件。使用或再分发前请核对上游许可条款。
