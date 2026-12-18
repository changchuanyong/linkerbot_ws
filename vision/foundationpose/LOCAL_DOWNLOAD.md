# Spark 联合识别代码与模型同步记录

本地仓库基于 FoundationPose 项目的 `a48b537`，联合识别代码和 Spark 实际使用的运行资源已于 2026-12-15 同步到本目录。

已从 `spark-d842` 的 `~/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537` 拉取或核对以下运行资产：

- YOLO11m reviewed TensorRT FP16 engine：`models/yolo11m_reviewed_20261211_fp16.engine`
- ConvNeXt-Tiny TensorRT FP16 engine 与类别元数据：`models/convnext_zhongcai_3061_fp16.engine`、`models/convnext_zhongcai_3061_fp16.json`
- FoundationPose TensorRT FP16 refine engine 和构建用 ONNX：`var/engines/foundationpose_refine_fp16.engine`、`var/engines/foundationpose_refine_fp16.onnx`
- FoundationPose refine checkpoint：`third_party/FoundationPose/weights/2023-10-28-18-33-37/model_best.pth`
- FoundationPose score checkpoint：`third_party/FoundationPose/weights/2024-01-11-20-02-45/model_best.pth`
- SAM2.1 checkpoint：`assets/weights/sam2.1_hiera_small.pt`
- 8 类 YOLO 标签、8 个 CAD 管件网格和对应坐标变换配置。

Spark 上构建的 TensorRT engine 已同步，但主要针对 Spark 的 NVIDIA GB10 / TensorRT 10.13 环境构建，不能假定能在其它 GPU、TensorRT 或 JetPack/CUDA 版本上运行。`--show` 实时相机运行还需要本机具备 ROS 2 Jazzy、Orbbec Gemini 驱动、匹配的 Python/CUDA/TensorRT 运行环境和可连接的相机。模型资产齐全并不代表普通开发电脑已具备这些运行条件。

文件 SHA-256 与 Spark 对照清单保存在 [`docs/spark_runtime_resources_20261215.sha256`](docs/spark_runtime_resources_20261215.sha256)。本地上游 FoundationPose/SAM2 目录为源码同步，不包括各自 Git 元数据和演示数据；Spark 的 FoundationPose、SAM2 checkpoint 已另行置于上述路径。

项目自有 Python 代码统一用 Ruff formatter（行宽 100）整理；`third_party/` 上游源码保留上游格式。同步前本地尚未提交的更改保存在 Git stash：`before Spark a48b537 sync 2026-12-15`。
