# 视觉识别与抓取位姿

`foundationpose/` 集成了 Spark 上的 YOLO11m 检测、ConvNeXt 分类、SAM2 分割及 FoundationPose RGB-D 位姿估计。工作区入口 `scripts/run_foundationpose.sh` 默认选择 DN110-U009（中财PVC110直弯，类别 5），与抓取库 `dn110mm-U009` 对应。

```bash
bash scripts/run_foundationpose.sh --check
bash scripts/run_foundationpose.sh --list-targets
bash scripts/run_foundationpose.sh --frames 0
```

可以显式传入 `--target` 或 `--part` 选择其他视觉目标。独立识别结果写入 `vision/foundationpose/var/export/`。

## 抓取规划入口

`tools/plan_pipe_grasp.py` 和 `tools/grasp_pipe.py` 默认使用 `--perception foundationpose`。前者使用单帧，后者默认双帧估速，可用 `--static-scene` 切换成单帧。两个入口均使用对齐的 RGB-D，在 Spark 已部署的 CUDA/TensorRT Python 环境中估计该帧的 U009 位姿，验证投影和深度后转换为抓取库的物体坐标系，再传给现有抓取候选与 IK 计算。识别失败会抛出错误。`--perception rgbd-cad` 可选择原有平面分割与 CAD 拟合流程。

抓取脚本入口会加载 Spark 的 ROS 2 和 Orbbec 环境，默认请求 Gemini 848×480、30 fps 视频流。发现当前 ROS 域内已有同名相机话题时会复用驱动。脚本会在结束时清理自己启动的驱动。可通过 `--no-launch-driver` 仅连接已有驱动，`--serial` 指定设备，`--camera-startup-timeout` 调整启动等待时间。

```bash
# 只读识别与 IK 规划
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/plan_pipe_grasp.py

# 使用旧视觉后端
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/plan_pipe_grasp.py --perception rgbd-cad
```

模型环境可通过 `FDPOSE_PYTHON` 或 `--foundationpose-python` 指定，单帧推理超时可用 `--foundationpose-timeout` 设置。`grasp_pipe.py` 使用现有的相机分辨率与 belt ROI 参数。其机械臂执行参数和阶段确认仍由抓取脚本管理。

## U009 坐标定义

`dn110_u009_grasp.json` 保存模型校验值、模型边界和固定变换。所有平移单位为米，`T_A_B` 将 B 中的坐标转换到 A。

- FoundationPose CAD 原始坐标通过 `config/geometry/cad_dn110_u009_center_mm.json` 转换到包围盒中心目标坐标。
- 抓取库的物体坐标与 CAD 保持相同轴向，原点位于包围盒底面中央。
- `T_target_object_m` 的平移约为 `[0, 0, -0.060499995]`，该偏移随物体旋转。

转换顺序为 `T_base_object = T_base_camera @ T_camera_target_m @ T_target_object_m`。

软件检查已确认模型边界一致，并用保存的 RGB-D 帧验证了 U009 推理与深度校验。现场位姿精度和机器人抓取仍需通过实时预览与实物测量验证。

传送带 PCA 快速估姿与图形预览见 [RGB-D 快速预检](../tools/README.spark.md#rgb-d-快速预检)。该预检还会读取 A7、O6 和现场 CSV 轨迹。
