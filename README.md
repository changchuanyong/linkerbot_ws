# linkerbot_ws

A7 管件分拣工作区。视觉与机械臂控制部署在同一台 DGX Spark 上，使用各自的 Python 环境。A7 的默认调试入口直接调用 Python SDK，通过 SocketCAN 读取反馈和预检 TCP 位姿。

```text
linkerbot_ws/
├── fdpose/                  视觉定位与模型资产（Git 子模块）
├── third_party/             原厂 SDK、CAN 通信库和可选 ROS 2 驱动（Git 忽略）
├── config/local/            本机配置与驱动补丁（按需创建，Git 忽略）
├── tools/                   A7 调试脚本
└── docs/                    CAN 映射与 Spark 部署说明
```

## 检出默认链路

克隆主仓库后，在工作区根目录拉取固定版本的 A7 SDK、CAN 通信库和 `fdpose`。运行 `git lfs version` 确认 Git LFS 已安装。

```bash
python3 tools/fetch_vendor_deps.py
git submodule update --init --recursive -- fdpose
git -C fdpose lfs pull
```

原厂库的地址和提交号记录在 [依赖脚本](tools/fetch_vendor_deps.py)。脚本会保留现有检出的改动，遇到不同提交会提示当前版本。需要分发原厂库的项目修改时，把源码推到自己的 Fork，再更新脚本中的地址和提交号。修改 `fdpose` 时，先推视觉仓库，再更新主仓库的子模块引用。Spark 的 FoundationPose 源码和上游权重见 [视觉部署步骤](docs/spark-deployment.md#视觉验证)。

机台专用配置和本地补丁放在 `config/local/`。A7 调试继续通过 `A7_CAN` 传入现场核对的 CAN 接口。相机外参、TCP 偏移和管件配置随分拣流程接入，由主项目管理。

## A7 首次检查

在 Spark 上按 USB 端口核对右臂的当前 CAN 接口，并设为 `A7_CAN`。接口编号会变化。确认臂已失能且接口空闲，再执行下面的命令。接线见 [CAN 映射](docs/hardware-can-map.md)，环境和接口检查见 [Spark 部署与验收](docs/spark-deployment.md#a7-sdk-环境)。

```bash
source /opt/ros/jazzy/setup.bash
A7_PY="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
: "${A7_CAN:?请先设置已核实的右臂接口}"
"$A7_PY" tools/arm_probe.py --can "$A7_CAN" --side right
```

检查 TCP、七轴反馈和使能状态。用本次探测获得的位姿，或现场审核过的 TCP 目标，替换下面六个参数后执行预检。`X Y Z` 单位为米，`RX RY RZ` 单位为弧度。

```bash
"$A7_PY" tools/goto_pose.py --can "$A7_CAN" --pose X Y Z RX RY RZ --check-only
```

探测与预检均由 SDK 完成。重复性和回零保持见 [A7 工具说明](tools/README.md)。

## 视觉与分拣

先在现有的 Spark 视觉环境用离线样例验证 CUDA 推理，再启动 RGB-D 相机和 `fdpose`，在同机检查 `/fdpose/pose`。该话题使用 `geometry_msgs/msg/PoseStamped`，位姿在相机光学坐标系中。具体命令和管件资产的配置方式见 [Spark 部署与验收](docs/spark-deployment.md#视觉验证)。

A7 与视觉分别通过验收后，在 `src/pipe_sorting/` 实现分拣流程。先用相机到 A7 基座的标定变换生成候选 TCP 目标，完成 IK 预检，再安排不停带跟随与 O6 合手验证。

## 可选 ROS 2 关节驱动

需要关节话题、关节目标流或驱动服务时，先从工作区根目录运行 `python3 tools/fetch_vendor_deps.py --with-ros2`。在已安装 A7 SDK 和 CAN 通信库的 Python 环境内运行系统 `colcon`，用 `--base-paths third_party/linkerbot-arm-ros2 --packages-select linker_arm_ros2` 限定构建范围。原厂说明在 `third_party/linkerbot-arm-ros2/README_zh.md`。同一 CAN 接口只由一个控制进程占用。启动前核对臂侧和 CAN 映射，并使用 `auto_enable: false` 做首次检查。
