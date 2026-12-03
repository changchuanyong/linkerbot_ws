# linkerbot_ws

A7 管件分拣工作区。视觉与机械臂控制部署在同一台 DGX Spark 上，使用各自的 Python 环境。A7 的默认调试入口直接调用 Python SDK，通过 SocketCAN 读取反馈和预检 TCP 位姿。

```text
linkerbot_ws/
├── fdpose/                  视觉定位与模型资产（Git 子模块）
├── third_party/             固定版本的硬件 SDK、可选驱动和仿真参考（Git 忽略）
├── src/pipe_sorting/         fdpose 位姿桥接与只读 IK 预检
├── config/local/            本机配置与驱动补丁（按需创建，Git 忽略）
├── tools/                   A7 与 O6 调试脚本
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

`src/pipe_sorting/` 已提供 `/fdpose/pose` 到 A7 基座 TCP 候选的 ROS 2 桥接，以及可选的 SDK 只读 IK/FK 预检。接入前必须填写并验证相机外参、目标到 TCP 变换及相机工具 TCP。当前不发运动或灵巧手命令；不停带抓取还需解决目标未来位置预测，详见[桥接说明](src/pipe_sorting/README.md)。

## A7 + O6 MuJoCo 抓取仿真

仿真基线使用外部参考工程中的 A7 + O6 + DN110 场景，不使用面向 AR5 的 `linker-sim-mujoco`。先用 `python3 tools/fetch_vendor_deps.py --sim-only --with-sim-reference` 拉取固定提交的参考模型，再将 `A7_O6_MJCF` 指向 `third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml`；模型包含自己的网格文件。参考工程声明其来源资产许可仍待确认，因此在许可确认前只作为本地研究资产，不复制进本仓库或公开分发。

仿真运行在独立 MuJoCo Python 环境；用 `--sim-only --with-sim-reference` 获取模型时不会拉取 A7/O6 硬件 SDK，也不会打开 CAN。场景目前是桌面上的 DN110 自由物体，**还没有传送带、移动目标预测或通用 MuJoCo 控制桥**；固定初始位姿的抓取序列见下。完整阶段划分、接口边界和启动检查见 [仿真架构与控制路线](docs/simulation-architecture.md)。

```bash
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
SIM_PY="$HOME/.venvs/linkerbot-mujoco/bin/python"
"$SIM_PY" tools/inspect_mujoco_model.py --model "$A7_O6_MJCF"
"$SIM_PY" -m mujoco.viewer --mjcf="$A7_O6_MJCF"
```

模型加载后可用 `tools/grasp_sim.py` 在无显示环境跑完整的接近 → 合手 → 提起序列，并输出验证证据：

```bash
"$SIM_PY" tools/grasp_sim.py --model "$A7_O6_MJCF"
```

脚本从参考工程的 `HOME_LEFT` 复位姿态开始；MJCF 原始零位的左臂垂在桌沿下方，直接插值到预抓取位会把 L7 扫进桌面。2026-12-03 在本机 Windows（Python 3.12.14、MuJoCo 3.17.0）通过：提起 0.102 m、离桌间隙 0.090 m、倾角 12.6°、拇指 3.84 N / 四指 4.50 N、保持 0.4 s。这是单一固定初始位姿的烟雾检查，不代表随机位姿、质量/摩擦扰动或实机抓取效果。

以上都是固定初始位姿的检查；后续以 TCP 目标为上层动作，通过 IK 与关节控制驱动模型，再加入传送带和带延迟/噪声的位姿回放。此仿真验证不等于实机运动或抓取验收。

## 灵巧手 O6

手用独立的 `linkerbot-hand` SDK，与机械臂共用 `linkerbot-transport`，可装进同一个 venv。拉取时加 `--with-hand`：

```bash
python3 tools/fetch_vendor_deps.py --with-hand
```

只读核对与小幅闭合测试见 [Spark 部署说明](docs/spark-deployment.md#灵巧手-o6)。手的接口按 USB 端口单独核对，`tools/hand_probe.py --can` 只扫指定总线。O6 尚未接入分拣流程。

## 可选 ROS 2 关节驱动

需要关节话题、关节目标流或驱动服务时，先从工作区根目录运行 `python3 tools/fetch_vendor_deps.py --with-ros2`。在已安装 A7 SDK 和 CAN 通信库的 Python 环境内运行系统 `colcon`，用 `--base-paths third_party/linkerbot-arm-ros2 --packages-select linker_arm_ros2` 限定构建范围。原厂说明在 `third_party/linkerbot-arm-ros2/README_zh.md`。同一 CAN 接口只由一个控制进程占用。启动前核对臂侧和 CAN 映射，并使用 `auto_enable: false` 做首次检查。
