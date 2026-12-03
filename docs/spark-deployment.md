# DGX Spark 部署与验收

目标机是 `spark-d842`，运行 Ubuntu 24.04、ROS 2 Jazzy。打开两个独立的终端，分别使用 A7 SDK 的系统 Python venv 和视觉的 GPU Python 环境。从工作区根目录执行 A7 命令，从 `fdpose/` 执行视觉命令。

## A7 SDK 环境

从旧版工作区迁移时，先备份原 `linkerbot-deps/` 和 `src/linkerbot-arm-ros2/` 中的现场改动。更新主仓库后，用下面的脚本准备 `third_party/`。需要继续使用旧驱动配置时，先核对当前接线和自动使能设置再迁移。

Spark 已有 `$HOME/.venvs/linkerbot-arm-jazzy`。使用系统 Python 3.12，系统依赖为 `python3-venv` 和 `ros-jazzy-pinocchio`。安装基础 SDK 即可使用系统 Pinocchio。首次创建 venv 或需要让现有 venv 指向本工作区固定的 SDK 提交时，执行下列安装步骤。已有工作区迁移后也要重新执行，以更新 venv 的可编辑安装路径。

```bash
python3 tools/fetch_vendor_deps.py
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m venv --system-site-packages "$HOME/.venvs/linkerbot-arm-jazzy"
A7_PY="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
A7_CONSTRAINTS="$PWD/third_party/linkerbot-arm-python/constraints/ros-jazzy.txt"
"$A7_PY" -m pip install -c "$A7_CONSTRAINTS" \
  -e './third_party/linkerbot-transport[can]' \
  -e ./third_party/linkerbot-arm-python
"$A7_PY" -m pip check
```

验证 SDK 导入和 URDF 正运动学。该命令只用模型计算，无需连接 CAN。

```bash
source /opt/ros/jazzy/setup.bash
A7_PY="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
"$A7_PY" -c 'from linkerbot_arm.arm.kinetix import ArmKinetix; print(ArmKinetix.from_builtin("a7", "right").forward_kinematics([0.0] * 7))'
```

### 核对右臂接口

[接线记录](hardware-can-map.md)中的右 A7 接在 USB `3-1.3`，电机 ID 为 `51–57`。如果更换了适配器或 USB 口，按实际接线重新确认。使用下面的输出确定 `A7_CAN`。

```bash
for adapter in /sys/class/net/can*; do
  [ -e "$adapter/device" ] || continue
  usb_interface=$(basename "$(readlink -f "$adapter/device")")
  printf '%s %s\n' "${adapter##*/}" "${usb_interface%%:*}"
done
read -r -p '已核实的右臂 CAN 接口: ' A7_CAN
```

把当前右臂接口名填入 `A7_CAN`，确保经典 CAN 以 `1000000 bit/s` 运行。若接口是 DOWN，由现场操作员在确认接线、臂已失能且接口空闲后执行链路配置。

```bash
ip -details link show dev "$A7_CAN"
sudo ip link set dev "$A7_CAN" type can bitrate 1000000
sudo ip link set dev "$A7_CAN" up
```

回到[首测命令](../README.md#a7-首次检查)，观察探测输出中七个电机的使能标志都为 `False`，反馈新鲜度为 `True`，TCP 有限。以当前 TCP 或已审核目标跑 `--check-only`，验收条件为脚本退出 `0` 并报告 IK 误差和关节最大位移。`goto_pose.py` 面向右臂。使用实际手掌 TCP 时，两条命令传相同的 `--tcp DX DY DZ`，单位为米。安排实机运动前另行作现场安全确认。

## 视觉验证

Spark 复用 `$HOME/robot_stack/envs/fdpose-spark` 的 Python 3.12 CUDA 环境。`fdpose/scripts/jetson_setup.sh` 的环境安装阶段面向 Jetson L4T。源码和权重见 [fdpose 版本清单](../fdpose/config/upstream.json)与[资产说明](../fdpose/README.md#安装)。

在 Spark 的新 `fdpose` 检出中可复用现有的 FoundationPose 和 SAM2 源码。确认版本与清单一致，FoundationPose 已应用兼容补丁且具备上游权重。以下命令适用于尚未准备这两个目录的检出。

```bash
VISION_SOURCES="$HOME/robot_stack/sources/fdpose_gj/third_party"
mkdir -p third_party
ln -sT -- "$VISION_SOURCES/FoundationPose" third_party/FoundationPose
ln -sT -- "$VISION_SOURCES/sam2" third_party/sam2
```

### 离线样例

进入 `fdpose/`，按部署说明准备已应用兼容补丁的 FoundationPose 源码、上游权重和 `demo_data/mustard0`。Spark 上已放置样例的路径是 `$HOME/robot_stack/sources/fdpose_gj/third_party/FoundationPose`，可直接用于 GPU 验收。

```bash
source /opt/ros/jazzy/setup.bash
export FDPOSE_PYTHON="$HOME/robot_stack/envs/fdpose-spark/bin/python"
export PYTHONNOUSERSITE=1
FOUNDATIONPOSE_ROOT="$HOME/robot_stack/sources/fdpose_gj/third_party/FoundationPose"
DEMO_RUN="$(mktemp -d)"
"$FDPOSE_PYTHON" -B -c 'import torch, rclpy, nvdiffrast.torch, pytorch3d._C; x = torch.ones((16, 16), device="cuda"); print(torch.cuda.get_device_name(), (x @ x)[0, 0].item())'
"$FDPOSE_PYTHON" -B "$FOUNDATIONPOSE_ROOT/run_demo.py" \
  --debug 0 --debug_dir "$DEMO_RUN/demo"
```

检查 `"$DEMO_RUN/demo/ob_in_cam"` 中连续多帧的 4×4 位姿文件为有限值。

### 相机与 ROS 2 位姿

Gemini 使用 Orbbec ROS 2 驱动。把 [上游清单](../fdpose/config/upstream.json)中的 Orbbec v1.5.21 放到 `fdpose/third_party/OrbbecSDK_ROS2`。使用系统 `colcon`，在 `fdpose/` 中构建 ROS 包。视觉节点由 `FDPOSE_PYTHON` 运行。Jazzy 基础环境上缺少相机构建依赖时，由管理员安装以下包。

```bash
sudo apt install libdw-dev libgflags-dev libgoogle-glog-dev nlohmann-json3-dev \
  ros-jazzy-backward-ros ros-jazzy-camera-info-manager \
  ros-jazzy-diagnostic-updater ros-jazzy-image-publisher
```

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --base-paths src third_party/OrbbecSDK_ROS2 \
  --packages-up-to fdpose_bringup
```

在相机、位姿和订阅端的终端中，从 `fdpose/` 加载同一套 ROS 设置。`117` 是本机联调所用的 ROS 域。

```bash
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=117 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export FDPOSE_ROOT="$PWD"
export FDPOSE_PYTHON="$HOME/robot_stack/envs/fdpose-spark/bin/python"
export PYTHONNOUSERSITE=1
```

在相机和位姿终端中将 `CAMERA_SERIAL` 设置为同一台实物的序列号。启动 Gemini 对齐取流。

```bash
: "${CAMERA_SERIAL:?请先设置现场相机序列号}"
ros2 launch orbbec_camera gemini_330_series.launch.py \
  camera_name:=gemini serial_number:="$CAMERA_SERIAL" \
  color_width:=1280 color_height:=720 color_fps:=30 \
  depth_width:=1280 depth_height:=720 depth_fps:=30 \
  depth_registration:=true align_mode:=SW enable_frame_sync:=true \
  frame_aggregate_mode:=full_frame enable_depth_scale:=true \
  publish_tf:=false trigger_out_enabled:=false
```

用默认插座资产测试时，将对应的实物放入相机视野。在位姿终端运行以下命令。

```bash
ros2 launch fdpose_bringup fdpose_live.launch.py \
  project_root:="$FDPOSE_ROOT" python:="$FDPOSE_PYTHON" \
  serial:="$CAMERA_SERIAL" frames:=0 \
  output:="artifacts/spark-$(date +%Y%m%d-%H%M%S)"
```

管件测试需要三份匹配的资产。启动时用 `mesh:=` 指定管件 CAD 网格，`geometry:=` 指定含 `units` 与 `cad_to_target` 的 JSON，`weights:=` 指定管件检测权重。如需设置 `--class-id` 或 `--mesh-units`，使用 [fdpose CLI](../fdpose/README.md#cli-参数)。

```bash
ros2 topic echo /fdpose/pose --once
ros2 topic hz /fdpose/pose
```

验收时连续观察有效位姿，检查 `header.frame_id` 为实际相机光学坐标系，`header.stamp` 随采集递增，平移单位为米。以订阅结果和输出目录的 `poses.jsonl` 判断位姿发布是否通过。记录断流和重定位时间，分拣程序需要按时间戳拒绝过期位姿。

## A7 + O6 MuJoCo 仿真（独立环境）

仿真只取固定提交的模型源码，不拉取或安装 A7/O6 硬件 SDK，也不启动 ROS、CAN 或实机驱动。模型和网格位于被忽略的 `third_party/xiaobing_code/`；新检出后先在工作区根目录获取它：

```bash
python3 tools/fetch_vendor_deps.py --sim-only --with-sim-reference
python3 -m venv "$HOME/.venvs/linkerbot-mujoco"
SIM_PY="$HOME/.venvs/linkerbot-mujoco/bin/python"
"$SIM_PY" -m pip install 'mujoco==3.17.0'
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
"$SIM_PY" tools/inspect_mujoco_model.py --model "$A7_O6_MJCF"
```

烟雾检查成功后，可在有桌面显示的会话中打开模型：

```bash
"$SIM_PY" -m mujoco.viewer --mjcf="$A7_O6_MJCF"
```

2026-12-03 在 `spark-d842` 的独立临时环境用 ARM64 Python 3.12.3 和 MuJoCo 3.17.0 加载通过。模型来自提交 `ea57a124dcf69206755c8a0ffc88b1ecfb2508b0`，报告 `nq=43, nv=42, nu=26, nbody=74, ngeom=308`。左右 A7 各有 7 个电机，左右 O6 各有 6 个，DN110 通过自由关节连接。EGL 在 `t=0` 渲染出一帧 320×240 RGB 图像。交互式 Viewer 仍待验证；固定初始位姿的接近 → 合手 → 提起序列已在本机 Windows（Python 3.12.14、MuJoCo 3.17.0）用 `tools/grasp_sim.py` 跑通，Spark 上待复跑，证据见 [tools/README.md](../tools/README.md)。

该参考仓库为 AGPL-3.0。模型资产来源的授权状态仍待确认，确认前保留独立检出。

## 灵巧手 O6

手用独立的 `linkerbot-hand` SDK，和机械臂 SDK 共用 `linkerbot-transport`，可以装进同一个 A7 venv。先取得固定提交，再补装手 SDK。

```bash
python3 tools/fetch_vendor_deps.py --with-hand
source /opt/ros/jazzy/setup.bash
A7_PY="$HOME/.venvs/linkerbot-arm-jazzy/bin/python"
A7_CONSTRAINTS="$PWD/third_party/linkerbot-arm-python/constraints/ros-jazzy.txt"
"$A7_PY" -m pip install -c "$A7_CONSTRAINTS" \
  -e './third_party/linkerbot-transport[can,canfd]' \
  -e ./third_party/linkerbot-hand-python
"$A7_PY" -m pip check
```

手的接口必须按 USB 端口重新核对，不要沿用[接线记录](hardware-can-map.md)里的编号。同一台机器上两只手分别占一条总线，脚本用 `--can` 只扫指定接口，因此不会和另一只手或机械臂抢同一路。经典 CAN 的链路配置与 A7 相同，先确认 `ip -details link show dev "$HAND_CAN"` 显示 `1000000 bit/s`。

先只读核对身份与角度。手通电即保持位置，没有使能步骤。

```bash
: "${HAND_CAN:?请先设置已核实的手接口}"
"$A7_PY" tools/hand_probe.py --can "$HAND_CAN"
```

身份行应给出 `型号=O6`、侧别、序列号和固件，与[接线记录](hardware-can-map.md)中的 SN 对应。确认手部周围无遮挡后，再做一次小幅闭合。

```bash
"$A7_PY" tools/hand_probe.py --can "$HAND_CAN" --close-test --percent 10
```

闭合测试会下发百分比角度、等待稳定、读回角度，然后恢复到起始角。起始角读不到百分比表示时脚本跳过恢复并退出 `4`，此时手指停在闭合位置，需要人工确认。O6 的抓取力度、合手时序与不停带方案都还没有验证，分拣流程里不要调用手。

## 分拣接入

按 [`src/pipe_sorting/README.md`](../src/pipe_sorting/README.md) 配置桥接。它将 `/fdpose/pose` 变换并发布为 `/pipe_sorting/candidate_tcp`，可选地读 A7 反馈并运行 IK/FK 检查。当前没有任何机械臂运动或 O6 合手命令。不停带拦截需要估计输送带速度、视觉延迟并预测抓取时刻的目标位置；未完成这些验证前不能自动追踪抓取。

## 2026-12-03 Spark 验收记录

- A7 的固定 SDK 及 CAN 通信库版本与主仓库一致。右臂 URDF 离线 FK→IK→FK 的 TCP 位置误差为 0.021 mm。旧接口 `can0` 探测回包 0/7。右臂记录的 USB `3-1.3` 对应 `can2`，接口状态为 `DOWN`。七轴反馈、TCP 实读及 `--check-only` 待现场拉起接口后进行。
- FoundationPose 离线 `mustard0` 产生 737 帧有限位姿。固定的 `fdpose` 提交 `b0aeee8` 与 Orbbec v1.5.21 在临时依赖目录中构建通过。Gemini 335L 读取到 30 组 1280×720 对齐 RGB-D，采集时间戳递增。
- 隔离 ROS 域上合成位姿的 `/fdpose/pose` 收发为 10/10。实机视觉节点出现 4 秒 RGB-D 配对超时，收到 0 条实时位姿。插座权重在取流诊断中也未检出目标。实时验收需要稳定取流和与资产匹配的实物。Spark 首轮现场日志位于 `/tmp/linkerbot-orbbec.i6bnXoKZ/live.JyPNZ8cr/`。
