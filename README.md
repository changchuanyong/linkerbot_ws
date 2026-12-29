# linkerbot_ws

A7 + O6 管件抓取工作区。视觉推理与机械臂控制部署在同一台 DGX Spark 上，使用各自的 Python 环境。从仓库根目录运行下列入口。

## 先选入口

| 任务 | 入口 | 设备与动作 |
| --- | --- | --- |
| 离线查看参数 | `python tools/grasp_pipe.py --help` | 不启动相机或机器人 |
| 头部相机外参标定 | [标定工具](tools/calibration/) · [ChArUco 操作手册](docs/charuco-calibration.md) · [A4 打印页](output/pdf/charuco-5x5-25mm-a4.pdf) | 预览只连相机，手动采集只读 A7 反馈 |
| U009 视觉识别 | [vision/README.md](vision/README.md) | 独立视觉推理，实时模式使用相机 |
| 单帧识别和 IK | [tools/plan_pipe_grasp.py](tools/plan_pipe_grasp.py) | 使用相机和 A7，只读规划 |
| 仅测传送带速度 | `tools/grasp_pipe.py --perception rgbd-fast --measure-conveyor-speed` | 使用相机和标定，不连接 A7/O6 |
| 左臂动态抓取预检 | [tools/grasp_pipe.py](tools/grasp_pipe.py) | 默认不运动，仍读取 A7/O6、相机、标定和轨迹 CSV |
| ROS 2 位姿桥与固定工位抓取 | [src/pipe_sorting](src/pipe_sorting/README.md) | 独立流程，使用自己的配置和执行条件 |

**外参验收**　管件抓取的 `--execute` 需要[两层九点物理验收](docs/charuco-calibration.md#8-两层九点物理验收)生成的外参文件。未验收时仍可做只读预检。

**真机提示**　[启动脚本](scripts/start_grasp_execute.sh)和[预览保存脚本](tools/run_grasp_execute.py)均内置 `--execute`。首次确认后，机械臂会先回放轨迹，再检测管件。请勿用这两个脚本做只读检查。接口、默认值及阶段确认见 [Spark 抓取说明](tools/README.spark.md#真机管件抓取自动命令-o6-闭合)。

## 真机抓取启动

两条路线都在 Spark 工作区根目录操作。CAN 接口命名只需初始化一次：`sudo bash scripts/init_can.sh`。

**右臂固定工位（静止管件）**　配置表与完整流程见 [pipe_sorting 快速上手](src/pipe_sorting/README.md#静态抓取快速上手)：

```bash
bash scripts/run_foundationpose.sh --ros-pose-topic /fdpose/pose   # 单独终端，保持运行
bash scripts/start_fixed_grasp.sh            # 预检，不运动
bash scripts/start_fixed_grasp.sh --execute  # 现场监护执行一次，急停在手边
```

前提：`config/local/grasp.json` 按现场实测填写（执行器 `hardware`/`observation` 节 + 位姿桥 `bridge` 节），并把 `stationary_fixture_validated` / `bridge.calibration_validated` 置 true。两者是安全闸门，未核验时脚本拒绝启动。结果看 stdout 的 `verified` / `failed_stage`，轨迹在 `log/runs/`。

常用参数（环境变量）：

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `FIXED_GRASP_CONFIG` | `config/local/grasp.json` | 固定工位统一配置路径（执行器 + 位姿桥 `bridge` 节） |
| `LINKERBOT_IK_BACKEND` | `curobo` | 规划器，`curobo` 或 `sdk`；cuRobo 失败自动回退 SDK 并记录 `planner_fallback` |
| `LINKERBOT_CUROBO_PY` | `~/curobo-venv/bin/python` | cuRobo GPU worker 的 Python |
| `A7_PY` | `.venvs/linkerbot-arm-jazzy/bin/python` | 臂控 venv 的 Python |
| `YOLO_CONFIDENCE` / `CLASSIFIER_THRESHOLD` | `0.60` / `0.0` | 视觉检测与分类阈值 |
| `ORBBEC_SERIAL` | 自动 | 指定相机序列号 |

视觉目标件默认 `dn110_u009`，换件用 `bash scripts/run_foundationpose.sh --part <件名> --ros-pose-topic /fdpose/pose`（或 `--target`）。

**左臂传送带拦截（动态管件）**　`bash scripts/start_grasp_execute.sh`。内置 `--execute`（先回放轨迹再检测管件），需要图形环境显示预览窗口，外参须通过[两层九点物理验收](docs/charuco-calibration.md#8-两层九点物理验收)。标定读取 `camera_calibration/calibration.json`。

脚本内置默认：左臂 `can_left_arm` / 左手 `can_left_hand`、+Y 拦截、速度 0.3 rad/s、加速度 2 rad/s²、拦截窗 `0.36 0.44 0.04 0.16`、候选上限 10。追加 `grasp_pipe.py` 参数即可覆盖，例如：

```bash
bash scripts/start_grasp_execute.sh --velocity 0.2 --conveyor-direction -1
```

全部参数见 `python tools/grasp_pipe.py --help` 与 [Spark 抓取说明](tools/README.spark.md#真机管件抓取自动命令-o6-闭合)。

## 目录与数据

```text
linkerbot_ws/
├── tools/                   抓取主程序、回放、A7 与 O6 调试
│   └── calibration/         眼在手外标定、稳定性分析、物理验收
├── vision/                  工作区内置 FoundationPose 工程与 U009 坐标配置
├── conveyor_grasp_bundle/   DN110 抓取库、几何拟合与传送带仿真脚本
├── guiji/                   管件碰撞网格及验证数据
├── grasp_rgbd/              RGB-D 样例与候选可视化
├── o6_success1_deploy_copy2/ 独立 O6 部署副本
├── third_party/             固定版本的硬件 SDK、可选驱动和仿真参考（Git 忽略）
├── src/pipe_sorting/         fdpose 位姿桥接、仿真与实机抓取
├── config/local/            本机配置与驱动补丁（按需创建，Git 忽略）
├── camera_calibration/      本机标定（Git 忽略）
├── Log/                     本机拖拽轨迹（Git 忽略）
└── docs/                    CAN 映射与 Spark 部署说明
```

两条抓取线路默认把运行记录和抓取轨迹写到 `log/`，总占用上限 10 GiB；记录内容、查看方式和边界见 [运行日志与抓取轨迹](docs/logging.md)。

## 离线开发与测试

已部署的 Spark 工作区可直接运行 `bash scripts/check_spark_runtime.sh --tests` 检查本机环境、离线视觉推理和仿真。新检出与环境导入见 [Spark 部署](docs/spark-deployment.md#同机新检出)，单轮传送带仿真见 [U009 复现命令](conveyor_grasp_bundle/README.md#spark-固定位置复现)。

抓取流程由 `tools/grasp_pipe.py` 串联。[参数校验](tools/grasp_cli.py)、[RGB-D 观测与拟合](tools/grasp_observations.py)、[测速与拦截时间](tools/grasp_motion.py)、[候选筛选与连续 IK](tools/grasp_ik.py) 可分别检查。部署时一起同步 `tools/`。默认读取 `camera_calibration/calibration.json`、`conveyor_grasp_bundle/grasp_library/{library,object}.json` 和 `Log/` 最新的左臂拖拽 CSV。新检出需要另备现场标定和轨迹。

在装有 pytest、NumPy、SciPy、OpenCV 和 MuJoCo 的开发环境运行。根目录 [pytest.ini](pytest.ini) 限定四个测试目录并配置 ROS 包的 Python 搜索路径。

```bash
python -m pytest -q tools/tests
python -m pytest -q -rs
```

ROS 2 通信测试需要 `rclpy` 和 `geometry_msgs`。三项[旧圆管抓取库测试](conveyor_grasp_bundle/README.md#测试数据)缺少对应文件时会跳过，合成数据测试单独运行。离线测试不能证明现场标定精度、路径无碰撞或夹持成功。

## 工作区内的依赖

从根目录运行 `python3 tools/fetch_vendor_deps.py --with-hand`，获取[固定版本](tools/fetch_vendor_deps.py)的 A7、O6 和通信 SDK；Orbbec 驱动源码用 `--with-orbbec` 拉取到 `third_party/OrbbecSDK_ROS2`。工具在导入时核查 `third_party/` 下的源码，缺失时停止。视觉主链直接读取 `vision/foundationpose/`。

| 资源 | 工作区默认路径 | 显式覆盖 |
| --- | --- | --- |
| A7/O6 脚本解释器 | `.venvs/linkerbot-arm-jazzy/bin/python` | `A7_PY` |
| 视觉解释器 | `.venvs/fdpose-unified/bin/python` | `FDPOSE_PYTHON` |
| Orbbec ROS 2 环境 | `vision/foundationpose/install/local_setup.bash` | `FDPOSE_ORBBEC_SETUP` |
| Orbbec 驱动源码 | `third_party/OrbbecSDK_ROS2` | `fetch_vendor_deps.py --with-orbbec` |
| FoundationPose、SAM2 和引擎 | `vision/foundationpose/third_party/`、`models/`、`var/engines/`（相对视觉工程） | 见[视觉部署](docs/spark-deployment.md#视觉验证) |

虚拟环境、原厂 SDK、视觉上游源码、部分权重和驱动构建产物不随 Git 检出。使用 Git LFS 拉取受其管理的模型后，仍需按[部署说明](docs/spark-deployment.md)准备本机依赖。ROS 2、CUDA 和系统驱动仍由目标机提供。

机台专用配置和本地补丁放在 `config/local/`。A7 调试继续通过 `A7_CAN` 传入现场核对的 CAN 接口。相机外参、TCP 偏移和管件配置随分拣流程接入，由主项目管理。

## A7 首次检查

在 Spark 上按 USB 端口核对右臂的当前 CAN 接口，并设为 `A7_CAN`。接口编号会变化。确认臂已失能且接口空闲，再执行下面的命令。接线见 [CAN 映射](docs/hardware-can-map.md)，环境和接口检查见 [Spark 部署与验收](docs/spark-deployment.md#a7-sdk-环境)。

```bash
source /opt/ros/jazzy/setup.bash
A7_PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
: "${A7_CAN:?请先设置已核实的右臂接口}"
"$A7_PY" tools/hardware/arm_probe.py --can "$A7_CAN" --side right
```

检查 TCP、七轴反馈和使能状态。用本次探测获得的位姿，或现场审核过的 TCP 目标，替换下面六个参数后执行预检。`X Y Z` 单位为米，`RX RY RZ` 单位为弧度。

```bash
"$A7_PY" tools/goto_pose.py --can "$A7_CAN" --pose X Y Z RX RY RZ --check-only
```

探测与预检均由 SDK 完成。重复性和回零保持见 [A7 工具说明](tools/README.md)。

## ROS 2 视觉与固定工位分拣

用 `bash scripts/run_foundationpose.sh --check` 检查内部视觉资源，再启动带 `--ros-pose-topic /fdpose/pose` 的 RGB-D 视觉入口，在同机检查 `/fdpose/pose`。该话题使用 `geometry_msgs/msg/PoseStamped`，位姿在相机光学坐标系中。具体命令和管件资产的配置方式见 [Spark 部署与验收](docs/spark-deployment.md#视觉验证)。

视觉桥发布 A7 基座系下同一采集时刻的 TCP 候选和管件原点。独立的抓取程序可在 MuJoCo 中运行，也可使用现场标定的配置驱动右 A7/O6 在静止工位提管、验证并放回。实机入口默认预检，显式传入 `--execute` 才进入动作阶段。[运行方式与现场配置](src/pipe_sorting/README.md)

## A7 + O6 MuJoCo 抓取仿真

仿真基线使用外部参考工程中的 A7 + O6 + DN110 场景，不使用面向 AR5 的 `linker-sim-mujoco`。先用 `python3 tools/fetch_vendor_deps.py --sim-only --with-sim-reference` 拉取固定提交的参考模型，再将 `A7_O6_MJCF` 指向 `third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml`；模型包含自己的网格文件。参考工程声明其来源资产许可仍待确认，因此在许可确认前只作为本地研究资产，不复制进本仓库或公开分发。

仿真运行在独立 MuJoCo Python 环境；用 `--sim-only --with-sim-reference` 获取模型时不会拉取 A7/O6 硬件 SDK，也不会打开 CAN。场景目前是桌面上的 DN110 自由物体，**还没有传送带、移动目标预测或通用 MuJoCo 控制桥**；固定初始位姿的抓取序列见下。完整阶段划分、接口边界和启动检查见 [仿真架构与控制路线](docs/simulation-architecture.md)。

```bash
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
SIM_PY="$PWD/.venvs/linkerbot-mujoco/bin/python"
"$SIM_PY" tools/sim/inspect_mujoco_model.py --model "$A7_O6_MJCF"
"$SIM_PY" -m mujoco.viewer --mjcf="$A7_O6_MJCF"
```

模型加载后可用 `tools/sim/grasp_sim.py` 在无显示环境跑完整的接近 → 合手 → 提起序列，并输出验证证据：

```bash
"$SIM_PY" tools/sim/grasp_sim.py --model "$A7_O6_MJCF"
```

脚本从参考工程的 `HOME_LEFT` 复位姿态开始；MJCF 原始零位的左臂垂在桌沿下方，直接插值到预抓取位会把 L7 扫进桌面。2026-12-03 在本机 Windows（Python 3.12.14、MuJoCo 3.17.0）通过：提起 0.102 m、离桌间隙 0.090 m、倾角 12.6°、拇指 3.84 N / 四指 4.50 N、保持 0.4 s。这是单一固定初始位姿的烟雾检查，不代表随机位姿、质量/摩擦扰动或实机抓取效果。

以上都是固定初始位姿的检查；后续以 TCP 目标为上层动作，通过 IK 与关节控制驱动模型，再加入传送带和带延迟/噪声的位姿回放。此仿真验证不等于实机运动或抓取验收。

## 灵巧手 O6

手用独立的 `linkerbot-hand` SDK，与机械臂共用 `linkerbot-transport`，可装进同一个 venv。拉取时加 `--with-hand`：

```bash
python3 tools/fetch_vendor_deps.py --with-hand
```

只读核对与绝对指位测试见 [Spark 部署说明](docs/spark-deployment.md#灵巧手-o6)。手的接口按 USB 端口单独核对，`tools/hardware/hand_probe.py --can` 只扫指定总线。固定工位抓取通过 O6 读取夹持时的指位和电流。

## 可选 ROS 2 关节驱动

需要关节话题、关节目标流或驱动服务时，先从工作区根目录运行 `python3 tools/fetch_vendor_deps.py --with-ros2`。在已安装 A7 SDK 和 CAN 通信库的 Python 环境内运行系统 `colcon`，用 `--base-paths third_party/linkerbot-arm-ros2 --packages-select linker_arm_ros2` 限定构建范围。原厂说明在 `third_party/linkerbot-arm-ros2/README_zh.md`。同一 CAN 接口只由一个控制进程占用。启动前核对臂侧和 CAN 映射，并使用 `auto_enable: false` 做首次检查。
