# A7/O6 桌面抓取

`grasp` 运行一次接近、下探、夹持、抬升和验证。MuJoCo 使用参考场景的左臂。实机使用右臂、右手和固定相机，在同一静止工位完成抓取和原位回放。两个后端共用阶段控制，分别使用各自的 TCP、关节映射和成功判据。运行记录和实机抓取轨迹默认写入 `log/`，见[运行日志与抓取轨迹](../../docs/logging.md)。

## 静态抓取快速上手

完整流程：**填配置 → 起视觉 → 起桥 → 预检 → 执行 → 看结果**。在 Spark 工作区根目录操作，实机固定工位用右臂/右手。

**1. 准备配置（仅首次）**

```bash
mkdir -p config/local
cp -n src/pipe_sorting/config/grasp.example.json config/local/grasp.json
```

按下方[配置表](#配置实机固定工位)填写 `grasp.json`（执行器 `hardware`/`observation` 节 + 位姿桥 `bridge` 节）。结构示例（**所有数值必须按现场实测替换**，核验完成前保持 `stationary_fixture_validated: false`）：

```json
{
  "stationary_fixture_validated": true,
  "hardware": {
    "arm_side": "right", "hand_side": "right",
    "arm_can": "can_right_arm", "hand_can": "can_right_hand",
    "hand_serial": "实测 O6 序列号",
    "tcp_offset_m": [0, 0, 0],
    "workspace_min_m": [0.2, -0.4, 0.0],
    "workspace_max_m": [0.6, 0.4, 0.5],
    "pregrasp_offset_m": [0, 0, 0.06],
    "lift_height_m": 0.08,
    "hand_open_percent": [90, 40, 90, 90, 90, 90],
    "hand_close_percent": [25, 40, 25, 25, 25, 25],
    "hand_current_limits_raw": [40, 40, 40, 40, 40, 40],
    "contact_current_rise_raw": 5,
    "contact_gap_percent": 4
  },
  "observation": {
    "candidate_topic": "/pipe_sorting/candidate_tcp",
    "target_topic": "/pipe_sorting/target_base",
    "min_lift_m": 0.05,
    "position_tolerance_m": 0.005,
    "angle_tolerance_rad": 0.12,
    "lateral_tolerance_m": 0.02
  }
}
```

视觉桥参数在 `grasp.json` 的 `bridge` 节，需标定 `base_from_camera` 与 `target_from_tcp` 并设 `calibration_validated: true`，见[配置实机固定工位](#配置实机固定工位)。

**2. 启动视觉**

```bash
bash scripts/run_foundationpose.sh --ros-pose-topic /fdpose/pose
```

**3. 预检（不运动）**

```bash
bash scripts/start_fixed_grasp.sh
```

脚本自动加载环境、校验 profile 已核验、从 `bridge` 节生成 ROS 参数文件（`log/pose_bridge_params_*.yaml`）、启动只读位姿桥并等待目标话题就绪，然后运行预检；退出时自动收掉桥。成功输出 `preflight_only`、目标位姿和规划摘要。桥日志在 `log/pose_bridge_*.log`。配置路径可用 `FIXED_GRASP_CONFIG` 覆盖。确认日志里实际使用的规划器（默认 cuRobo，失败自动回退 SDK）：

```bash
grep -h '"planner"' log/runs/*/trajectories/*/plan.jsonl | tail -1
```

出现 `planner_fallback` 事件时查看原因（无 GPU、worker 超时、校验不过等）：

```bash
grep -rh planner_fallback log/runs/*/events-*.jsonl | tail -3
```

**4. 执行（现场监护，急停在手边）**

```bash
bash scripts/start_fixed_grasp.sh --execute
```

执行前确认：右臂在已知起始姿态、PP 位置模式、驱动使能正常；退出其他占用 CAN 的程序；工作区无人、桌沿/夹具/另一条手臂无干涉。

**5. 看结果**

成功输出 `verified` 与各阶段测量值；失败返回非零，先看 `failed_stage`、`error`、`abort_error`。轨迹与结果在 `log/runs/<run>/trajectories/<attempt>/`（`plan.jsonl`、`execution.tlog`、`result.json`）。中断或失去反馈时先接稳悬空工件再接手，见文末安全说明。

## 运行 MuJoCo

在工作区根目录运行。仿真 Python 环境需要 MuJoCo 3.17.0。

```bash
python3 tools/fetch_vendor_deps.py --sim-only --with-sim-reference
export PYTHONPATH="$PWD/src:$PWD/src/pipe_sorting${PYTHONPATH:+:$PYTHONPATH}"
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
"$PWD/.venvs/linkerbot-mujoco/bin/python" -m pipe_sorting.grasp sim
```

仿真从 `HOME_LEFT` 开始，通过力矩执行器接近并夹住管口。在连续 0.4 秒内，检查自由管件上升至少 50 mm、算得的底部间隙至少 8 mm、倾角小于 30°、速度小于 0.2 m/s、拇指及对侧手指均有接触力，而且桌面支撑力不超过 0.01 N。结果输出到标准输出。原入口 `tools/sim/grasp_sim.py` 仍输出原格式的测量值。

## 配置实机固定工位

工位内放一件直立 DN110。相机与桌面固定，右臂 SDK 的 `Base_Link` 正 Z 方向向上。验证相机能在张手、下探、抬升和回放时继续看到同一件管件。现场需核定从起始姿态到预抓、下探和抬升的整臂扫掠空间。程序检查 TCP 工作区和关节路径，现场仍须排除桌沿、夹具、另一条手臂等碰撞风险。移动带上的工件需要单独的拦截控制。

```bash
mkdir -p config/local
cp -n src/pipe_sorting/config/grasp.example.json config/local/grasp.json
```

**视觉桥**使用 `grasp.json` 的 `bridge` 节（启动脚本据此生成 ROS 参数文件）。配置实际 `expected_camera_frame`、经过测量的 `base_from_camera` 和工件中心到抓取 TCP 的 `target_from_tcp`，两组矩阵都按行展开为 16 个数，平移单位为米。现场复核方向和单位后设置 `calibration_validated: true`。抓取执行期间使用 `base_frame: Base_Link` 和 `arm_ik_precheck: false`。独立使用桥做只读 IK 时才开启该选项并提供 `can_interface`、`arm_tcp_offset_m`。

**实机执行器**使用同一份 `grasp.json` 的 `hardware` / `observation` 节。示例中的空值需要按现场数据填写。

| 配置 | 含义 |
| --- | --- |
| `arm_can`、`hand_can`、`hand_serial` | 按 USB 端口和设备身份确认不同的右臂、右手总线，并填写 O6 序列号字符串。 |
| `tcp_offset_m` | SDK 法兰到实际抓取 TCP 的平移，与视觉桥设计的抓取点一致。 |
| `workspace_min_m`、`workspace_max_m` | 可用 TCP 空间在基座系的 XYZ 下、上界，覆盖起始点和整条动作路线。 |
| `pregrasp_offset_m`、`lift_height_m` | 预抓相对目标 TCP 的基座系偏移，以及沿基座正 Z 的抬升距离，单位米。 |
| `hand_open_percent`、`hand_close_percent` | O6 六轴的绝对指位，顺序为拇指屈曲、拇指外展、食指、中指、无名指、小指。屈曲轴 0% 为屈曲端，100% 为伸展端。 |
| `hand_current_limits_raw` | 六轴的电流上限，使用 SDK 原始计数。 |
| `contact_current_rise_raw`、`contact_gap_percent` | 相对开手基线的电流增量，以及手指被管壁阻挡时与空合指令的指位差。用该只手的空合与实际夹持读数确定。 |
| `observation.min_lift_m` | 相机必须测到的管件最低抬升量，应大于两倍位置容差，且在指令抬升范围内。另按实测噪声配置位置、角度和横移容差。 |
| `observation.position_tolerance_m`、`angle_tolerance_rad`、`lateral_tolerance_m` | 视觉判定目标静止/抬升/回放到位的位置、角度、横移容差，按实测相机噪声配置。 |
| `ik_backend` | 规划器，`curobo`（默认）或 `sdk`。也可用环境变量 `LINKERBOT_IK_BACKEND` 覆盖。 |
| `max_joint_step_rad` | 相邻路径点最大关节位移（默认 0.25 rad），cuRobo 重采样与连续性检查共用此上限。 |

**规划器**：默认使用 cuRobo 碰撞感知轨迹规划（固定工位世界模型：桌面 + 静态 DN110）。GPU worker 运行在独立 venv，默认路径 `~/curobo-venv/bin/python`，可用 `LINKERBOT_CUROBO_PY` 指定。cuRobo 结果须通过全路径碰撞/限位/FK 校验，并在执行侧与 SDK 正运动学交叉核对、按 `max_joint_step_rad` 检查连续性；任一环节失败（含无 GPU、worker 超时）自动回退 SDK 多初值 IK，并在运行日志记录 `planner_fallback` 原因。`planner` 事件与计划元数据标明实际使用的规划器。传送带动态抓取（`tools/grasp_pipe.py`）不受影响，仍用 SDK IK。

完成核验后将 `stationary_fixture_validated` 设为 `true`。右臂须处于已知起始姿态，执行前由现场操作者检查驱动状态、确认 PP 位置模式并使能。抓取进程独占两路 CAN，退出其他驱动、探测脚本和控制程序。物理急停应在操作者手边。[安装固定 SDK 和核对接线](../../docs/spark-deployment.md)

## 在 Spark 上运行

推荐直接用 `scripts/start_fixed_grasp.sh`（预检）或 `scripts/start_fixed_grasp.sh --execute`（执行），它自动完成环境加载、位姿桥启停和话题等待。以下为手动等价流程，用于调试或单独运行桥。

从工作区根目录运行 `bash scripts/run_foundationpose.sh --ros-pose-topic /fdpose/pose` 启动内置视觉，先确认 `/fdpose/pose` 的光学帧、源时间戳及管件中心定义。桥与抓取程序使用同一 ROS 域和时钟，并在两个终端中各自加载下面的环境。

```bash
# 从当前工作区根目录执行
source /opt/ros/jazzy/setup.bash
A7_PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
export PYTHONPATH="$PWD/src:$PWD/src/pipe_sorting:$PWD/third_party/linkerbot-arm-python/src:$PWD/third_party/linkerbot-hand-python/src:$PWD/third_party/linkerbot-transport/src${PYTHONPATH:+:$PYTHONPATH}"
```

第一个终端运行只读视觉桥。参数文件由启动脚本从 `grasp.json` 的 `bridge` 节生成，手动运行时复用最近一次生成的文件：

```bash
"$A7_PY" -m pipe_sorting.pose_bridge --ros-args --params-file "$(ls -t log/pose_bridge_params_*.yaml | head -1)"
```

第二个终端从实时视觉获取稳定的目标并预检全程 IK、设备身份和反馈。

```bash
"$A7_PY" -m pipe_sorting.grasp hardware --config config/local/grasp.json
```

预检成功输出 `preflight_only`、目标位姿和规划摘要。现场确认可运动后，执行命令会重新采集、预检，再下发动作。

```bash
"$A7_PY" -m pipe_sorting.grasp hardware --config config/local/grasp.json --execute
```

桥将同一采集时刻的 TCP 和管件中心分别发布到 `/pipe_sorting/candidate_tcp` 和 `/pipe_sorting/target_base`。夹持需要拇指和至少一根对侧手指的反馈。抬升后，相机用新采集的稳定帧测量管件中心的高度与横移。原位回放后重新观测管件，再开手并撤至预抓位置。一次成功循环输出 `verified`、阶段和测量值。

失败返回非零状态。运行中断或失去反馈时，应先查看 `failed_stage`、`error` 及可能的 `abort_error`。A7 的软件停止依赖 CAN；通信故障时需要现场急停和支撑。已夹持的管件可能仍悬空，应先接稳工件。现场核对驱动使能状态及 SDK 设置的速度、加速度和手指电流限值后再接手。
