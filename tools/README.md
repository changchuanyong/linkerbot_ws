# A7 调试工具

目录布局：

- `hardware/` — 硬件诊断入口：`hw_check.py`（单文件零依赖，可拷走）、`arm_probe.py`、`hand_probe.py`、`hand_close.py`
- `teach/` — 拖动示教录制/回放：`record_drag_state.py`、`replay_drag_state.py`
- `sim/` — 仿真：`grasp_sim.py`、`inspect_mujoco_model.py`
- 根目录 — 抓取/运动/视觉/标定工具，以及共享基础设施 `can_identity.py`、`workspace_sdk.py`、`runlog.py`
- shell 脚本在仓库顶层 `scripts/`（`init_can.sh` 等）

相机、手眼标定与管件抓取工具见 [Spark 工具说明](README.spark.md)。工具入口默认把运行记录写到 `var/log/`，见[运行日志与抓取轨迹](../docs/logging.md)。

在 Spark 的工作区根目录加载 Jazzy 和 A7 SDK 环境。按 USB 路径核对 [CAN 接线与接口](../docs/spark-deployment.md#核对右臂接口)，再设置 `A7_CAN`。同一条 CAN 总线由一个控制进程使用。

```bash
source /opt/ros/jazzy/setup.bash
PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
: "${A7_CAN:?请先设置已核实的 CAN 接口}"
```

`source` 提供 SDK 需要的系统 Pinocchio。阶段 1、2、3 的运动命令和阶段 4、5 的实机测试需现场确认后逐条运行。旋转和平移单位分别为弧度和米。

## 阶段 0 只读

```bash
"$PY" tools/hardware/arm_probe.py --can "$A7_CAN" --side right
```

使能全 False、KP 15、力矩 0、反馈新鲜 True。

## 阶段 1 使能下垂

清空臂下方、移开灵巧手、人站急停旁。

```bash
"$PY" tools/hardware/arm_probe.py --can "$A7_CAN" --side right --enable-test --countdown 10
```

位置变化 < 5 mm 退出 0，否则退出 4。

实测：0.074 mm，通过。使能后力矩反馈恒为 0，判到位只能靠位置和速度。

## 阶段 2 单关节

```bash
"$PY" tools/jog_joint.py --can "$A7_CAN" --joint 7 --delta 0.05
"$PY" tools/jog_joint.py --can "$A7_CAN" --joint 7 --delta -0.05
"$PY" tools/jog_joint.py --can "$A7_CAN" --joint 6 --delta 0.05 --velocity 0.1
```

顺序 J7 → J6 → J5 → … → J3 最后。偏差 < 0.01 rad 退出 0，否则退出 4。

一次只跑一条：三条连发会连续使能/失能三次。

首次实测（没有静止判定，move_j 返回立刻读角）：

| 指令 | 实测 | 偏差 |
| --- | --- | --- |
| J7 +0.05 | +0.0421 | 0.0079 |
| J7 -0.05 | -0.0420 | 0.0080 |
| J6 +0.05 | +0.0448 | 0.0052 |

方向正确、正负对称，但只走到指令的 84%–90%，原因是 `move_j` 返回只代表估算时长到了。
`jog_joint.py` 已加静止判定（连续 3 次速度 < 0.1 rad/s）再读角，输出 `静止判定：是`。
加了之后仍系统性偏短，就提高位置环 KP。

## 阶段 3 TCP 微动

以下目标来自 2026-12-01 的右臂实测。先根据当前 TCP 和现场情况核对目标，再执行预检。

```bash
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --velocity 0.2 --acceleration 2
```

实测预检：IK 位置误差 0.079 mm，关节最大位移 0.052 rad。

换目标时先跑 `tools/hardware/arm_probe.py` 读当前 TCP，再把 6 个数替换掉。**模板里的 `X Y Z RX RY RZ` 是占位符，直接粘会报 `invalid float value: 'X'`。**

关节最大位移 < 0.3 rad（超过自动拒绝），到位 < 2 mm。

## 阶段 4 重复性

同一目标跑 N 次，记 `get_pose()` 的 max / RMS。`tools/repeat_pose.py`
默认离开点 = 启动时位姿，每轮 离开点 → 目标，静止后读 `get_pose()`。

```bash
"$PY" tools/repeat_pose.py --can "$A7_CAN" --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only
"$PY" tools/repeat_pose.py --can "$A7_CAN" --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --repeat 20 --csv tools/repeat.csv
```

注意：`repeat_pose.py` 目前写死右臂（`side="right"`），左臂需先加 `--side`。

## 阶段 5 复位 + 力矩保持

`tools/home_goto_hold.py`：复位（关节空间回零）→ 可选到 TCP 位姿 → 保持使能
（位置环顶住重力，不主动失能）。复位会大角度转 J3/J5（TCP 扫掠只有几 cm，
属于近奇异自运动），脚本先离线采样 TCP 轨迹做双门槛检查。

```bash
# 只读预检，不动臂
"$PY" tools/home_goto_hold.py --can "$A7_CAN" --side right --no-goto --check-only

# 右臂：复位 → 一直保持（左臂需核实其接口并使用 --side left）
"$PY" tools/home_goto_hold.py --can "$A7_CAN" --side right --no-goto --hold-forever --stop-file tools/.hold_stop

# 复位 → 到指定 TCP 位姿 → 一直保持
"$PY" tools/home_goto_hold.py --can "$A7_CAN" --side right --pose X Y Z RX RY RZ --hold-forever --stop-file tools/.hold_stop

# 停止（工具每 0.05 s 查一次，优雅失能）
touch tools/.hold_stop
```

要点：

- 一台臂一个进程，双臂分别使用各自已核实的 CAN 接口。
- `--hold-forever` 有 1 h 硬上限（`--max-hold-seconds`）；Ctrl+C / SIGTERM 也会走
  `finally` 失能。进程被 SIGKILL 则不会失能，异常退出立刻拍急停。
- 复位/到位后默认先稳定 3 s 再计漂移（`--hold-settle-seconds`），否则会把末段
  整定算成漂移（2026-12-02 右臂就因此记到 6.19 mm 假漂移）。
- 使能后力矩反馈恒为 0，保持效果只能看位置漂移 + 使能位。
- `--side` 必须和实物对应，右臂 ID 为 `51–57`，左臂 ID 为 `61–67`。臂侧或接口错误时可能出现
  `did not respond during startup discovery`。

实测（2026-12-02，双臂同时保持，完整记录见 `tools/log`）：

| | 右臂 can0 | 左臂 can1 |
| --- | --- | --- |
| 复位后关节离零 | 0.0038 rad | 0.0036 rad |
| 保持漂移（稳定后） | 0.04–0.15 mm | 0.04–0.17 mm |
| 保持时长 | 155.6 s | 63.7 s |
| 温度 | 28.9→29.0°C | 28.2→28.3°C |
| 使能丢失 | 0 | 0 |
| 失能后 TCP 变化 | x +1.5 mm / ry -0.4° | x +12 mm / ry -3.0° |

## goto_pose 常用

```bash
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose 0.02 -0.19 0.735 0.52 0 3.03
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose ... --tcp 0 0 0.15                  # 装手后的 TCP 偏移
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose ... --seed 0 0.3 0 1.2 0 0.6 0      # 固定 IK 初值
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose ... --max-joint-delta 0.1           # 更严的位移门禁
"$PY" tools/goto_pose.py --can "$A7_CAN" --pose ... --home                          # 先回零
```

位姿：米 + 弧度，URDF 基座坐标系，外旋 ZYX。

退出码：0 到位 / 2 参数或 IK / 3 运动异常 / 4 未静止或超差 / 5 连接失败 / 130 中断。

## 阶段 6 灵巧手 O6

`tools/hardware/hand_probe.py` 用独立的 `linkerbot-hand` SDK，按 `--can` 只扫指定总线，不碰机械臂接口。安装见 [Spark 部署说明](../docs/spark-deployment.md#灵巧手-o6)。

```bash
# 只读：身份 + 关节角 + 故障字节
"$PY" tools/hardware/hand_probe.py --can "$HAND_CAN"

# 绝对指位再恢复（手指会动，先清空手部周围）
"$PY" tools/hardware/hand_probe.py --can "$HAND_CAN" --close-test --percent "${HAND_TARGET_PERCENT:?请填写已核对的绝对目标指位}"
```

手没有使能/失能，通电即保持位置。`--close-test` 先倒计时再下发百分比角，稳定后读回，然后恢复起始角；起始角缺百分比表示时跳过恢复并退出 `4`，手指会停在闭合位置。退出码：`0` 成功 / `2` 参数或未装 SDK / `3` 通信或指令失败 / `4` 读取失败或无法恢复 / `5` 发现失败 / `130` 中断。

O6 的抓取力度、合手时序和不停带方案均未验证，分拣流程不要调用。

## 安全

- 无碰撞检测，`emergency_stop()` 是软件停
- `move_p` 末端不保证直线
- `move_*` 返回是估算时长，不是到位
- 不要无人运行；`--hold-forever` 后台保持时必须留停止文件 / 1 h 上限兜底
- 复位（回零）是关节空间插值，末端不保证直线；双臂同时上电前确认供电余量

## MuJoCo A7/O6 模型烟雾检查

此脚本只加载并枚举 A7+O6+DN110 MJCF，不推进仿真、不写执行器输入，也不连接 CAN。MuJoCo 必须安装在单独的仿真 Python 环境中。

```bash
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
SIM_PY="$PWD/.venvs/linkerbot-mujoco/bin/python"
"$SIM_PY" tools/sim/inspect_mujoco_model.py --model "$A7_O6_MJCF"
"$SIM_PY" -m mujoco.viewer --mjcf="$A7_O6_MJCF"
```

模型加载通过不代表关节控制、碰撞接触或抓取效果已验证。

## MuJoCo 抓取序列烟雾检查

`tools/sim/grasp_sim.py` 在固定场景、固定初始位姿下跑完整的接近 → 合手 → 提起序列，打印提起高度、离桌间隙、倾角、速度、拇指/四指/桌面力和保持时间。只导入 MuJoCo，不连接 CAN 或实机 SDK。

```bash
export A7_O6_MJCF="$PWD/third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml"
SIM_PY="$PWD/.venvs/linkerbot-mujoco/bin/python"
"$SIM_PY" tools/sim/grasp_sim.py --model "$A7_O6_MJCF"
```

退出码：`0` 通过 / `1` 序列失败（碰撞、未形成夹持或提起不达标）/ `2` 模型或 MuJoCo 缺失。

MJCF 原始零位的左臂低于桌沿，关节空间插值会把 L7 扫进桌面；`pipe_sorting.mujoco_grasp` 因此在加载时把左臂置为参考工程的 `HOME_LEFT` 复位姿态，之后全部运动仍由力矩执行器推进。同一序列也收在 `src/pipe_sorting/test/test_mujoco_grasp.py`，没有 MuJoCo 环境时自动跳过。
