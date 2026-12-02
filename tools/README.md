# A7 测试指令

```bash
ssh spark
cd ~/linkerbot_ws
source /opt/ros/jazzy/setup.bash
PY=$HOME/.venvs/linkerbot-arm-jazzy/bin/python
```

必须 `source` ROS：venv 是 `--system-site-packages`，pinocchio 只在
`/opt/ros/jazzy/lib/python3.12/site-packages`，不 source 会在 A7 构造时报
`ArmKinetix requires Pinocchio`。

can0 右臂 / can1 左臂 / can2 左手 / can3 右手。一个口只能一个进程，先 `pgrep -af arm_node`。

一次只粘一条指令，不要多行连发，也不要把 python 代码粘进 bash。

## CAN 拉起

```bash
for i in 0 1 2 3; do sudo ip link set can$i type can bitrate 1000000; sudo ip link set can$i up; done
ip -br link show | grep can
```

## 阶段 0 只读

```bash
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/arm_probe.py --can can0 --side right
```

使能全 False、KP 15、力矩 0、反馈新鲜 True。

## 阶段 1 使能下垂

清空臂下方、移开灵巧手、人站急停旁。

```bash
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/arm_probe.py --can can0 --side right --enable-test --countdown 10
```

位置变化 < 5 mm 退出 0，否则退出 4。

实测：0.074 mm，通过。使能后力矩反馈恒为 0，判到位只能靠位置和速度。

## 阶段 2 单关节

```bash
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/jog_joint.py --joint 7 --delta 0.05
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/jog_joint.py --joint 7 --delta -0.05
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/jog_joint.py --joint 6 --delta 0.05 --velocity 0.1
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

下面是 2026-12-01 实测可用的真实数值（x 加 2 cm），可以直接粘：

```bash
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --velocity 0.2 --acceleration 2
```

实测预检：IK 位置误差 0.079 mm，关节最大位移 0.052 rad。

换目标时先跑 `tools/arm_probe.py` 读当前 TCP，再把 6 个数替换掉。**模板里的 `X Y Z RX RY RZ` 是占位符，直接粘会报 `invalid float value: 'X'`。**

关节最大位移 < 0.3 rad（超过自动拒绝），到位 < 2 mm。

## 阶段 4 重复性

同一目标跑 N 次，记 `get_pose()` 的 max / RMS。`tools/repeat_pose.py`
默认离开点 = 启动时位姿，每轮 离开点 → 目标，静止后读 `get_pose()`。

```bash
$PY tools/repeat_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --check-only
$PY tools/repeat_pose.py --pose 0.0042 -0.1917 0.7134 0.3778 -0.0612 3.0744 --repeat 20 --csv tools/repeat.csv
```

注意：`repeat_pose.py` 目前写死右臂（`side="right"`），左臂需先加 `--side`。

## 阶段 5 复位 + 力矩保持

`tools/home_goto_hold.py`：复位（关节空间回零）→ 可选到 TCP 位姿 → 保持使能
（位置环顶住重力，不主动失能）。复位会大角度转 J3/J5（TCP 扫掠只有几 cm，
属于近奇异自运动），脚本先离线采样 TCP 轨迹做双门槛检查。

```bash
# 只读预检，不动臂
$PY tools/home_goto_hold.py --can can0 --side right --no-goto --check-only

# 右臂：复位 → 一直保持；左臂换成 --can can1 --side left
$PY tools/home_goto_hold.py --can can0 --side right --no-goto --hold-forever --stop-file tools/.hold_stop

# 复位 → 到指定 TCP 位姿 → 一直保持
$PY tools/home_goto_hold.py --can can0 --side right --pose X Y Z RX RY RZ --hold-forever --stop-file tools/.hold_stop

# 停止（工具每 0.05 s 查一次，优雅失能）
touch tools/.hold_stop
```

要点：

- 一台臂一个进程；双臂可同时，can0/can1 各一个进程。
- `--hold-forever` 有 1 h 硬上限（`--max-hold-seconds`）；Ctrl+C / SIGTERM 也会走
  `finally` 失能。进程被 SIGKILL 则不会失能，异常退出立刻拍急停。
- 复位/到位后默认先稳定 3 s 再计漂移（`--hold-settle-seconds`），否则会把末段
  整定算成漂移（2026-12-02 右臂就因此记到 6.19 mm 假漂移）。
- 使能后力矩反馈恒为 0，保持效果只能看位置漂移 + 使能位。
- `--side` 必须和 CAN 口对应：can0=right(51-57) / can1=left(61-67)，否则启动发现报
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
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose 0.02 -0.19 0.735 0.52 0 3.03      # 默认 can0
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose ... --tcp 0 0 0.15                  # 装手后的 TCP 偏移
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose ... --seed 0 0.3 0 1.2 0 0.6 0      # 固定 IK 初值
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose ... --max-joint-delta 0.1           # 更严的位移门禁
$HOME/.venvs/linkerbot-arm-jazzy/bin/python tools/goto_pose.py --pose ... --home                          # 先回零
```

位姿：米 + 弧度，URDF 基座坐标系，外旋 ZYX。

退出码：0 到位 / 2 参数或 IK / 3 运动异常 / 4 未静止或超差 / 5 连接失败 / 130 中断。

## 安全

- 无碰撞检测，`emergency_stop()` 是软件停
- `move_p` 末端不保证直线
- `move_*` 返回是估算时长，不是到位
- 不要无人运行；`--hold-forever` 后台保持时必须留停止文件 / 1 h 上限兜底
- 复位（回零）是关节空间插值，末端不保证直线；双臂同时上电前确认供电余量
