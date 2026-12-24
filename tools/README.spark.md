# Spark 调试、标定与管件抓取

```bash
# 在开发机上先 ssh spark；以下命令都在 spark 上执行
# 进入当前 linkerbot_ws 工作区根目录
source /opt/ros/jazzy/setup.bash
```

当前工具从本工作区的 `third_party/` 导入 SDK，解释器与相机驱动的准备步骤见 [Spark 部署](../docs/spark-deployment.md)。从旧目录迁移时请重新确认 `camera_calibration/calibration.json` 和 `Log/` 中的轨迹与当前设备匹配。

必须 `source` ROS：venv 是 `--system-site-packages`，pinocchio 只在
`/opt/ros/jazzy/lib/python3.12/site-packages`，不 source 会在 A7 构造时报
`ArmKinetix requires Pinocchio`。

下面每条命令都写全解释器路径 `$PWD/.venvs/linkerbot-arm-jazzy/bin/python`，
单条粘贴即可执行；每个新终端先跑上面的 `source`。

下方示例按 can0 右臂 / can1 左臂 / can2 左手 / can3 右手编写。编号可能变化，每次按 [CAN 映射](../docs/hardware-can-map.md) 核实。`goto_pose` 只用 can0/can1；
一个口只能一个进程，先 `pgrep -af '[a]rm_node|[t]ools/'`（方括号避免匹配到 pgrep 自己）。

一次只粘一条指令，不要多行连发，也不要把 python 代码粘进 bash。

## CAN 检测

```bash
for i in 0 1 2 3; do sudo ip link set can$i down; sudo ip link set can$i type can bitrate 1000000; sudo ip link set can$i up; done
ip -br link show | grep can
```

先 `down` 是为了重复执行也不报错；跑之前确认没有控制进程占用（见上面的 `pgrep`）。
`--side` 必须和 CAN 口对应：can0=right(51-57) / can1=left(61-67)，否则 A7 构造时报
`did not respond during startup discovery`。

## 只读当前位姿

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --current
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --can can1 --side left --current
```

输出当前 TCP 和 7 个关节角，不使能、不运动；换目标时先跑这条。

## 预检

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --pose 0.0442 -0.1710 0.7131 0 0 0 --check-only
```

当前复位位姿下实测：IK 位置误差 0.039 mm，关节最大位移 0.090 rad；只解 IK，不动臂。

## 运动

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --pose 0.0442 -0.1710 0.7131 0 0 0
```

目标 = 复位位姿 TCP x 加 2 cm（0.0242 → 0.0442），y/z/rx/ry/rz 不变。
到位判据：位置 < 2 mm、姿态 < 0.02 rad；关节最大位移超过 0.3 rad 会直接拒绝。

如果臂不在复位位姿，同一目标可能需要 > 0.3 rad 的关节位移，脚本会报
`拒绝运动：关节最大位移 ... 超过上限 0.300 rad`（exit 2）。先 `--current` 看当前位姿，
必要时加 `--max-joint-delta 0.4`（会打印跨构型警告），或先回零/分段接近。

## 左臂

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --can can1 --side left --pose 0.0425 0.171 -0.504 0 0 0 --check-only
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --can can1 --side left --pose 0.0425 0.171 -0.504 0 0 0
```

左臂零位 TCP 是 `(0.0225, 0.171, -0.504)`，目标同样是 x 加 2 cm；
按当前左臂位姿预检 0.059 mm / 0.101 rad。`--can`、`--side` 必须成对给。

## 装手后的 TCP 偏移

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/goto_pose.py --pose 0.0442 -0.1710 0.8631 0 0 0 --tcp 0 0 0.15
```

`--tcp DX DY DZ` 是末端到实际 TCP 的偏移（米）；装 15 cm 手时 TCP 目标 z 比腕部高 0.15 m。

## 位姿约定

米 + 弧度，URDF 基座坐标系，外旋 ZYX（先 rz、再 ry、最后 rx）。
零位附近 IK 对微小姿态很敏感：目标姿态先用 `0 0 0`；换位置时用 `--current` 读 x/y/z，
只改位置三个数，不要直接粘 `--current` 输出里的姿态小数。

## 常用参数

| 参数 | 说明 |
| --- | --- |
| `--can` | CAN 接口，默认 can0 |
| `--side` | left / right，默认 right |
| `--tcp DX DY DZ` | 末端到 TCP 偏移，米 |
| `--velocity` / `--acceleration` | 默认 0.5 rad/s / 5.0 rad/s² |
| `--max-joint-delta` | 默认 0.3 rad，超过拒绝运动 |
| `--tol` / `--rot-tol` | 默认 2 mm / 0.02 rad |
| `--seed` | 固定 IK 初值（7 个关节角） |
| `--home` | 使能后先回零，再到目标 |
| `--check-only` | 只解 IK，不动臂 |
| `--current` | 只读当前 TCP / 关节，不运动 |

退出码：0 到位 / 2 参数或 IK / 3 运动异常 / 4 未静止或超差 / 5 连接失败 / 130 中断。

## 安全

- 无碰撞检测，`emergency_stop()` 是软件停
- `move_p` 末端不保证直线
- `move_*` 返回是估算时长，不是到位
- 不要无人运行；`--home` 是关节空间回零，末端不保证直线



source /opt/ros/jazzy/setup.bash
source "$PWD/vision/foundationpose/install/local_setup.bash"
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand.py --serial CP2C5630002S --tag-size 0.040 --can can0 --side right --check-only

## FoundationPose 管件视觉识别

工作区的独立视觉入口默认选择 DN110-U009（中财PVC110直弯）。`plan_pipe_grasp.py` 和 `grasp_pipe.py` 默认使用 FoundationPose 从当前 RGB-D 帧估计 U009 位姿，经固定坐标变换接入抓取库与 IK。

```bash
bash scripts/run_foundationpose.sh --check
bash scripts/run_foundationpose.sh --frames 0
```

`--perception rgbd-cad` 可在抓取脚本中选择原有视觉流程。坐标定义和调用说明见 `vision/README.md`。

## 相机 RGB-D 预览与眼在手外标定

FoundationPose 正在运行并已启动 `/gemini` 相机驱动时，可只预览收到的 RGB 与对齐深度（并排显示；按 `q` / `Esc` 退出；不连接或移动机械臂，也不做 AprilTag 检测）：

```bash
source /opt/ros/jazzy/setup.bash
source "$PWD/vision/foundationpose/install/local_setup.bash"
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand.py --serial CP2C5630002S --no-launch-driver --preview-only
```

要开始标定，去掉 `--preview-only`，增加实际测量的 Tag 黑色方框边长 `--tag-size`、CAN 和臂侧参数。标定窗口同样并排显示 RGB 与注册到 RGB 坐标系的深度图；深度色标固定为 0–2 m。

### 低速调整初始 TCP，让 Tag 进入视野

`goto_pose --pose` 和本脚本的 `--initial-pose X Y Z RX RY RZ` 都是 **URDF 基座坐标系下的 TCP 位姿，位置米、姿态弧度，外旋 ZYX**，不是相机坐标。`--tcp` 偏移必须与读取当前 TCP、后续标定时保持一致。

标定前还不知道相机到基座的外参，因此脚本**不会猜测一个保证可见的目标，也不会让机械臂自动扫视野**。需要在 RGB-D 画面中观察手掌/Tag，指定附近的小幅目标；TCP 点进入视野不代表手掌上的 Tag 完整可见，还要检查朝向、遮挡和运动余量。

1. 先用上面的 `--preview-only` 看画面；另开终端用 `goto_pose.py --current` 读取对应臂的当前 TCP。
2. 选择靠近当前位姿、整段路径无碰撞风险的初始目标。下面示例用**左臂 can1**，右臂请成对改为 `--can can0 --side right`。先输入自己确认过的六个数（不要输入 `X Y Z ...` 这样的字母）：

   ```bash
   read -r -a START_POSE -p '输入初始 TCP 的 x y z rx ry rz（米/弧度）: '
   "$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand.py --serial CP2C5630002S --can can1 --side left --initial-pose "${START_POSE[@]}" --initial-pose-only --check-only

  
   ```

   带 `--initial-pose` 的 `--check-only` **只连接机械臂、预检这个目标的 IK**，不连接相机、不使能、不运动，也不验证可见性或后续标定轨迹。

3. 预检通过且人工确认路径安全后，在同一终端去掉 `--check-only`，低速预定位并显示 RGB-D：

   ```bash
   "$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand.py --serial CP2C5630002S --no-launch-driver --can can1 --side left --initial-pose "${START_POSE[@]}" --initial-pose-only
   ```

   输入 `MOVE` 才会使能、运动；会按最新反馈重新解 IK。到位后显示 RGB-D，不做 AprilTag 检测、不做标定，按 `q` / `Esc` 退出。如果 Tag 仍不在画面中，请调整更近的小幅目标后重复预检，而不是盲目加大关节位移上限。退出会失能，**事先做好机械支撑，防止手臂下落**。

4. 确定合适初始目标后，可在一次进程中先预定位、保持使能，再采集标定样本（Tag 尺寸务必实测）。你提供的左臂可见姿态为 `(0.3315, 0.0677, -0.1675, -2.2264, -1.1135, -2.2493)`；若确认该 TCP 配置和 Tag 黑框实测尺寸为 38 mm，可直接运行：

   ```bash
   "$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand.py --serial CP2C5630002S --no-launch-driver --can can1 --side left --initial-pose 0.3315 0.0677 -0.1675 -2.2264 -1.1135 -2.2493 --tag-size 0.038
   ```

   完整标定命令会先到初始位姿、检测起始 Tag，再预检周围采样姿态。预定位前输入一次 `MOVE`。采样目标的默认平移步长为 25 mm，单轴旋转步长为 18°，并受 IK 和关节步长约束。预检会打印可达目标的预计旋转跨度；求解前用实际采集姿态重新计算任意两组之间的最大转角和第二方向激励，分别要求至少 15° 和 8°，附带 `--initial-pose-only` 时仅预定位并预览。

RGB 预览和 AprilTag 检测默认使用 3×3 单帧高斯低通（σ = 0.65 像素），原始 RGB 随标定样本保存。加 `--no-rgb-denoise` 可以切换到原始图像。

如果初始位姿没有识别到 Tag，脚本不会开始后续标定运动：会向电机重新下发当前位置保持指令，并继续显示 RGB-D。调整/重新贴好 Tag 后，在预览窗口按 `r` 重试检测；按 `q` / `Esc` 后还必须在终端明确输入大写 `DISABLE` 才会解除电机保持并退出。输入其他内容会继续保持。**等待期间不要关闭终端、杀进程或断开 CAN**；这是由正在运行的进程持续维持的软件保持，并非断电或进程崩溃时仍有效的机械制动。若左臂已经处于该姿态，也可以省略 `--initial-pose`，直接从当前位置开始。

**速度与边界：**

- 标定脚本的预定位和采样默认均使用 `--velocity 0.10` rad/s（约 5.7°/s）、`--acceleration 1.0` rad/s²（当前 A7 SDK 下限）；速度是关节角速度，不是 TCP 线速度。
- 初始位姿不再因总关节位移超过 `0.30 rad` 而拒绝；默认以 `--initial-step-max-joint-delta 0.20` rad 分段移动，每段等稳定并检查关节反馈。你报告的 `1.284 rad` 会拆成 7 段，而不是一次大跳。
- `--max-joint-delta` 仍默认 `0.30` rad，继续约束后续标定采样点；不会因此放宽自动采样轨迹的单步限制。分段运动仍无碰撞检测，务必先检查全路径并全程看护。
- 直接执行已通过 FK 校验的 IK 关节解，避免 `move_p` 再次解 IK 改变构型；每次运动前重新核对实际关节位移，到位后检查静止与 TCP 误差。到位超差停止，不继续采样。
- 无碰撞检测，关节空间点位运动不保证 TCP 走直线。低速不等于无风险；全程有人看护、准备硬件急停。
- `--no-launch-driver` 仅在已有 `/gemini` 驱动时使用，避免额外启动驱动。`uvc_open -6 / not found` 警告原因仍需另行确认；不能仅凭警告判断有没有收到图像。
- 求解后会打印并保存每个姿态的闭环残差（平移、旋转、PnP 重投影误差），用于定位异常姿态；不要只看总 RMS，也不要仅凭低 PnP 重投影误差判定外参准确。
- **重要限制：**“未识别到 Tag”是正常检测结果，脚本会进入上述保持/重试界面。但若 OpenCV 原生代码再次段错误、Python 进程被强制终止、CAN/驱动断开或设备掉电，Python 无法保证继续发送保持指令；这与正常的 Tag 漏检不同。此前 OpenCV `detectMarkers` 曾出现原生段错误，虽然已调整 legacy detector 参数并通过离线回归测试，仍建议先现场验证预览和检测流程，并全程准备硬件急停与机械支撑。

离线回归测试（不连接相机或 CAN、不运动）：

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" -m unittest discover -s tools/tests -v
```


## 真机管件 RGB-D 抓取 IK 预规划（只读）

`tools/plan_pipe_grasp.py` 订阅 `/gemini/color`、已配准 `/gemini/depth` 和 `CameraInfo`，默认使用 YOLO11m、ConvNeXt、SAM2 与 FoundationPose 估计 DN110-U009 位姿。识别结果通过 `vision/dn110_u009_grasp.json` 转换到抓取库物体坐标系，再与 `T_base_camera` 组合计算 palm pose 和 IK。目标类别、相机 frame、模型校验值及投影/深度验证均需匹配。抓取脚本会自动加载 ROS 2/Orbbec 环境并启动相机，同一 ROS 域内已有驱动时直接复用。默认序列号为 `CP2C5630002S`，默认请求 848×480、30 fps。`--no-launch-driver` 可仅连接已有驱动。

`--perception rgbd-cad` 选择原有的平面分割与 CAD 拟合，其拟合 RMS 默认上限为 3.5 mm。机器人坐标与 palm pose 的准确性同时取决于现场相机外参。脚本仅执行只读规划。

FoundationPose 的 U009 原始姿态可能出现绕目标坐标系 Y 轴 180° 的等价解。`grasp_pipe.py` 默认使用 `--orientation-hypothesis auto`，在前 100 个抓取候选上做只读 A7 IK 探测，在 `raw` 与 `ry180` 中选择可达数更多的假设；可用 `--orientation-hypothesis raw|ry180` 固定假设，或用 `--orientation-probe-limit N` 调整探测数量。若两个假设的 pregrasp 都为 0，应优先检查 `T_base_camera`、臂侧、TCP 和目标是否超出工作空间，而不是直接降低 IK 阈值。

```bash
# source ROS 2，并使用 linkerbot-arm-jazzy venv；相机驱动已运行
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/plan_pipe_grasp.py \
  --camera-name gemini --camera-frame gemini_color_optical_frame \
  --calibration camera_calibration/calibration.json \
  --can can1 --side left --top 10
```

使用 `--perception rgbd-cad` 时，可用 `--support-z` 或 `--belt-bounds X_MIN X_MAX Y_MIN Y_MAX` 添加 A7 base 坐标系下的先验裁剪。IK 通过不代表机械臂路径无碰撞；抓取库中的仿真手指角度也不能直接作为 O6 SDK 命令。自动抓取前还需独立验证外参、TCP/palm 对齐、路径碰撞和真实手指闭合控制。
## 真机管件抓取（自动命令 O6 闭合）

| 入口 | 默认行为 |
| --- | --- |
| `tools/grasp_pipe.py` | FoundationPose，双帧估速，默认 dry-run。用 `--static-scene` 选择单帧。 |
| `scripts/start_grasp_execute.sh` | **内置 `--execute`**，选择 `rgbd-fast`、左臂 can1、左手 can2、+Y 拦截、预览，速度 0.3 rad/s，加速度 2 rad/s²。 |
| `tools/run_grasp_execute.py` | **无参数运行即请求真机执行**。使用工作区 `camera_calibration/calibration.json`，保存预览至 `camera_captures/` 并模拟按 q。到预览时机械臂可能已移动。仅保留作现场调试。 |

1. **预检**　直接运行 `grasp_pipe.py` 仍会启动或复用相机、连接 A7/O6 并检查轨迹。默认使用 `Log/` 中最新修改的 `left_arm_drag_state_*.csv`，也可用 `--start-state-csv` 指定。dry-run 假定机械臂已在 CSV 末端，使用该关节状态求解 IK。外参缺少 `independent_validation_passed=true` 会警告，程序仍会使用该外参。
2. **回放**　执行模式首次在终端确认后即使能，接入 CSV 最近采样点，正向回放到末端，随后开始目标检测。预览中的取消无法撤销回放。
3. **选姿**　默认首轮选 10 个不同姿态的候选，允许失败后扩大搜索。找到首个完整的预抓、抓取、抬升 IK 解就停止。`--candidate-limit 0` 从全库开始，`--ik-search-all` 关闭提前返回，此时 `--ik-shortlist-size` 限制参与最终排序的成功解数，默认 8。
4. **接近与夹持**　预览确认后前往预抓位。CSV 回放与到预抓位使用分段 `move_j`，直接入口默认 0.08 rad/s、1 rad/s²、每步上限 0.20 rad。接近与抬升使用 `move_l`。IK 不检查路径碰撞，现场须监护并能立即急停。
5. **抬升与卸载**　到抓取位自动闭合 O6，默认目标百分比为 `[40, 7, 0, 0, 0, 0]`，速度原始计数为 100。手指停止不代表抓稳。目视核对夹持和间隙后才确认抬升。保持阶段仅在负载已获外部支撑或已取下后输入 `release`，再确认失能。

### 中断/终端关闭后的回零保护

真机执行时可显式加 `--abort-home`。收到 Ctrl-C、SIGHUP（终端关闭）或 SIGTERM 后，如果尚未进入夹持阶段，程序会先急停、以低速分段回到 `--abort-home-joints`（默认 7 个零角度），再关闭使能；如果可能已经夹持管件，则**不会自动回零**，避免掉落，需现场急停和人工接管。SIGKILL、断电或系统崩溃无法由 Python 捕获。零位必须由现场确认无碰撞后才能使用。

```bash
# 只有确认零位回零路径安全后，真机执行才加此选项
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/grasp_pipe.py \
  --can can1 --side left --hand-can can2 --execute --abort-home
```

```bash
# 先只做识别和 IK 预检，不动机器人
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/grasp_pipe.py --can can1 --side left

# 真机执行会使用当前标定外参；请先检查警告/残差、确认路径间隙并确保急停可触达
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/grasp_pipe.py --can can1 --side left --execute
```

## 手动拖拽采集眼在手外标定

`calibrate_eye_to_hand_manual.py` 只读机器人关节反馈，不会切换拖拽模式、使能/失能或发送运动。请先按机器人认可的流程进入拖拽/示教模式。手动拖动并停稳后脚本会自动采一组（Tag 有效且无歧义的 PnP 检测帧累计足够、机械臂关节位置稳定）；两个相差明显的 PnP 姿态解若重投影误差过于接近，该帧会显示歧义提示并跳过；调整 Tag 角度/距离后继续。采够 12 个不同姿态后自动求解。尽量覆盖不同位置和多个旋转轴。输出默认保存在 `camera_calibration/manual_ambiguity_checked/`，不会覆盖正在使用的 `camera_calibration/calibration.json`。检查闭环残差及激励后，再由操作者决定是否替换正式标定。

```bash
source /opt/ros/jazzy/setup.bash
source "$PWD/vision/foundationpose/install/local_setup.bash"
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/calibrate_eye_to_hand_manual.py \
  --serial CP2C5630002S --tag-id 0 --tag-size 0.038 \
  --can can1 --side left --samples 12
```

默认自动采集 12 个不同且静止的姿态并求解。要手动控制采集，在命令末尾加 `--manual-capture`。每次摆好并托稳机械臂后，聚焦 RGB-D 窗口，按 **空格** 或 **Enter** 开始采一组。按键后继续保持姿态，直到终端打印 `[sample]`。超时后可重新按键，默认等待 8 秒（可用 `--capture-timeout` 调整）。采够后自动求解并把结果写入输出目录。两种模式均可用 `q`、`Esc` 或 Ctrl-C 中止。

RGB 预览和 AprilTag 检测默认使用 3×3 单帧高斯低通（σ = 0.65 像素），标定样本保留原始 RGB。加 `--no-rgb-denoise` 可直接使用原始画面检测和预览。

相机已由其他进程启动时加 `--no-launch-driver`。请让标定脚本独占该机械臂 CAN 接口。

### 独立操作：左臂失能

以下命令会关闭使能，不属于上面的只读标定。先核实接口、负载与机械支撑，确保没有其他控制进程占用。

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" - <<'PY'
from linkerbot_arm import A7

arm = A7(side="left", interface_name="can1", world_frame="urdf")
try:
    arm.disable()
    print("左臂电机已失能")
finally:
    arm.close()
PY
```

## IK 姿态约定与失败诊断

抓取规划器的矩阵转 Pose 和 `goto_pose.py` 的姿态误差使用 SDK 相同的小写 `zyx` 外旋约定。URDF 固定关节的 RPY 继续使用其自身的 `Rz @ Ry @ Rx` 定义。单帧规划脚本 `plan_pipe_grasp.py` 默认遍历整个抓取库，`--candidate-limit 40` 可以限制搜索数量。日志分别统计预抓取 IK 失败、抓取 IK 失败和成功候选。

若完整抓取库仍无解，需要核对实际管件位置、腕部方向和 `T_base_camera`。当前名义安装外参及其物理精度元数据可以从选用的 calibration JSON 查看。SDK 位姿转换修正后，使用旧转换生成的眼手标定结果需要重新核对原始样本，当前外参文件未自动重算。

## RGB-D 快速预检

以下示例使用 `grasp_pipe.py` 的 PCA 快速估姿，连接相机、A7 和 O6，需要图形终端与现场轨迹。拦截范围为示例值，单位为米。未传入 `--execute`。

```bash
"$PWD/.venvs/linkerbot-arm-jazzy/bin/python" tools/grasp_pipe.py \
  --perception rgbd-fast \
  --camera-name gemini \
  --camera-frame gemini_color_optical_frame \
  --conveyor-axis y \
  --conveyor-direction 1 \
  --motion-observation-interval 0.15 \
  --max-cross-axis-speed-mm-s 8 \
  --intercept-palm-xy 0.36 0.44 0.04 0.16 \
  --intercept-max-time 20 \
  --candidate-selection diverse \
  --candidate-limit 10 \
  --ik-shortlist-size 8 \
  --fast-yaw-hypothesis auto \
  --show-palm-preview
```
