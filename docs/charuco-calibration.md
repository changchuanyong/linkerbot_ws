# 在 Spark 上用 ChArUco 标定 A7 头部相机

适用于固定的 Gemini 335L 头部相机、A7 左臂和刚性安装在末端的标定板。目标是求出 `T_base_camera`，把 RGB 光学坐标系中的点变换到 A7 SDK 的 URDF 基座坐标系，位置单位为米。相机外参随头部安装姿态变化，调过相机角度后应重新标定。

**第一次使用按第 1～8 节顺序操作。** 命令在 Spark 工作区根目录、同一个 Bash 终端运行。第 3、7、8 节可在普通 SSH 终端操作。预览和采集需要带图形显示的 Spark 桌面终端。

| 阶段 | 相机 | 机械臂 | 结束时应看到 |
| --- | --- | --- | --- |
| 离线自测 | 不连接 | 不连接 | 测试无失败 |
| 预览 | 读取 RGB-D | 不连接 | 绿色角点、角点数和像素误差 |
| 手动采集 | 读取 RGB-D | 只读关节反馈，由操作者拖动 | `[sample] 40/40`、求解结果和保存路径 |
| 复核 | 第二批采集后离线计算 | 计算时不连接 | 新姿态的平移和旋转误差 |

> **注意入口。** 预览脚本 `calibrate_eye_to_hand.py` 必须保留 `--preview-only`。采集使用名称带 `_manual` 的脚本。不要直接从预览命令删除 `--preview-only`，该脚本还有能使能和移动机械臂的自动标定模式。

## 1. 打印和安装

1. 下载 [A4 原尺寸打印页](../output/pdf/charuco-5x5-25mm-a4.pdf)，选择 A4、单面、实际大小 100%，关闭“适应纸张”。不要直接打印浏览器截图。
2. 用尺量底部两端刻线，间距应为 100 mm。再量棋盘图案外边界，横、纵均应为 125 mm，白边不计入。若两轴不等比例，请重印。若两轴等比例缩放，将实测图案宽度除以 5，填入第 2 节的 `SQUARE_MM`。例如宽和高都是 124 mm，就填 `24.8`。
3. 沿四角裁切标记裁下，保留白边。贴在轻、平、硬的背板上，固定到末端不会活动的位置，避免翘边、反光和手指遮挡。确认板边缘在采集范围内有足够空间。请按现场示教规程操作，准备好支撑，保持传送带静止。
4. 固定相机、头部角度和标定板。两批采集之间也不要拆装。标定板相对末端的安装位置由程序联合求解，无需手量偏移。

配套图案是 **5×5 格，4×4 个内角点**。字典 `DICT_4X4_50`，格边 25 mm，标记边 17.5 mm，比例固定为 0.70。`--square-mm` 只调整等比例尺寸。换行列数、字典、标记比例或编号后，需同步修改 [板定义](../tools/calibration/charuco_board.py)。

## 2. 打开环境并核对设备

如果是新检出，先按 [Spark 部署说明](spark-deployment.md) 准备工作区。以下示例使用头部相机 `CP2C5630002S`、左臂 `can_left_arm` 和零 TCP 偏移。现场设备不同请核对 [CAN 映射](hardware-can-map.md)，保持臂侧、接口和抓取使用的 TCP 一致。

```bash
cd ~/linkerbot_ws
source /opt/ros/jazzy/setup.bash
source "$PWD/vision/foundationpose/install/local_setup.bash"
PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
SERIAL=CP2C5630002S
SQUARE_MM=25
CAM=(--serial "$SERIAL" --target charuco --square-mm "$SQUARE_MM" --width 848 --height 480 --fps 30)
"$PY" -c 'import cv2, scipy, rclpy, orbbec_camera_msgs; print("OpenCV", cv2.__version__, cv2.__file__, "SciPy", scipy.__version__)'
"$PY" tools/calibration/calibrate_eye_to_hand_manual.py --help
```

确认帮助里有 `--target` 和 `--square-mm`。如果缺失，请检查工作区版本和 `tools/calibration/charuco_board.py`。修改 `SERIAL` 或 `SQUARE_MM` 后要重新执行 `CAM=(...)`。相机驱动已经在当前 ROS 域发布 `/gemini` 时，执行一次 `CAM+=(--no-launch-driver)` 复用现有驱动。没有现成驱动时由脚本自行启动和关闭驱动。

## 3. 离线自测

这条命令只在测试进程内禁用 CAN 身份探测。不要把该变量导出到后续实机终端。

```bash
LINKERBOT_CAN_IDENTITY=0 "$PY" -m pytest -q -rs --tb=short -p no:cacheprovider \
  tools/tests/test_calibration_charuco.py \
  tools/tests/test_calibration_preview.py \
  tools/tests/test_calibration_motion.py \
  tools/tests/test_calibration_quality.py
```

检查退出码为 0，且无 `FAILED` 或 `ERROR`。没有 `pypdfium2` 时会跳过打印页回读，新版 OpenCV 会跳过旧接口专项测试。若有跳过项，按 `-rs` 的输出记录。合成图像与模拟采集仅验证程序，实际光照、硬板平整度和关节反馈需在现场查看。

## 4. 预览角点

在图形桌面打开终端，若更换过终端请重新执行第 2 节。

```bash
"$PY" tools/calibration/calibrate_eye_to_hand.py "${CAM[@]}" --preview-only
```

- 先看终端 `[camera] connected` 的序列号，再看左侧 RGB 图像。右侧为对齐深度，标定板位姿由 RGB 角点、相机内参和畸变参数求解。
- 让整板进入视野，观察 `ChArUco 16 corners reproj=…px` 和绿色角点。尽量保持 16 点稳定可见。程序至少要求 8 个不同内角点，横纵各跨越至少两个格距。原图角点不足时自动放大两倍重试，再换回原图像素坐标。
- 若显示 `Planar pose ambiguous`，适当倾斜板面，避免近乎正对相机。先调整光线、清晰度和取景，别先放宽阈值。按 `q` 或 `Esc` 退出，等预览进程结束再采集。

## 5. 左臂手动采集 40 个位姿

ChArUco 手动脚本默认采 40 个位姿，包括按键触发和停稳自动记录两种方式。第 6 节的 8 个复核位姿另采，合计 48 个。自动运动脚本仍使用原有的 IK 预检和路点，不会按本方案自动移动 40 次。

现场按设备规程进入拖动或示教状态，确认可稳定托住机械臂，停止占用同一 CAN 的其他控制程序。采集脚本不会切换模式、使能、失能或发送运动指令。以下参数是建议起点，默认值见 `--help`。

```bash
ARM=(--side left --can can_left_arm --tcp 0 0 0)
CAPTURE=(--manual-capture --frames-per-sample 15 --stable-seconds 0.8 --max-joint-spread 0.005 --max-fk-mm 0.3 --max-fk-deg 0.05)
RUN="$PWD/camera_calibration/charuco_$(date +%Y%m%d_%H%M%S)"
echo "$RUN"
"$PY" tools/calibration/calibrate_eye_to_hand_manual.py "${CAM[@]}" "${ARM[@]}" "${CAPTURE[@]}" \
  --samples 40 --output-dir "$RUN/fit"
```

1. 确认终端显示 `[robot] read-only feedback connected`、`[target] ChArUco` 和本轮保存目录。记下 `RUN` 的完整路径。
2. 先在抓取区域中部摆好板，稳定后点击预览窗口，按一次**空格或 Enter**。保持不动，直到终端出现 `[sample] 1/40`。按键只触发采样。
3. 依次覆盖中部、左右和近远位置。可按 5 个区域各 8 个姿态（每区 2 种高度、每个高度 4 种朝向）规划，穿插不同高度及绕两个以上轴的倾斜。以实际可达范围、板的可见性和间隙为准，避免只做平移或绕单轴旋转。
4. 每次换姿态后重复按键。默认要求与上一组相比至少一个关节变化达到 0.10 rad。默认要求连续稳定至少 0.8 s 且有至少 15 个有效图像帧。关节跨度 ≤ 0.005 rad，采样窗口内任意两个反馈的 FK 位置差 ≤ 0.3 mm、旋转差 ≤ 0.05°。标定板漏检时仍检查反馈。反馈过期、断帧超时或跨度超限时清空窗口重新累计。默认 8 s 超时后可以重新按键。
5. 第 40 组完成后等待 `[excitation]`、`[global]`、`[calibration] residual` 和 `saved to`。**采满并成功求解后才集中写文件。** 中途按 `q`、`Esc` 或 Ctrl+C 会结束，已记录的组不会自动续存。重新采集请生成新 `RUN`，避免覆盖旧批次。

省略 `--manual-capture` 会在停稳时自动记录，机械臂仍由人拖动。旧 AprilTag 命令使用 `--tag-size`（米）和 `--tag-id`，不要与 ChArUco 参数混用。

## 6. 检查文件和误差

```bash
ls -lh "$RUN/fit"
"$PY" -m json.tool "$RUN/fit/calibration.json" | head -n 80
```

| 文件 | 检查内容 |
| --- | --- |
| `calibration.json` | 核对 `camera.serial`、`camera.frame_id`、`robot_side`、`tcp_offset_m`、`target`、`num_samples` 和 `solver` |
| `calibration_samples.json` | 每组平均关节角、末端与板位姿、图像路径和 `stillness` 实测跨度。`charuco_frames` 保存各有效帧的角点 ID、原图像素坐标、K、D、格距和时间戳，手动采集还保存对应关节角 |
| `captured_rgb/` | 每组最后一张有效原始 RGB，用于检查反光、遮挡、模糊和姿态覆盖 |
| `T_base_camera.npy`、`T_ee_tag.npy` | 相机到基座、棋盘到末端的 4×4 齐次矩阵。`tag` 在这里指棋盘左上外角，X 向右，Y 向下 |

**如何看结果**

`reproj` 的单位是像素，表示单帧棋盘角点的拟合误差。`residual` 比较 `T_base_ee @ T_ee_tag` 和 `T_base_camera @ T_camera_tag`，终端显示毫米和度，JSON 中为米和弧度。先看各组残差最大的图像，再看是否覆盖了多个旋转方向。手动程序仅打印旋转覆盖指标。平移 RMS 超过 20 mm 或旋转 RMS 超过 5° 时会警告，低于警告线也不能证明达到抓取精度。

### 如何确认非线性优化生效

1. 两个采集脚本使用同一套求解器。每个有效的 SHAH、LI 初值分别用 SciPy `least_squares` 联合优化 `T_base_camera` 和 `T_ee_tag` 的 12 个自由度。每组有效帧共用一个静止的末端位姿，手动采集取平均关节角的正运动学结果。相机内参、畸变参数、棋盘尺寸和机械臂位姿保持固定。
2. 对每一组先计算 `inv(T_base_camera) @ T_base_ee @ T_ee_tag`，将各帧可见的角点投影回原始 RGB 图像，使用 `soft_l1` 损失（尺度 1 px）减轻异常像素的影响。这里的全局指所有位姿联合拟合，局部求解器不保证找到数学上的全局最小值。
3. 将通过检查的解按相同权重策略的鲁棒代价、像素 RMS 依次从小到大排序。每个有效初值的结果和拒绝原因在 `global_reprojection.attempts`。查看终端 `[global]` 和 `calibration.json` 的 `global_reprojection`。当 `accepted=true` 且 `solver` 以 `+GLOBAL_REPROJECTION` 结尾时，保存的 JSON 和 NPY 才采用优化结果。比较 `initial_rms_px` 和 `candidate_rms_px`，这两个数是在相同角点上的全局误差，区别于预览窗口的单帧 PnP 误差。
4. 未收敛、参数雅可比矩阵不满秩、角点深度无效、鲁棒代价未下降、像素 RMS 变大，或闭环 RMS 变差且越过警告线时，保留初值并记录 `reason`。请检查数值和采样范围，尤其留意姿态是否集中在同一旋转轴附近。旧数据若没有逐帧角点，仅可用原求解器。缺少 SciPy 时先修复环境再采集。

### 用第二批新姿态复核

保持相机和板的安装不变。在同一终端采集 8 个未用于第一批求解的新姿态，覆盖边缘和不同高度。第二次采集也会独立求解，下面的复核命令只用第一批的两个固定矩阵和第二批的原始观测。

```bash
"$PY" tools/calibration/calibrate_eye_to_hand_manual.py "${CAM[@]}" "${ARM[@]}" "${CAPTURE[@]}" \
  --samples 8 --output-dir "$RUN/check"
```

```bash
"$PY" - "$RUN" <<'PY'
import json, math, pathlib, sys
import numpy as np
sys.path.insert(0, "tools")
from calibration.calibrate_eye_to_hand import calibration_residuals

root = pathlib.Path(sys.argv[1])
def read(rel):
    return json.loads((root / rel).read_text(encoding="utf-8"))

fit = read("fit/calibration.json")
check = read("check/calibration.json")
for key in ("robot_side", "tcp_offset_m", "target"):
    if fit[key] != check[key]:
        raise SystemExit(f"两批参数不一致 {key}")
for key in ("serial", "frame_id"):
    if fit["camera"][key] != check["camera"][key]:
        raise SystemExit(f"两批相机不一致 {key}")
samples = read("check/calibration_samples.json")
for s in samples:
    for key in ("T_base_ee", "T_camera_tag"):
        s[key] = np.asarray(s[key], dtype=float)
def evaluate(label, x, y):
    m = calibration_residuals(samples, np.array(x), np.array(y))
    for stat in ("rms", "max"):
        mm = 1000 * m[f"translation_{stat}_m"]
        deg = math.degrees(m[f"rotation_{stat}_rad"])
        print(f"{label}  {stat}  {mm:.2f} mm  {deg:.2f} deg")
    print(label, "最大平移误差组", max(m["per_sample"], key=lambda s: s["translation_error_m"])["label"])

report = fit.get("global_reprojection", {})
if report.get("accepted"):
    evaluate("OpenCV 初值", report["initial_T_base_camera"], report["initial_T_ee_tag"])
else:
    print("未采用优化结果", report.get("reason", "没有优化记录"))
evaluate("最终解", fit["T_base_camera"], fit["T_ee_tag"])
PY
```

对比同一批 8 个新姿态上的初值与最终解。若拟合像素误差降低而复核误差明显增大，检查固定件、实际格距、姿态覆盖和最差组原图。两批都使用同一套 FK 与相机，仍可能共享系统偏差。正式使用前还要在工作区用独立测量的基座参考点核对 X、Y、Z，按任务容差决定是否采用。新文件的 `independent_validation_passed` 默认为 `false`。此流程保留现用 `camera_calibration/calibration.json`，不会自动替换。未通过第 8 节验收的文件只可用于只读流程。

## 7. 对比权重和检查稳定性

完成上面的 40+8 组后执行。分析不会访问 CAN 或打开相机。每次用新目录，避免混用不同批次。若 ROS 环境的 BLAS 默认线程较多，可限制线程减少小矩阵运算开销。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" tools/calibration/calibration_quality.py analyze \
  --fit "$RUN/fit" --check "$RUN/check" --out "$RUN/analysis" \
  --repeats 100 --seed 42
```

- `weights.json` 比较三种策略。`raw` 保留全部原始角点，`equal` 使每个位姿对鲁棒代价的总权重相等，`median` 在每个位姿内按角点 ID 取二维坐标中位数。统一比较 `fit_raw_rms_px`、`check_raw_rms_px`、`check_rms_mm` 和 `check_rms_deg`。聚合后的拟合 RMS 不可直接与原始点 RMS 比较。实际采集默认 `--weighting raw`，可显式选择 `equal` 或 `median`。分析只作对照，不改变已保存的解。若用这 8 组挑选策略，最终验收另采未参与选择的复核批次。
- `global_reprojection` 记录对鲁棒拟合雅可比矩阵逐列单位范数归一化后的 `normalized_condition`、`normalized_sigma_min` 和全部奇异值。满秩且条件数很大时仍可能有弱约束方向。结合重采样、实际抓取间隙和跨批次结果判断，目前没有硬设通用条件数上限。
- `stability.json` 对拟合时选定的策略重算。`bootstrap` 有放回抽取与原批次等量的完整位姿 100 次，`subset30` 每次无放回取 30 个位姿、重复 100 次，`leave_one_out` 每次去掉一个位姿。每次都重新求解，两批数据不混用。
- `summary` 提供 XYZ 平移标准差、相对旋转向量标准差、六维协方差、相对完整解的平移和旋转变化中位数、95 分位数和最大值。`trials` 记录抽样索引、失败原因、留一时省略的姿态。检查成功轮数，不能把失败轮当作零误差。分析存在失败时返回 2，保留已生成的报告。
- `max_workspace_shift_mm` 表示重采样后同一组相机坐标点在基座系的最大偏移。默认用复核板原点作为代理。第 8 节获得实测 CSV 后可在新目录再运行，增加 `--points "$RUN/points.csv"` 使用 18 个物理测点。统计波动不能证明物理绝对精度。

## 8. 两层九点物理验收

**先完成两批手眼采集，再布置参考工装。** 此时可把板从末端拆下，头部和相机不可调动。用定位工装或独立测量手段确定每处**棋盘图案几何中心**在 SDK 基座坐标系的位置，计入背板、垫高和表面厚度。不要用待验外参反算基准，也不要用同一套 A7 FK 充当独立测量。无法确定参考坐标时保留未验收状态。

在传送带工作区的低层 L 和接近抓取高度的高层 H 各布置 3×3 个位置。高层各点的基座 Z 应高于低层所有点，行列要覆盖近远和左右边缘。示意编号如下。

```text
L11  L12  L13       H11  H12  H13
L21  L22  L23       H21  H22  H23
L31  L32  L33       H31  H32  H33
```

下列两种方式任选其一，均不会覆盖已有文件。

**方式 A，脚本采集视觉坐标。** 使用与拟合相同规格的板。只打开头部相机，不加载机械臂 SDK，不调用运动接口。已有相机驱动时加 `--no-launch-driver`。

```bash
"$PY" tools/calibration/calibration_quality.py observe --fit "$RUN/fit" "$RUN/points.csv"
```

按提示固定每个测点，回车采集。程序丢弃前 5 帧，读取 15 个有效观测，将棋盘中心转换到 RGB 光学坐标系，显示中位坐标和最大偏离。输入 `y` 保存，否则重采。每保存一点就写入 CSV。采完后补齐最后三列独立实测的基座坐标。中断后已保存行保留，可换新文件重采。

**方式 B，已有独立成对数据。** 生成空模板，自行填入同一物理点的两套坐标。

```bash
"$PY" tools/calibration/calibration_quality.py template "$RUN/points.csv"
```

CSV 表头为 `site,camera_x_m,camera_y_m,camera_z_m,base_x_m,base_y_m,base_z_m`。全部长度单位为**米**。相机坐标必须来自匹配序列号的 RGB 光学系，Z 为正。18 个点均需填写，不允许重复、缺失或非有限值。

**计算验收报告。** 在提示中输入实际工装、测量方法与记录编号。程序无法证明手工填写数据的来源，操作者需要留存原始测量记录。

```bash
read -r -p '独立测量方法和记录编号 ' SOURCE
"$PY" tools/calibration/calibration_quality.py validate \
  --fit "$RUN/fit" --check "$RUN/check" --points "$RUN/points.csv" \
  --source "$SOURCE" --out "$RUN/review"
```

| 指标 | 本项目初始门槛 |
| --- | --- |
| 用最终解重新计算全部原始角点 RMS | ≤ 0.5 px |
| 新姿态闭环平移 RMS | ≤ 2 mm |
| 新姿态闭环旋转 RMS | ≤ 0.3° |
| 18 点三维欧氏误差均值 | ≤ 3 mm |
| 18 点三维欧氏误差最大值 | ≤ 5 mm |

`acceptance.json` 保存五项指标、超限项、逐点偏差（视觉预测减实测）、最差测点、测量来源和复核数据。输入必须为同一相机、臂侧、TCP 和标定板的独立批次，至少 40+8 组，不允许复用同一帧或完全重复的末端位姿。未采用全局优化或任一指标失败均返回 2，仅生成报告。无效输入会报错退出。门槛为本项目起始设置，真实任务仍需核对夹持间隙。

只有通过时才生成 `$RUN/review/validated.json`。验收工具不会修改原标定或替换正式文件。先用 `--calibration "$RUN/review/validated.json"` 做只读规划。`grasp_pipe.py` 和调用它的两个真机包装入口在 `--execute` 下核对文件摘要、验收证据、相机序列号、光学 frame、臂侧和 TCP，并在驱动启动后查询现场相机身份。缺失证据、手改通过标志、数据被改动或设备不匹配均拒绝执行。摘要用于检出文件变化，不证明测量来源。相机被调整或重新安装后必须重新标定和验收。该限制只覆盖此抓取流程，不能替代碰撞检查或硬件急停。

## 常见问题

| 现象 | 处理 |
| --- | --- |
| SSH 下没有窗口或 Qt 报错 | 在 Spark 图形桌面的终端重新执行第 2 节。纯 SSH 可运行第 3 节和已有数据的复核命令 |
| `get_device_info` 超时 | 核对序列号、ROS 域和驱动状态。`ros2 service list \| grep /gemini/get_device_info` 应能找到正在运行的驱动。仅在已有驱动时使用 `--no-launch-driver` |
| RGB 与深度尺寸、frame 或内参不一致 | 核对彩色图和对齐深度来自同一驱动、分辨率一致，检查 `/gemini/color/camera_info` 和 `/gemini/depth/camera_info` |
| 角点数少、PnP 被拒绝 | 检查棋盘图案、反光、遮挡和清晰度。可将板移近相机，保留白边，略微改变倾角 |
| `Robot feedback stale` 或无法连接 | 检查左臂 CAN 映射、反馈和占用，勿在实机上禁用身份检查 |
| 一直无法采满 | 看终端是否提示姿态太近、关节变化过大、反馈过期或画面歧义。先排除抖动和漏检，必要时延长 `--capture-timeout` |
| 找不到本次结果 | 核对 `[output]` 路径和 `saved to`。重开终端后先执行第 2 节，再将 `RUN` 设为本次批次的完整路径 |
