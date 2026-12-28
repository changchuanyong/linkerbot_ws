# Spark 部署：YOLO11m + ConvNeXt-Tiny + FoundationPose

## 1. 处理流程

```text
Gemini 335L RGB-D
        │
        ▼
YOLO11m TensorRT FP16：寻找候选框
        │
        ▼
ConvNeXt-Tiny TensorRT FP16：确认最终类别
        │  仅保留指定类别
        ▼
SAM2.1：根据通过确认的框生成目标掩膜
        │
        ▼
FoundationPose：首帧注册、逐帧跟踪、周期复核
        │
        ▼
T_camera_target_m（4×4 位姿矩阵，平移单位 m）
```

YOLO 的类别只用于候选框排序和诊断，不会在 ConvNeXt 分类前提前过滤候选框；这样可以保留“YOLO 找对位置但类别判断错误”的框，由 ConvNeXt 决定最终类别。

## 2. Spark 部署目录

实际部署代码位于：

```text
/home/zentek/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537/
```

入口脚本：

```text
/home/zentek/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537/scripts/run_spark_yolo11m_convnext_foundationpose.sh
```

在原有 YOLO Spark 应用目录中也放置了快捷入口：

```text
/home/zentek/robot_stack/apps/yolo11_spark_deploy/start_yolo11m_convnext_foundationpose.sh
```

该快捷入口只转调上面的 FoundationPose 串联程序，不会修改原有的 YOLO + ConvNeXt 启动脚本。

## 3. 主要模型与资源

```text
models/yolo11m_reviewed_20261211_fp16.engine
models/convnext_zhongcai_3061_fp16.engine
models/convnext_zhongcai_3061_fp16.json
assets/weights/sam2.1_hiera_small.pt
third_party/FoundationPose/estimater.py
third_party/FoundationPose/weights/2023-10-28-18-33-37/model_best.pth
third_party/FoundationPose/weights/2024-01-11-20-02-45/model_best.pth
third_party/sam2/
assets/mesh/
config/geometry/
config/parts/
```

YOLO 引擎和 ConvNeXt 引擎使用当前 Spark 上已经验证的 TensorRT FP16 文件。ConvNeXt 引擎旁边的 JSON 元数据会校验引擎 SHA-256、类别数量、输入尺寸和动态 batch 配置。

## 4. 启动命令

启动器优先接入已运行的 Gemini 驱动；如果相机被非 ROS 程序占用，请先释放相机。在 Spark 执行：

```bash
cd /home/zentek/robot_stack/apps/yolo11_spark_deploy
./start_yolo11m_convnext_foundationpose.sh
```

默认配置：

- 相机序列号：自动选择当前连接的 Gemini 335L/336L（也可用 `ORBBEC_SERIAL` 显式指定）
- ROS 发行版：`jazzy`
- RGB-D：`848×480 @ 30 FPS`
- 目标零件：`中财PVC110直接`，对应类别 ID `4`
- YOLO 候选框阈值：`0.60`
- ConvNeXt 最终类别分数阈值：`0.0`
- 左右边缘排除带：`64` 像素
- FoundationPose：连续跟踪（`--frames 0`）

## 5. 选择不同零件

用 `--target` 传入完整的中文类别名。程序会自动加载对应的 CAD 网格和坐标变换。包含 `*` 的类别要用引号括起来。

```bash
./start_yolo11m_convnext_foundationpose.sh --target '中财PVC110弯头'
./start_yolo11m_convnext_foundationpose.sh --target '中财PVC75*50斜三通'
./start_yolo11m_convnext_foundationpose.sh --list-targets
```

在 Spark 桌面终端加 `--show`，可在窗口的下拉框中切换中文类别。`--target` 可指定打开窗口时的初始类别。

如果同一画面中存在多个同类零件，当前 FoundationPose 接口是单目标注册/跟踪流程：初始阶段选择置信度最高且满足边缘规则的目标，后续使用投影框关联同一个目标。

## 6. 调整阈值和相机参数

```bash
CLASSIFIER_THRESHOLD=0.75 \
YOLO_CONFIDENCE=0.60 \
EDGE_MARGIN=64 \
ORBBEC_SERIAL=CP2166Y00090 \
ORBBEC_WIDTH=848 ORBBEC_HEIGHT=480 \
./start_yolo11m_convnext_foundationpose.sh
```

参数含义：

- `YOLO_CONFIDENCE`：YOLO 生成候选框的最低置信度。
- `CLASSIFIER_THRESHOLD`：ConvNeXt Top-1 分数下限。
- `EDGE_MARGIN`：左右边缘排除宽度；设为 `0` 关闭左右边带规则。
- `ORBBEC_SERIAL`：显式指定 Gemini 序列号；未设置时自动选择唯一连接的 Gemini 335L/336L，存在多台时需显式指定。
- `FDPOSE_OUTPUT`：覆盖输出目录。

FoundationPose 的其他参数可追加到脚本后面，例如：

```bash
./start_yolo11m_convnext_foundationpose.sh \
  --init-width 640 \
  --est-refine-iter 3
```

## 7. 输出与日志

默认输出到：

```text
/home/zentek/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537/var/export/spark-YYYYMMDD-HHMMSS/
```

主要文件：

- `camera.log`：Orbbec ROS 2 相机日志。
- `poses/poses.jsonl`：逐帧位姿和验证结果。
- `poses/summary.json`：注册耗时、跟踪延迟、位置抖动、恢复次数等统计。

位姿字段 `T_camera_target_m` 是相机坐标系到目标坐标系的 4×4 齐次矩阵，平移单位为米。目标坐标系的原点和 CAD 到目标变换由 `config/geometry/*.json` 决定。

## 8. 启动前检查

可以先验证类别映射和输入文件，不打开相机：

```bash
./start_yolo11m_convnext_foundationpose.sh --check --target '中财PVC110弯头'
```

已在 Spark 上完成的离线检查包括：

1. `rclpy`、CUDA PyTorch、TensorRT 10.13 和 OpenCV 环境可导入。
2. `live_pose.py` 的 YOLO + ConvNeXt 参数可解析。
3. 两个 TensorRT 引擎均可加载。
4. 使用 Spark 现有示例图片完成一次 YOLO 候选框 → ConvNeXt 分类推理。

## 9. 注意事项

- FoundationPose 需要 CUDA、SAM2、FoundationPose 的 `mycpp` 扩展和对应模型权重；只有 YOLO/ConvNeXt 引擎不能独立完成位姿估计。
- RGB 和深度必须由 Orbbec 驱动对齐，且相机不得被另一个会话占用。
- 代码只做视觉检测、分类和位姿输出，不发送机械臂运动指令。
- 当前实现默认每次跟踪一个目标；若要同帧多目标位姿，需要为每个候选框创建独立的 FoundationPose 会话或调度器。
- 绝对位姿精度仍需用现场标定件和独立真值进行验收。

## 10. 短时漏检与新版 FoundationPose

- 上游版本：`a48b537`。启用最近有效位姿恢复、基于深度掩膜的局部重定位、全量注册前的候选短名单，以及 ROS RGB-D 图像的可靠订阅。
- YOLO + ConvNeXt 短时没有返回有效目标框时，默认保留最近通过验证的位姿状态 `1.2` 秒，期间不发布新的位姿。检测恢复后先从该状态继续，并重新做投影和深度校验；超时或校验失败走恢复/重注册流程。
- `--detector-grace-s 0` 可关闭这个等待窗口；这不是相机断流容错，真正的 RGB-D 中断仍会触发安全重置。
- Spark 默认使用本机生成的 TensorRT FP16 refine 引擎；`--refine-backend pytorch` 可切回 PyTorch，保留恢复逻辑和中文管件功能。


## 11. Spark 桌面目录独立运行与移植记录（2026-12-15）

本节记录将本地 `/home/fan/djlab_github_code/FoundationPose` 完整副本放到 Spark 桌面目录后，实际遇到的问题与验证结果。测试目录为：

```text
/home/zentek/Desktop/FoundationPose
```

它与原目录 `~/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537` 并存。桌面副本使用自己的源码、模型、权重、CAD 和 `var/` 输出目录；ROS 2、Conda Python、CUDA/TensorRT 和摄像头仍使用 Spark 现有系统环境。Orbbec Jazzy overlay 已从 `fdpose_dn110` 工程 vendored 到桌面副本 `.runtime/`（`orbbec-jazzy/` 目录 + 可重定位的 `orbbec-jazzy-setup.bash`），启动脚本不再引用 `robot_stack/sources` 下的任何工程；仅共用 `~/robot_stack/envs/fdpose-unified` Conda 环境与系统 `/opt/ros/jazzy`。

### 移植中发现的问题

1. **Conda 环境没有 `bin/activate`。** Spark 的 `fdpose-unified` 是以环境前缀形式部署的，执行 `source /home/zentek/robot_stack/envs/fdpose-unified/bin/activate` 会提示文件不存在。编译 C++ 扩展时改为显式指定环境变量：

   ```bash
   export CONDA_PREFIX=/home/zentek/robot_stack/envs/fdpose-unified
   export PATH="$CONDA_PREFIX/bin:$PATH"
   ```

2. **桌面副本必须有与 Spark ABI 匹配的 FoundationPose `mycpp` 扩展。** 源码复制不包括针对当前 Python/ARM64 系统编译的 `.so`。在桌面副本运行 `bash third_party/FoundationPose/build_all_conda.sh` 虽能编译出 `mycpp.cpython-312-aarch64-linux-gnu.so`，但首次实机初始化在 `estimater.py::make_rotation_grid()` 调用 `mycpp.cluster_poses()` 时出现原生段错误（退出码 139）。本次为保证它与已验证运行环境完全一致，将原部署目录中已验证可用的 Spark `.so` 复制到了桌面副本：

   ```bash
   cp -p \
     /home/zentek/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537/third_party/FoundationPose/mycpp/build/mycpp.cpython-312-aarch64-linux-gnu.so \
     /home/zentek/Desktop/FoundationPose/third_party/FoundationPose/mycpp/build/
   ```

   复制后两个 `.so` 的 SHA-256 相同，FoundationPose 网格采样、252 个初始旋转候选聚类及完整构造均通过。段错误的底层构建差异尚未进一步定位；不要把这次新编译出的 `.so` 覆盖回已验证文件。若 Spark 重装/升级 Python ABI、系统库或编译器，应在新环境重新构建并回归测试。

3. **相机首次启动有瞬态 `uvc_open failed`。** 第一次短测报告 Orbbec `uvc_open failed`，未形成 RGB-D 推理；没有手动杀掉其他 ROS 节点。再次启动时 Gemini 335L（序列号 `CP2C5630002S`）正常连接并发布 848×480@30 FPS RGB/Depth。若复现，先检查相机是否被其他会话占用、USB 连接及 Orbbec 节点状态，再重试；不要直接清理不属于本次进程的 ROS 节点。

### 桌面副本准备与启动

Orbbec overlay vendoring（使桌面副本不依赖 `fdpose_dn110` 工程；setup.bash 按自身位置定位，拷贝即可用）：

```bash
mkdir -p /home/zentek/Desktop/FoundationPose/.runtime
cp -a ~/robot_stack/sources/fdpose_dn110/.runtime/jazzy-stage.Hk4tmG/overlay \
      /home/zentek/Desktop/FoundationPose/.runtime/orbbec-jazzy
cp -p ~/robot_stack/sources/fdpose_dn110/.runtime/jazzy-stage.Hk4tmG/setup.bash \
      /home/zentek/Desktop/FoundationPose/.runtime/orbbec-jazzy-setup.bash
```

另外，Spark 未安装 git-lfs，仓库中以 LFS 指针形式提交的资产（SAM2.1 checkpoint 与部分 CAD 网格，共 10 个文件）在桌面副本中曾是无效指针，导致 `--check` 报 “Model weights not downloaded”。已从原部署目录 `~/robot_stack/sources/fdpose_yolo11m_convnext_pose_a48b537` 复制真实文件补齐；这些二进制在桌面副本中保持未提交状态，避免以普通 blob 提交破坏 LFS 约定。

在上述 Spark 机器上编译/准备本机扩展后，先做不打开相机的参数预检：

```bash
cd /home/zentek/Desktop/FoundationPose
./scripts/run_spark_yolo11m_convnext_foundationpose.sh --list-targets
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --check --target '中财PVC110直弯'
```

无桌面显示的 SSH 测试不要带 `--show`。真实相机测试示例：

```bash
cd /home/zentek/Desktop/FoundationPose
./scripts/run_spark_yolo11m_convnext_foundationpose.sh \
  --target '中财PVC110直弯' --frames 1
```

桌面 GUI 终端可用 `--show` 显示实时窗口。桌面副本默认日志写到 `/home/zentek/Desktop/FoundationPose/var/export/`，避免与原部署目录输出混淆。

### 本次验证结果与边界

- 类别列表及 `--check --target '中财PVC110直弯'` 通过。
- 桌面副本能初始化 YOLO11m、ConvNeXt、SAM2、FoundationPose score/refine 网络和 Spark TensorRT refine engine。
- 使用 Spark 示例图片的离线推理返回了“中财PVC110直弯”候选，ConvNeXt 分数约 `0.9535`。
- 真机 RGB-D 启动与订阅成功，日志确认 Gemini 335L、848×480 color/depth，FoundationPose 进入运行循环；测试画面中没有选定的“中财PVC110直弯”，程序等待后正常退出，`poses/poses.jsonl` 为空，未获得新的实机位姿结果。因此这验证了桌面副本的启动、相机数据接入和模型加载，但**不代表本次完成了真机目标注册或位姿精度验收**。
- 测试日志与空结果摘要保存在 `var/export/desktop-live-test-20261215-100458/`。

如果把该目录再复制到另一台机器或另一套 Spark 环境，需要重新核对 Python ABI、GPU/TensorRT 引擎兼容性、ROS/Orbbec overlay，并使用目标机器上编译及验证过的 `mycpp` 扩展；不能照搬其他架构的 `.so`。

## 12. 管件移动时检测断续：原因分析与代码改进（2026-12-15）

### 代码检查发现的高风险因素

本次检查时 Spark 上没有正在运行的感知进程，也没有用户现场出现断续时的逐帧日志/视频，所以无法断言每次断续的唯一原因。但原实现中发现了一个会直接放大快速移动漏检的硬门控：跟踪复核时将 FoundationPose 当前投影框交给 YOLO，YOLO 候选框若与投影框 IoU 小于 `0.20` 就在送给 ConvNeXt 前被全部丢弃。快速移动、转动、跟踪滞后或投影框偏差时，即使 YOLO 已在新位置检测到管子，也可能因与旧投影框不重叠而被丢掉。

此外，检测门槛也会造成移动时的间歇漏检：YOLO 主候选阈值默认 `0.60`，左右各 `64 px` 的边缘带会丢弃接近画面边缘的框；运动模糊、部分出画和拖影都可能令候选低于门槛或触及边缘带。ConvNeXt 最后仍需把目标类别判为 Top-1，类别短暂跳变也会让串联结果为无检测。已有的 `1.2 s` grace 只是漏检后的位姿保持/重验证策略，不会让 YOLO 本身更容易检出目标，也不会修正被硬 IoU 门控删除的候选框。

### 已加入的缓解措施

- 跟踪期间的检测复核间隔由 `0.6 s` 缩短为默认 `0.25 s`（约 4 Hz），减少移动期间检测框落后于目标的时间。每次检测约增加一次 YOLO + ConvNeXt 推理开销；可在现场观测帧率后调整。
- 若当前投影框门控/正常阈值下没有通过 ConvNeXt 的目标类别，检测器只在这次 miss 上再做一次恢复搜索：取消投影框 IoU 硬过滤，将 YOLO 阈值放宽到最多 `0.35`，并取消左右 64 px 的边缘带限制，再交给 ConvNeXt 找目标。
- 恢复搜索不会直接信任新框。新候选仍须经 SAM2、FoundationPose 跟踪/注册以及投影和 RGB-D 深度校验；校验不通过不输出新位姿。因此移动中的偶发低置信框可能增加计算量，但不会绕过位姿验证。
- 漏检事件日志会记录 YOLO/ConvNeXt 候选数、门控前后候选数、分类接受数、是否执行恢复搜索和实际回退阈值，便于区分“YOLO 无候选”“IoU/边缘门控剔除”“ConvNeXt 类别不匹配”和“检测恢复但位姿验证失败”。

可用 `--detector-check-period 0.15` 将复核频率提高到约 6.7 Hz；若 GPU 负载或 FoundationPose 帧率明显受影响，可用 `--detector-check-period 0.4` 降回约 2.5 Hz。一次 miss 时的回退搜索会额外运行模型，故建议先用默认 0.25 秒观察真实运动场景，再调参。

### 现场复测建议

1. 在实时画面中让管子以慢速、常速、快速横移/靠近画面边缘，再分别旋转；固定相机、照明、距离和类别，每种动作重复多次。
2. 检查前台 JSON 事件或 `var/log/` 下最新的 `pose` 日志中的 `detector_gap_started`、`detector_gap_recovered`、`tracking_lost` 与其 `detector` 诊断字段；同时检查 `poses/summary.json` 的 `tracking_resets`、`tracking_recoveries`、有效跟踪帧数。
3. 若 `confidence_candidate_count=0`，优先检查运动模糊、目标像素大小、照明/曝光和模型置信阈值；若恢复搜索发现候选但 `accepted_count=0`，检查 ConvNeXt 的分类结果及类别标注；若检测已恢复但深度/IoU 校验失败，则检查深度对齐、运动速度、CAD 网格和相机标定。
4. `--edge-margin 0` 可作为边缘场景对照测试；`YOLO_CONFIDENCE=0.45` 可作为主阈值对照。一次只改一项并记录结果，避免为了减少空框而引入未经验证的错误目标。

以上改进针对代码能确认的硬空间过滤、检测频率和诊断不足。由于本次没有可复现的用户现场运动录像，仍需现场复测确认实际断续比例是否改善；不应将日志里 `detector_gap_recovered` 误认为位姿精度已经验收。


## 13. 启动后终端无输出：Gemini 被另一个驱动占用（2026-12-16）

现场日志反复报 `uvc_open failed`。同一台 Gemini 335L 已由 `linkerbot_ws_graspnet/tools/start_gemini_camera.sh` 打开并在 ROS 域 `0` 发布，旧启动脚本又在域 `117` 启动了一次驱动。旧脚本把相机日志写入文件并静默轮询服务，因此没有进入模型或预览初始化便长时间无输出。

- 默认 `FDPOSE_CAMERA_MODE=auto`：先按相机序列号探测已有的 `/gemini/get_device_info`；没有显式设置 `ROS_DOMAIN_ID` 时按顺序检查 `117` 和 `0`。发现可用相机就沿用现有数据流，不重复打开 USB，也不停止已有驱动。
- 已知驱动域时可用 `FDPOSE_CAMERA_MODE=existing ROS_DOMAIN_ID=0` 只接入、不启动驱动；需要独立启动时，在确认相机空闲后设置 `FDPOSE_CAMERA_MODE=start`。
- RGB-D 图像订阅按已有发布端选择 `RELIABLE` 或 `BEST_EFFORT`；复用驱动时分辨率以其实际数据流为准。匹配和启动进度会显示在终端；新驱动启动失败时报告相机日志并退出。
- `camera-probe.log` 和新驱动的 `camera.log` 位于启动时打印的输出目录。模型与跟踪日志同时显示在终端并保存到项目的 `var/log/`。退出只清理本次启动的进程，不清理外部驱动。
