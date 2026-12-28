# Fast-RUA Spark 部署与分阶段验收

配套 [fastrua/README.md](../fastrua/README.md)。所有命令在 Spark 上的工作区根目录执行；每个新终端先：

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=117
HPY="$PWD/.venvs/fastrua-harness/bin/python"
```

## 当前进度（2026-12-29）与续接步骤

已完成：适配层代码与工具（Windows/Spark 双端 69 项离线测试全绿，含上游契约对照）；上游固定 `5c2f02c` 注入 18 文件、核心零改动；两个 venv 就绪；**Stage 0 通过**（vLLM 9B-SFT Triton 后端 chat 0.85 s、gateway、SAM3 管件 mask 0.934）；**Stage A 远程可验部分通过**（CAN/O6 身份、相机、state、反投影、guard 与只读拒绝）。

**停在这里的原因**：左臂垂在零位（TCP z≈-0.57 m，视野外、地板下）。剩余 Stage A 验收（TCP 投影 <5–10 px、桌面反投影 ±1 cm）与 B–D 需先把臂摆到桌面上方可视姿态；guard 会拒绝从地板下出发的 Cartesian 路径，须用工作区现有关节空间回零/拖拽示教流程，现场看护。

续接：
1. 现场把左臂摆到桌面上方可见姿态（拖拽示教或 `tools/home_left_arm_zero.sh` 等现有流程），手空载。
2. 确认服务在跑（见下"服务管理"），重跑 Stage A：`ROBOT_CONFIG=...local.json bash .../eval_linkerbot_a7.sh`；操作者核对叠加图与尺量后把 local config 的 `calibration_review.status` 改为 `validated`。
3. 按 Stage B → C → D 逐阶段推进，每阶段签字。

服务管理（Spark）：
- 状态：`pgrep -af "vllm|local_gateway|sam3_server"`；日志 `~/linkerbot_ws/runs/eval_server/server_logs/`、SAM3 日志 `third_party/Fast-RUA/harness/logs/`。
- 停止：`kill <vllm pid> <gateway pid>`；SAM3 用 `bash third_party/Fast-RUA/harness/scripts/sam3_service.sh stop 18300`。
- 相机驱动（对齐 848×480，serial CP2166Y00090）日志 `tools/log/gemini-fastrua.log`；停止 `pkill -f "camera_name:=gemini "`。
- 注意：现场 gemini 相机序列号是 **CP2166Y00090**（与工作区旧默认 CP2C5630002S 不同）；另有 right_wrist 相机（右臂腕部，本适配器不用）。

真机阶段（B/D）全程有人看护、手放硬件急停；每阶段操作者签字后才进下一阶段。CAN 一口一进程：启动前确认没有 `ros2 launch linker_arm_ros2`、`grasp_pipe` 等占用左臂/左手接口（`pgrep -af '[a]rm_node|[t]ools/'`）。

## 运行查看器（只读网页）

统一查看运行记录（列表/时间线/图片/TCP 2D 轨迹/实时跟随），纯 stdlib，系统 python3 即可：

```bash
# Spark 上（工作区根目录）：
python3 fastrua/viewer/server.py --port 5014
# 本机开隧道，浏览器打开 http://127.0.0.1:5014：
ssh -L 5014:127.0.0.1:5014 spark
```

默认读 `third_party/Fast-RUA/harness/results` 与 `runs/`；`--results-root` 可指向别的拷贝。只读，不发任何机器人命令；真机运行时开着页面即可实时跟随（2s 轮询增量记录）。

## 一键服务栈

```bash
# Spark（工作区根，系统 python3 即可）：
python3 fastrua/stack.py start      # 起 camera/sam3/vllm/gateway/viewer/console 并等健康
python3 fastrua/stack.py status
python3 fastrua/stack.py stop       # 逆序停（robot_ui 保留）
# 本机两条隧道后浏览器：console http://127.0.0.1:8801 · viewer http://127.0.0.1:5014
ssh -L 8801:127.0.0.1:8801 -L 5014:127.0.0.1:5014 spark
```

## 真机控制台（:8801，可控制）

```bash
# Spark（工作区根）：
python3 fastrua/console/server.py --port 8801
# 本机：
ssh -L 8801:127.0.0.1:8801 spark   # 浏览器 http://127.0.0.1:8801
```

面板：服务启停 / episode 启停 / 手动点动（代理 robot_ui :8000）/ 实时画面 / 运行记录 / E-STOP。
互锁与门禁见 [fastrua/README.md](../fastrua/README.md#真机控制台可控制loopback隧道)：操作员在场 + 标定 validated 才允许运动；episode 与 robot_ui 点动互斥（CAN 单占用）；E-STOP latch 需显式解除。
**不要与既有 fast-rua-console（:8800）同时管理服务**——同端口同进程会互抢；用本控制台或用它，二选一。
真机点动验收放在现场 Stage B 一并做；远程只验证只读 episode 启停与互锁/门禁。

## 环境准备

两个独立 venv，不改动已验收的 `linkerbot-arm-jazzy` 生产环境：

```bash
python3 tools/fetch_vendor_deps.py --with-hand --with-orbbec --with-fastrua
python3 tools/deploy_fastrua.py

# harness：系统 site 提供 rclpy/pinocchio/numpy/cv2；不装 opencv-headless（防双加载）
/usr/bin/python3 -m venv --system-site-packages "$PWD/.venvs/fastrua-harness"
C="$PWD/third_party/linkerbot-arm-python/constraints/ros-jazzy.txt"
"$HPY" -m pip install -c "$C" \
  -e './third_party/linkerbot-transport[can]' -e ./third_party/linkerbot-arm-python \
  -e ./third_party/linkerbot-hand-python \
  httpx pillow PyYAML websockets msgpack pytest
"$HPY" -m pip check
```

`fastrua-serve`（独立，不带 system-site）：aarch64 CUDA torch + vLLM + SAM3。优先 NGC PyTorch 容器或 aarch64 wheel；`pip install vllm`（需支持 Qwen3.5 架构的近期版本）+ SAM3（Meta 仓库）+ timm。

## Stage 0 — 服务验证（无机器人，可与适配器开发并行）

```bash
huggingface-cli download Haodong082399/Fast-RUA-9B-SFT --local-dir ./checkpoints/Fast-RUA-9B-SFT
huggingface-cli download facebook/sam3 --local-dir ./checkpoints/sam3
# fastrua-serve 环境内：
MODEL_PATH=./checkpoints/Fast-RUA-9B-SFT SPEC_METHOD=none VLLM_GPUS=0 \
SAM3_CHECKPOINT_PATH=./checkpoints/sam3/sam3.pt TEMPERATURE=0.35 TOP_P=0.9 \
  bash third_party/Fast-RUA/examples/eval/start_eval_server.sh
# 另一终端验收：
curl -s http://127.0.0.1:48710/v1/models
curl -s http://127.0.0.1:48710/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"fast-rua-9b-sft","messages":[{"role":"user","content":"hi"}],"max_tokens":16}'
curl -s http://127.0.0.1:18300/health   # 按 sam3_server.py 实际端点
```

验收：9B BF16 加载成功、单轮 chat 可用、SAM3 对桌面测试图返回 mask；记录 decode tok/s 作为 Stage D 延迟基线。

回退链（按序）：HF 下载失败 → `modelscope download --model haodong123/Fast-RUA-9B-SFT`；vLLM aarch64 不支持 → SGLang 或 NGC 容器内 vLLM；SAM3 编译失败 → 先跑 A/B（不依赖 SAM3），C/D 阻塞；本机 serving 彻底不可用 → **Mode B**：另一台 GPU 主机跑 `start_eval_server.sh`，Spark 上 `connect_remote_server.sh` 隧道 :48710/:18300（适配器零改动）。

## Stage A — 只读校验

```bash
"$HPY" tools/arm_probe.py --can can_left_arm --side left    # 七轴反馈新鲜、使能全 False
"$HPY" tools/hand_probe.py --can can_left_hand              # O6/left 身份
"$HPY" tools/make_fastrua_config.py --capture-k             # 生成 local config（真实 K/T_base_camera）
ROBOT_CONFIG=third_party/Fast-RUA/harness/config/linkerbot_a7.local.json \
  bash third_party/Fast-RUA/examples/eval/eval_linkerbot_a7.sh   # 默认 --check
```

`check_script.py`：state、look(grid)、当前 TCP 与已知基座点的 `to_pixel` 叠加存图、桌面点 `to_world`。

**验收**：TCP/已知点投影误差 <5–10 px；桌面 to_world z 与实测桌高 ±1 cm、xy 与尺量 ±1 cm；锁文件生效（第二进程被拒）。若现有外参是右臂标的（`robot_side≠left`），先用 `tools/calibrate_eye_to_hand*.py` 对左臂重标。`T_palm_tcp` 轴向用 `--palm-xyz/--palm-rpy` 调整并重新投影确认。操作者目视叠加图签字后，把 local config 的 `calibration_review.status` 改为 `"validated"`（附日期/残差）。

## Stage B — 微动烟测（现场看护）

```bash
ALLOW_MOTION=1 ROBOT_CONFIG=...local.json \
  bash third_party/Fast-RUA/examples/eval/eval_linkerbot_a7.sh \
  --script third_party/Fast-RUA/harness/src/rua_harness/real/linkerbot_a7/smoke_motion.py \
  --allow-motion --manual-stop
```

桌面上方 ≥15 cm 安全高度，±3 cm 三轴微动 + 空手开合，0.05 m/s。

**验收**：每段 settle 且终点误差 <5 mm/<0.02 rad；guard 拒绝越界目标；Ctrl+C/q 立即停且审计落盘；并发启动被 flock 拒；O6 开合到位、电流正常。签字后进 C。

## Stage C — 感知干跑（只读）

```bash
SAM3_URL=http://127.0.0.1:18300 ROBOT_CONFIG=...local.json \
  bash third_party/Fast-RUA/examples/eval/eval_linkerbot_a7.sh \
  --script third_party/Fast-RUA/harness/src/rua_harness/real/linkerbot_a7/perception_check.py
```

桌面放一个 DN110 管件；`find`→`measure` 打印 center/top/size/grip_yaw，与尺量对比。

**验收**：center xy/top z ±1–2 cm；mask 目视正确；grip_yaw 沿管件轴向。超差回 Stage A 查 K/外参/TCP，不进 D。

## Stage D — 9B 闭环抓放（现场看护）

```bash
ALLOW_MOTION=1 \
MODEL_PATH=./checkpoints/Fast-RUA-9B-SFT SPEC_METHOD=none VLLM_GPUS=0 \
SAM3_CHECKPOINT_PATH=./checkpoints/sam3/sam3.pt \
ROBOT_CONFIG=...local.json TEMPERATURE=0.35 TOP_P=0.9 \
TASK="Pick up the DN110 pipe fitting lying on the table and place it into the tray on the right." \
  bash third_party/Fast-RUA/examples/eval/eval_linkerbot_a7.sh
```

Mode A 一键起 SAM3+vLLM+gateway；Stage 0 服务常驻则省略 `MODEL_PATH` 走本地直连。任务是**桌面静止抓放，不做传送带动态拦截**。step_limit 默认 600。

**验收**：模型自主完成 find→measure→预抓→下探→close→抬升→放置→open；成功由操作者判定；`runs/` 下 cells.jsonl 无未捕获错误、controller-audit.json 完整；记录每轮延迟。失败模式（抓偏/捏不住）调 TCP/闭合预设，**不放宽安全栏**。

## 已知限制

- **vLLM 注意力后端**：Spark 驱动 CUDA 13.0 无法加载 vLLM 0.36 wheel 预编译 FA2/FA4 核（`cudaErrorUnsupportedPtxVersion`）。`eval_linkerbot_a7.sh` 自带后端启动器，默认 `--attention-backend TRITON_ATTN`（JIT，可用 `ATTENTION_BACKEND` 覆盖）；手动起服务时也必须带此参数。实测 9B chat 往返约 0.85 s。
- **ml_dtypes**：serve 环境需 `ml_dtypes==0.5.1`（0.7.0 与 numpy 1.26 ABI 不兼容，xgrammar/tvm_ffi 导入崩溃）。
- **SAM3 权重**：HF `facebook/sam3` 需审批；用 ModelScope 同名镜像 `modelscope download --model facebook/sam3 sam3.pt`。
- Spark 内存带宽下 9B 每轮工具调用约 5–15 s，闭环分钟级；静态任务可接受，后续可试 DFlash v1（`z-lab/Qwen3.5-9B-DFlash`）。
- O6 非平行夹爪、`width_m` 名义值、`holding` 启发式：prompt 已明示，先 DN110（已有成功先例）再泛化。
- 无腕部相机：insert/精密对位不可靠，prompt 限定 top-down 抓放。
- 无碰撞检测：安全栏只挡桌高/工作空间/IK，路径间隙靠人工看护。