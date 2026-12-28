# Fast-RUA 接入（左 A7 + O6 左手）

把官方 [roboterax/Fast-RUA](https://github.com/roboterax/Fast-RUA)（实时 robot-use agent）接到本工作区的 LinkerBot 左 A7 + O6 左手 + Orbbec Gemini 外部 RGB-D 相机。模型通过 `robot.*` 工具写 Python 控制机械臂；本目录是**唯一需要版本管理的适配层**。

## 边界

- 上游克隆在 `third_party/Fast-RUA`（Git 忽略，固定提交见 [upstream.json](upstream.json)）。核心 harness（`runtime/`、`kernel/`、`vision/`、`benches/`、`real/franka/`、`serving/`、`_common.sh`）**零改动**，`tools/deploy_fastrua.py` 部署前强制校验。
- 本目录镜像上游目标路径，`tools/deploy_fastrua.py` 复制注入并写 sha256 清单（`--check` 审计、`--remove` 撤回）。
- 模型面 API 契约与上游 `real/franka/robolab_proxy.py` 逐字一致（`fastrua/tests/test_proxy_contract.py` 对照校验），姿态换算一律经 `benches/pose.py` 约定与本工作区 `pose_matrix_to_zyx`/`_zyx_matrix` 矩阵互换。

## 布局

| 路径 | 职责 |
| --- | --- |
| `harness/src/rua_harness/real/linkerbot_a7/controller.py` | A7+O6 持久 CAN 控制、安全栏（allow_motion 门、calibration_review 门、桌高地板+工作空间盒、全路径多初值 IK 预检、0.3 rad 关节位移上限、异常急停并锁死后续运动、带载不自动失能） |
| `.../cameras.py` | 单目 Orbbec Gemini（持久 rclpy 订阅 /gemini，K 动态校验，640×360 半像素缩放）；无腕部相机，wrist 请求明确拒绝 |
| `.../host.py` | `LinkerBotBackend`（复刻上游 RealBackend 桥接契约）+ `LinkerBotHost(ArmHost)` |
| `.../proxy.py` | 模型面 `robot.*`，逐字复制上游 robolab_proxy（仅改硬件 docstring） |
| `.../session.py` / `__main__.py` | Episode 集成与 CLI（默认只读；`--allow-motion` 需标定签字） |
| `.../check_script.py` / `smoke_motion.py` / `perception_check.py` | Stage A/B/C 脚本细胞 |
| `harness/prompts/linkerbot_a7/` | 系统提示（硬件事实：O6 二值开合、名义宽度、单视角、DN110 领域） |
| `harness/config/linkerbot_a7.example.json` | 配置模板；现场用 `tools/make_fastrua_config.py` 生成 local |
| `examples/eval/eval_linkerbot_a7.sh` | 启动脚本（source 上游 `_common.sh`，默认 `--check`） |
| `tests/` | Windows 可跑的离线单测（全 mock，无 CAN/ROS） |

## 复用与约定

- IK/到位判定复用 `tools/goto_pose.py`（`_solve_ik`/`_settle`/`_pose_errors`）；O6 开合复用 `tools/grasp_pipe.py`（`connect_o6`/`close_o6`）；相机驱动生命周期复用 `tools/grasp_camera.py`。
- A7 构造 `tcp_offset=[0,0,0]`；适配器自维护 `T_flange_tcp = flange_to_palm_transform("left") @ T_palm_tcp`（O6 安装有旋转，SDK 偏移只支持平移）。
- O6 百分比 0%=屈曲、100%=伸展；`gripper` 仅二值：open=[100]×6，close=DN110 预设 [40,7,0,0,0,0]（config 可切通用预设）。`width_m` 是名义值，`holding` 是启发式，抓后必须 look 确认。
- `home()` 回 episode 开场 TCP，不回关节零位（左臂零位由现场 `tools/home_left_arm_zero.sh` 人工确认后作为起始姿态）。

## 运行查看器（只读网页）

`viewer/` 是统一的运行记录网页：运行列表、单运行时间线（模型 reply/代码/输出/robot 调用/图片）、状态表与 TCP 2D 轨迹、运行中实时跟随。**纯 stdlib + 原生 JS，零新依赖；纯只读，不向机器人发任何命令**，也不注入上游。

```bash
python fastrua/viewer/server.py                 # 默认读 third_party/Fast-RUA/harness/results 与 runs/
python fastrua/viewer/server.py --results-root /path/to/results --port 5014
# 远程 Spark：本机开隧道后浏览器打开 http://127.0.0.1:5014
ssh -L 5014:127.0.0.1:5014 spark
```

记录格式来自上游 `runtime/records.py`：cells/events/states 增量追加（可实时 tail），pictures/frames JPEG 落盘，transcript/result 结束时写（有无 result.json 区分 running/sealed）。file 端点严格限制在运行目录内。

## 真机控制台（可控制，loopback+隧道）

`console/` 是**可写**控制台：服务启停（vLLM/gateway/SAM3/相机驱动/robot_ui）、episode 启动/三段停止、手动点动（代理既有 `robot_ui` :8000，不修改它）、E-STOP latch、操作审计。stdlib + 原生 JS，零新依赖。

```bash
python fastrua/console/server.py --port 8801     # Spark 上，默认 127.0.0.1
ssh -L 8801:127.0.0.1:8801 spark                # 本机隧道后浏览器开 http://127.0.0.1:8801
```

安全契约：运动类操作需**操作员在场勾选（会话 token）+ calibration_review=validated + 无占用冲突**；CAN 互锁由控制台拥有（episode 启动前要求/代为 disconnect robot_ui 左设备；episode 期间点动 409）；点动步长上限 0.03 m / 0.1 rad、速度 ≤30%、笛卡尔目标过桌高地板+工作空间盒；E-STOP 后需显式确认解除；SIGKILL 需二次确认。审计 `runs/console/console-audit.jsonl`。

端口表：8000 robot_ui（既有真机点动 UI）· 8800 fast-rua-console（既有 LIBERO 控制台）· 8876 其结果查看器 · **8801 本控制台** · **5014 只读运行查看器** · 18080 vLLM · 48710 gateway · 18300 SAM3。

## 一键服务栈（stack.py）

```bash
python3 fastrua/stack.py status                 # 7 个服务三态
python3 fastrua/stack.py start                  # camera_driver sam3 vllm gateway viewer console（幂等，等健康）
python3 fastrua/stack.py stop                   # 逆序停默认集合（robot_ui 不动）
python3 fastrua/stack.py restart vllm           # 单个服务
python3 fastrua/stack.py start robot_ui         # 既有常驻服务仅显式指名才管
```

日志 `runs/stack/<name>.log`；episode 运行中拒绝停核心服务；vLLM 健康等待上限 600s（`--no-wait` 跳过）。复用 console/services.py 注册表，stdlib only，不碰 CAN。

## 开发机检查

```bash
python tools/fetch_vendor_deps.py --with-fastrua   # 拉上游（固定提交）
python tools/deploy_fastrua.py                     # 注入 + 清单校验
python -m pytest -q fastrua/tests                  # 离线单测（含契约对照）
```

Spark 部署、环境准备与 Stage 0/A–D 分阶段验收见 [docs/fastrua-spark.md](../docs/fastrua-spark.md)。真机阶段每阶段需操作者签字；B/D 全程手放急停。