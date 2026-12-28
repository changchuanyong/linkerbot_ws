# SDK/CuRobo 离线 A/B

该工具只使用离线输入，不连接 ROS、CAN、相机或 `HardwareBackend`。

输入文件包含起始 7 关节角和一个或多个 TCP 目标段：

```json
{
  "scenarios": [
    {
      "scenario_id": "fixed-001",
      "source": "fixed",
      "side": "right",
      "tcp_offset_m": [0.0, 0.0, 0.0],
      "start_joints": [0, 0, 0, 0, 0, 0, 0],
      "segments": [
        {"name": "pregrasp", "target_pose_zyx": [0.3, 0.1, 0.3, 0, 0, 0]},
        {"name": "contact", "target_pose_zyx": [0.3, 0.1, 0.2, 0, 0, 0]},
        {"name": "lift", "target_pose_zyx": [0.3, 0.1, 0.3, 0, 0, 0]}
      ]
    }
  ]
}
```

## 碰撞模型

- A7 运动学使用 SDK 右臂 URDF（`a7__right.urdf`）。
- A7 碰撞球为右臂 STL 网格的四球 k-means 覆盖（3 mm 余量），附着在 SDK 连杆坐标系；右肘网格按 SDK 肘部坐标系做 y 镜像。
- O6 使用固定 2x2x2 球包络，覆盖张开和闭合状态的保守手部包围盒。
- 自碰撞忽略同一条链上相邻两节以内、以及 TCP 与腕部/手部连杆之间的球对。
- 固定工位场景包含桌面和 DN110 圆柱（取厂商 `a7_o6_dn110` 场景，按右肩俯仰关节对齐 SDK URDF 坐标系；DN110 镜像到右臂侧）。
- 碰撞检查按阶段切换：`pregrasp`/`approach` 的 DN110 为世界物体；`contact`/`descend` 允许工具（O6 包络和 TCP）与 DN110 接触；`lift` 将 DN110 作为附着到 TCP 的物体。
- 报告中的 `min_non_contact_clearance_m` 为非接触球对（含桌面、DN110 和自碰撞）的最小间距，负值表示碰撞。

## Spark 上运行

```bash
source /opt/ros/jazzy/setup.bash
A7_PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
GPU_PY="$HOME/curobo-venv/bin/python"
export PYTHONPATH="$PWD:$PWD/tools"
"$GPU_PY" tools/curobo_ab.py --input targets.json --sdk-python "$A7_PY" \
  --random-count 32 --json-out curobo-ab.json --csv-out curobo-ab.csv
"$GPU_PY" tools/curobo_viz.py --report curobo-ab.json
```

SDK 和 CuRobo 独立求解。CuRobo 失败不会自动切换 SDK，也不会发送硬件命令。

## 批量 IK 与粗细搜索

`tools/curobo_search.py` 默认使用 cuRobo 批量 IK，每个目标使用 8 组初值。`--backend sdk` 切换到 SDK 并行 IK。`--collision mesh` 使用 cuRobo GPU 正运动学和 Warp，检查 A7 连杆球、O6 固定包络、U009 碰撞网格和传送带。

GPU 与 SDK 使用各自的 Python 环境。SDK 加网格筛选时用 GPU 环境启动并指定 SDK 子进程解释器。SDK 在 `--collision none` 下可以直接从 SDK 环境运行。请勿把 GPU 的 site-packages 加入 SDK 的 `PYTHONPATH`，ROS Jazzy 的 Pinocchio 和 GPU 环境可能使用不同的 NumPy ABI。原离线 A/B 的 `--historical` 接受可选日志，每次运行使用单一臂侧和 TCP 偏移。

```bash
"$A7_PY" tools/curobo_capture.py --case config/curobo/u009_spark_replay.json --out u009-targets.json
"$GPU_PY" tools/curobo_search.py --input u009-targets.json --mode original --out u009-original.json
"$GPU_PY" tools/curobo_search.py --input u009-targets.json \
  --distances .16 .20 --azimuths 30 60 --rolls 0 12 --fine-step 2 \
  --warmup 3 --repeat 20 --out u009-search.json
"$A7_PY" tools/curobo_search.py --input u009-targets.json --backend sdk --sdk-python "$A7_PY" \
  --collision none --mode sweep --sizes 659 --warmup 1 --repeat 3 --out u009-sdk.json
"$GPU_PY" tools/curobo_search.py --input u009-targets.json --mode sweep \
  --warmup 3 --repeat 20 --out u009-gpu-sweep.json
```

输入包含 A7 的起始关节、TCP 偏移和每个候选的预抓取、抓取、抬升 4×4 变换矩阵。启用网格筛选时需提供 U009 位姿、物体边界和带面尺寸与中心，均采用 A7 URDF 基座坐标，单位为米。仓库中的回放用例使用一帧历史管件位姿、起始关节和从管件底面推算的带面高度。

`original` 报告三个阶段的独立 IK 和串联筛选结果。`search` 先在抓取阶段筛出 IK 可解的原始候选，再采样预抓取距离、基座 Z 轴方向扰动和绕接近方向的掌心旋转。每阶段用上一个关节解作为首个初值，精筛集中在预抓取间隙较好的候选附近。`--all-anchors` 可做全库采样对照。

`sweep` 对超过输入规模的批次重复目标以测吞吐，报告独立目标和有效解数量、P50/P95、首次耗时与峰值内存。启用网格时，也会独立计时整臂碰撞检查。筛选范围为离线阶段端点。手指接触、连续轨迹和真机执行需要单独验证。


## 测试

本地（不需要 CuRobo）：

```bash
python -m pytest -q tools/tests/test_curobo_offline.py tools/tests/test_curobo_batch_search.py
```

Spark（A7 venv，真实 SDK 基线）：

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/tools:/opt/ros/jazzy/lib/python3.12/site-packages:$PWD/third_party/linkerbot-arm-python/src:$PWD/third_party/linkerbot-transport/src" \
  ~/linkerbot_ws/.venvs/linkerbot-arm-jazzy/bin/python -m pytest -q tools/tests/test_curobo_offline_sdk.py
```

Spark（GPU venv，CuRobo；该 venv 没有 pytest，直接运行测试文件）：

```bash
PYTHONPATH="$PWD:$PWD/tools:/home/zentek/linkerbot_ws/third_party/linkerbot-arm-python/src:/home/zentek/linkerbot_ws/third_party/linkerbot-transport/src" \
  "$GPU_PY" tools/tests/test_curobo_offline_spark.py
PYTHONPATH="$PWD:$PWD/tools" "$GPU_PY" tools/tests/test_curobo_batch_spark.py
```
