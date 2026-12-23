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
export PYTHONPATH="$PWD/tools:$PWD/third_party/linkerbot-arm-python/src:$PWD/third_party/linkerbot-transport/src:$PWD/.venvs/fdpose-unified/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
"$A7_PY" tools/curobo_ab.py --input targets.json \
  --historical Log/upgrade-validation/s4-recheck.json \
  --random-count 32 --json-out curobo-ab.json --csv-out curobo-ab.csv
"$A7_PY" tools/curobo_viz.py --report curobo-ab.json
```

SDK 和 CuRobo 独立求解。CuRobo 失败不会自动切换 SDK，也不会发送硬件命令。

## 测试

本地（不需要 CuRobo）：

```bash
python -m pytest -q tools/tests/test_curobo_offline.py
```

Spark（A7 venv，真实 SDK 基线）：

```bash
cd /tmp/curobo-offline-test
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PYTHONPATH="$PWD:$PWD/tools:/opt/ros/jazzy/lib/python3.12/site-packages:$PWD/third_party/linkerbot-arm-python/src:$PWD/third_party/linkerbot-transport/src" \
  ~/linkerbot_ws/.venvs/linkerbot-arm-jazzy/bin/python -m pytest -q tools/tests/test_curobo_offline_sdk.py
```

Spark（GPU venv，CuRobo；该 venv 没有 pytest，直接运行测试文件）：

```bash
cd /tmp/curobo-offline-test
PYTHONPATH="$PWD:$PWD/tools:/home/zentek/linkerbot_ws/third_party/linkerbot-arm-python/src:/home/zentek/linkerbot_ws/third_party/linkerbot-transport/src" \
  ~/linkerbot_ws/.venvs/fdpose-unified/bin/python tools/tests/test_curobo_offline_spark.py
```
