# A7 头部相机标定

[操作手册](../../docs/charuco-calibration.md) · [A4 标定板](../../output/pdf/charuco-5x5-25mm-a4.pdf) · [抓取入口](../grasp_pipe.py)

在工作区根目录运行。以下命令只显示帮助，不连接相机或机械臂。

```bash
PY="$PWD/.venvs/linkerbot-arm-jazzy/bin/python"
"$PY" tools/calibration/calibrate_eye_to_hand_manual.py --help
"$PY" tools/calibration/calibrate_eye_to_hand.py --help
"$PY" tools/calibration/calibration_quality.py --help
```

| 模块 | 职责 |
| --- | --- |
| [calibrate_eye_to_hand_manual.py](calibrate_eye_to_hand_manual.py) | 手动拖动、只读关节反馈，默认采集 40 组 ChArUco 位姿 |
| [calibrate_eye_to_hand.py](calibrate_eye_to_hand.py) | RGB-D、PnP、手眼初值、结果保存和自动运动。只看相机时使用 `--preview-only --target charuco` |
| [charuco_board.py](charuco_board.py) | 标定板尺寸、字典、角点识别和映射 |
| [calibration_stillness.py](calibration_stillness.py) | 检查关节与末端在采集窗口内的变化 |
| [charuco_refinement.py](charuco_refinement.py) | 全局重投影优化、权重和雅可比矩阵诊断 |
| [calibration_quality.py](calibration_quality.py) | `analyze` 做权重和重采样对照，`observe` 用相机记录参考点，`template` 生成空表，`validate` 做物理验收 |
| [calibration_acceptance.py](calibration_acceptance.py) | 检查复核批次、18 个测点、执行前的验收证据和现场相机身份 |

现场数据仍在工作区根目录的 `camera_calibration/`，抓取默认读取 `camera_calibration/calibration.json`。验收工具只在通过时另存 `validated.json`，不会覆盖正式外参。

三个命令入口都在 `tools/calibration/`。同步到 Spark 时请连同整个目录和上层共享工具一起部署。离线回归测试仍在 [tools/tests](../tests/)，运行命令见[手册第 3 节](../../docs/charuco-calibration.md#3-离线自测)。
