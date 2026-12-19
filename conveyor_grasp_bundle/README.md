# Conveyor grasp code bundle

这个文件夹集中保存传送带管道抓取的核心代码、DN110 object-centric grasp library、相关测试和实验说明。

核心流程由 `scripts/conveyor_library_grasp.py` 实现：RGB-D 配准、物体运动估计、候选 palm pose 转换、IK 筛选、路径规划、闭合、抬升和成功判定。

## 文件

- `run_conveyor.py`：项目启动入口的副本。
- `scripts/run_conveyor.py`：MuJoCo 场景、机器人和控制器。
- `scripts/conveyor_library_grasp.py`：抓取主循环和候选选择。
- `scripts/conveyor_dn110.py`：DN110 几何配准与 object-centric pose 转换。
- `scripts/conveyor_kinematic_ik.py`：机械臂快速 IK。
- `scripts/pipe_collision.py`：管道碰撞体辅助代码。
- `grasp_library/`：DN110 抓取库副本。
- `tests/`：对应单元测试。

从工作区根目录运行仿真入口。默认使用随库提供的 DN110-U009 弯头和 `grasp_library/library.json`。旧圆管模式可显式选 `--object-model pipe`，需另备相应抓取库。完整仿真还依赖 `linker_sim`、机器人资产和 MuJoCo 环境。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python conveyor_grasp_bundle/run_conveyor.py \
  --object-model dn110mm-U009 --pose-source rgbd
```

## Spark 固定位置复现

依赖准备与检查见 [Spark 部署](../docs/spark-deployment.md#同机新检出)。从工作区根目录运行下面的单轮仿真。传送带速度为 0.01 m/s，`--arm-kp 900` 仅用于本次仿真，保持程序默认值 500 不变。默认无限循环的入口请显式指定 `--grasp-cycles 1` 做单次验证。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venvs/linkerbot-mujoco/bin/python conveyor_grasp_bundle/run_conveyor.py \
  --object-model dn110mm-U009 --pose-source rgbd --grasp-cycles 1 --no-realtime \
  --fixed-pipe-position --object-pos 0.40 -0.18 0.9 --pipe-yaw-deg 90 \
  --conveyor-speed 0.01 --object-settle-time 20 --max-grasp-attempts 2 \
  --intercept-wait-timeout 2 --reach-schedule-horizon 0 --vision-track-frames 3 \
  --library-candidate-limit 80 --online-candidates-per-family 20 \
  --planning-wall-timeout 90 --video-fps 10 --arm-kp 900
```

2026-12-19 在 Spark 同一初始条件下两次复跑，均在第二次尝试通过当前保持判据。25 个保持样本中最低抬升 79.40 mm，无带面支撑接触。最大穿透 2.27 mm，当前 DN110 判据记录该项但不据此否决。默认增益的同位置验证未通过，随机工位的成功率还未确定。

仿真后端对场景内的机器人关节检查单自由度，允许独立的自由管件。关节 PD 走模型电机并受电机限幅，臂重力补偿走独立外力通道。抓取库接管手部时清除原有开手目标。仿真电机限幅不包含额外重力补偿，也不证明真机限力。

## 测试数据

在根目录运行 `python -m pytest -q -rs conveyor_grasp_bundle/tests`。当前随库分发的是 DN110-U009 弯头的 `library.json` 和 `object.json`。旧圆管的三项文件测试另需在本目录的 `grasp_library/` 中放置以下原始文件。

- `pipe_od150_id138_length100_mass100g_o6_left_v2.json`
- `pipe_od150_id138_length100_mass100g_o6_left_v6.json`
- `pipe_thumb_inside_lift100_close65_v6.json`

缺少文件时，对应的测试显示跳过。独立的合成圆管测试使用同一组断言检查朝上管口采样、不同抓取库的闭合参数和重力方向保持。合成数据只在测试内存中使用，不能用于实机或证明旧抓取库有效。
