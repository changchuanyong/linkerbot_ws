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

这些文件是项目核心代码的整理副本，运行时仍建议从项目根目录执行，以便使用根目录下的 `guiji/`、机器人资产和 MuJoCo 环境：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 linker/bin/python run_conveyor.py \
  --object-model dn110mm-U009 --pose-source rgbd
```
