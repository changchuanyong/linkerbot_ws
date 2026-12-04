# A7 + O6 MuJoCo 仿真架构

## 目标与事实边界

抓取入口为 `python -m pipe_sorting.grasp`。两种后端共用阶段顺序、异常停止和结果报告。当前任务是在固定桌面工位上提起一件直立 DN110。

| | MuJoCo 左臂 | 实机右臂 |
| --- | --- | --- |
| 目标来源 | 固定 MJCF 场景中的管件位姿 | 标定后的视觉桥发布基座系 TCP 候选和管件原点 |
| 执行 | MuJoCo IK、力矩控制和手指接触 | A7 关节反馈与分段 IK，O6 六轴角度及电流反馈 |
| 抬升证据 | 自由管件离桌、手指接触力、稳定保持 | 手部夹持反馈，另以新时间戳的视觉观测验证管件原点抬升 |
| 收尾 | 在保持结束时停止仿真 | 管件回到原工位，开手、撤回 |

`grasp_cycle.run_cycle` 调用准备、张手、接近、下探、闭合、抬升、验证和收尾。实机在运动前、下探前和闭合前重新检查目标。失败报告保留最后完成的阶段和已取得的证据；带载失败转入现场处置。

MuJoCo 使用 `a7_o6_robot_sim/mujoco/a7_o6_dn110.xml`，左臂从参考初始姿态 `HOME_LEFT` 开始。实机采用右臂 SDK 的 `Base_Link` 和现场标定的 TCP。两者的基座、左右手势、力矩与电流单位各自配置。Windows 和 Spark ARM64 均已通过标称场景的动力学抓取。Spark 上管件上升 101.94 mm，在 0.40 s 保持期内通过离桌与夹持检查。

实机入口适用于相机可持续观察单件管件、路径已在现场核定的静止工位。不停带分拣还需要跟踪同一工件、估计速度与时延、生成定时拦截轨迹，并验证整臂避碰和放置区。当前静态程序的原位回放不适用于移动传送带。[运行与标定](../src/pipe_sorting/README.md)

## 第三方依赖决策

| 依赖 | 用途与状态 |
| --- | --- |
| `linkerbot-transport` | 保留；仅供实机 SDK/CAN 通信。 |
| `linkerbot-arm-python` | 保留；实机 A7 SDK、反馈及 IK/FK 对照，不被仿真后端导入。 |
| `linkerbot-hand-python` | 实机后端的 O6 身份、状态和夹持控制。 |
| `xiaobing_code` | 保留为 MuJoCo 参考模型源；`--with-sim-reference` 固定到 `ea57a124dcf69206755c8a0ffc88b1ecfb2508b0`。模型和网格都在该检出中。 |
| `linkerbot-arm-ros2` | 仅保留为可选实机驱动；当前带本地 A7/CAN 改动，且配置有 `auto_enable: true`，不得作为仿真入口。 |
| `linkerhand-ros2-sdk` | 暂停使用；当前本地改动配置为 `L20-11` 和 `/dev/ttyUSB0`，与 O6 仿真目标不匹配。改动保存前不删除其检出。 |
| `linker-sim-assets` | 已从本地删除；当前 A7/O6 MJCF 自带所需网格，运行不依赖此仓库。 |
| `linker-sim-mujoco` | 已从本地 `third_party/` 删除；这是 AR5/LW-v0 场景，不是 A7/O6 仿真后端。 |

根仓库忽略 `third_party/`，因此依赖提交号必须由 `tools/fetch_vendor_deps.py` 等受版本控制的清单记录；不要以根仓库 `git status` 干净推断 ignored 子仓库没有修改。
