# DN110 弯管传送带验证

`scripts/run_conveyor.py --object-model dn110mm-U009` 加载
`guiji/dn110mm-U009_body.xml` 的原生 1,521 块凸碰撞网格及原始惯量，
使用 `dn110mm-U009_grasp_library/library.json`。物体为自由刚体，
没有抓取吸附或焊接；六个手部驱动采用库中的力矩 PD 控制参数，
五组关节耦合由 MuJoCo 约束求解。

候选转换为 `T_world_palm = T_world_object @ T_object_palm`，包含完整旋转。
两种抓法和两个管口共同进入候选池；每个候选保留自己的闭合目标。
沿用已有机械臂 IK、路径碰撞检查、接近、插入、闭合、抬升和保持流程。
默认位姿来源为 RGB-D；`--pose-source simulation` 仅用于明确标注的诊断，
其结果不能算作视觉验证。两种模式均保留物理碰撞与动态物体。

## 稳定姿态随机摆放

DN110 的初始加载和每轮重置现在采用原生碰撞模型落稳后的姿态
（物体局部 X 轴 roll 为 22°），再左乘世界 Z 轴的随机 yaw：
`R_world_object = Rz(yaw) @ Rx(22°)`。只扰动平面位置和 yaw，
不再从零 roll 开始等待物体翻滚落稳。放置高度按旋转后的全部碰撞
顶点最低点计算，距带面预留 0.2 mm；平面采样边界也使用该姿态下
的几何范围。物体坐标系及 library 中的相对 palm pose 保持原定义，
初始姿态不输入视觉估计器。

停带隔离验证使用原生质量、全部 1,521 块碰撞网格和传送带相同的
接触参数，保留自由关节，不添加固定约束或额外滚动阻尼。
六种 yaw（-175、-90、0、55、90、125°）与随机 XY 各运行 4 秒：
最大转角约 0.036°，最大位移约 0.296 mm（包含初始落稳）。
结果保存于 `outputs/dn110_stable_spawn_validation.json`。
这验证的是初始支撑稳定性，不代表新的随机抓取成功率。

## 已验证的停带定位诊断

2026-12-08：单次试验首个执行候选成功，拇指在内、四指在外，
实际由拇指与食指夹持。保持 0.5 秒期间，物体坐标原点最低抬升
70.69 mm，支撑接触数为零；最大手物穿透 0.867 mm，最大耦合误差
0.000139 rad。这是固定初始位置、停带、仿真位姿输入的结果，
不代表随机位置或运动传送带的成功率。

在项目根目录运行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 linker/bin/python scripts/run_conveyor.py \
  --object-model dn110mm-U009 --pose-source simulation \
  --fixed-pipe-position --object-pos 0.40 0.02 0.9 --pipe-yaw-deg 90 \
  --conveyor-speed 0 --object-settle-time 20 \
  --grasp-cycles 1 --max-grasp-attempts 3 \
  --intercept-wait-timeout 0 --reach-schedule-horizon 0 \
  --vision-track-frames 3 --library-candidate-limit 80 \
  --online-candidates-per-family 20 --planning-wall-timeout 60 --video-fps 10 \
  --video-output outputs/dn110_arm_diagnostic.mp4 \
  --rgbd-video-output outputs/dn110_arm_diagnostic_rgbd.mp4 \
  --validation-output outputs/dn110_arm_diagnostic.json
```

输出中前 20 秒为自由落稳过程。已保存去掉落稳等待的观看版本：
`outputs/dn110_arm_diagnostic_grasp.mp4`，对应相机视频为
`outputs/dn110_arm_diagnostic_grasp_rgbd.mp4`。

## RGB-D 停带抓取验证

同日以相同场景切回 `--pose-source rgbd`，首个执行候选也成功抬升。
三帧 RGB-D 配准的物体原点误差约 0.09 mm（仿真真值仅用于事后诊断），
手掌跟踪误差 0.692 mm；保持期间最低抬升 70.84 mm，
最大手物穿透 0.872 mm。闭合时拇指约 4.65 N、食指约 4.14 N。

复现时把上面命令的 `--pose-source simulation` 改为 `--pose-source rgbd`，
将 `--planning-wall-timeout` 设为 `90`，`--intercept-wait-timeout` 设为 `2`，
并使用独立输出文件名。

- 完整视频：`outputs/dn110_rgbd_conveyor_test.mp4`
- 去掉落稳等待的抓取视频：`outputs/dn110_rgbd_conveyor_grasp.mp4`
- 对应 RGB-D 视频：`outputs/dn110_rgbd_conveyor_grasp_rgbd.mp4`
- 实测报告：`outputs/dn110_rgbd_conveyor_test.json`
- 抬升截图：`outputs/dn110_rgbd_conveyor_lift.png`

## RGB-D 低速运动抓取验证

2026-12-08：带速 0.01 m/s，RGB-D 测得平移速度约 0.0108 m/s，
首个执行候选成功。保持 0.5 秒期间最低抬升 69.38 mm，支撑接触为零；
闭合时拇指约 4.69 N、食指约 4.18 N，最大手物穿透 0.868 mm。
此轮使用 RGB-D 估计作为规划输入，不使用仿真物体位姿或带速指令预测。
这是一次固定初始位置的低速验证，尚不能说明随机位置、任意 yaw 或高速下的成功率。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 linker/bin/python run_conveyor.py \
  --object-model dn110mm-U009 --pose-source rgbd \
  --fixed-pipe-position --object-pos 0.40 -0.18 0.9 --pipe-yaw-deg 90 \
  --conveyor-speed 0.01 --object-settle-time 20 \
  --grasp-cycles 1 --max-grasp-attempts 2 \
  --intercept-wait-timeout 2 --reach-schedule-horizon 0 \
  --vision-track-frames 3 --library-candidate-limit 80 \
  --online-candidates-per-family 20 --planning-wall-timeout 90 --video-fps 10 \
  --video-output outputs/dn110_rgbd_moving_test.mp4 \
  --rgbd-video-output outputs/dn110_rgbd_moving_test_rgbd.mp4 \
  --validation-output outputs/dn110_rgbd_moving_test.json
```

视频文件已存在时会追加编号，终端输出显示实际路径。

- 已验证完整视频：`outputs/dn110_rgbd_moving_test_2.mp4`
- 去掉落稳等待的抓取视频：`outputs/dn110_rgbd_moving_grasp.mp4`
- 对应 RGB-D 视频：`outputs/dn110_rgbd_moving_grasp_rgbd.mp4`
- 实测报告：`outputs/dn110_rgbd_moving_test.json`

根目录启动器现在沿用脚本按模型选择的插入偏移：DN110 默认 0，
原直管默认 5 mm，避免给弯管库额外添加未经验证的插入量。

## 随机位置与 yaw 批量验证

`--object-yaw-range-deg MIN MAX` 在每轮复位时独立采样 DN110 的世界 z 轴角度。
同一轮的抓取重试保持同一个动态物体。位置采样根据当轮 yaw 计算旋转后的
物体包围盒，以保证初始放置处于带面上；采样 yaw 不输入 RGB-D 配准。
视频标注当轮初始 yaw，每轮 JSON 记录实际初始位置、yaw 和执行结果。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 linker/bin/python run_conveyor.py \
  --object-model dn110mm-U009 --pose-source rgbd --random-seed 7 \
  --object-pos 0.40 -0.18 0.9 --pipe-position-jitter 0.06 0.12 \
  --pipe-yaw-deg 90 --object-yaw-range-deg 55 125 \
  --conveyor-speed 0.01 --object-settle-time 20 \
  --grasp-cycles 4 --max-grasp-attempts 2 \
  --intercept-wait-timeout 2 --reach-schedule-horizon 0 \
  --vision-track-frames 3 --library-candidate-limit 100 \
  --online-candidates-per-family 24 --planning-wall-timeout 60 --video-fps 10 \
  --video-output outputs/dn110_random_xyyaw_seed7.mp4 \
  --rgbd-video-output outputs/dn110_random_xyyaw_seed7_rgbd.mp4 \
  --validation-output outputs/dn110_random_xyyaw_seed7.json
```

2026-12-08 实跑 4 轮，位置半幅扰动为横向 6 cm、纵向 12 cm，
初始 yaw 为 55°–125°，带速 0.01 m/s。结果 **1/4**：第 4 轮抓起并保持
69.24 mm；第 1、2 轮在闭合/抬升时因局部穿透略超 1 mm 阈值失败；
第 3 轮两次重试均在 60 秒 IK/碰撞规划预算内没有找到可达候选。
library 没有被修改，失败样本没有计作成功。

- 带轮次结果标注的视频：[外部视角](/home/sl/Documents/linker-sim/outputs/dn110_random_xyyaw_seed7_review.mp4)、[RGB-D](/home/sl/Documents/linker-sim/outputs/dn110_random_xyyaw_seed7_review_rgbd.mp4)
- 未剪辑的完整视频：`outputs/dn110_random_xyyaw_seed7.mp4` 和 `outputs/dn110_random_xyyaw_seed7_rgbd.mp4`
- 汇总：[逐轮报告](/home/sl/Documents/linker-sim/outputs/dn110_random_xyyaw_seed7_analysis.json)

下一步要提高鲁棒性，应优先在机械臂场景中扩充/排序通过更严格穿透裕量的候选，
并改善低 yaw 时的 IK 可达性；单纯增加自由手 library 数量并不会自动消除这两种失败。

再次验证运动物体时，可在随机验证命令中把 `--reach-schedule-horizon 0` 改为
`--reach-schedule-horizon 4`，让调度器尝试更远的未来拦截时刻。上面的 1/4 结果
仍对应当时实际使用的 0 秒窗口。

2026-12-08 使用稳定支撑姿态重复同一随机种子和范围，重新验证 4 轮。
管道在 RGB-D 观测/跟踪期间 roll 均保持约 22°，未再自行翻滚；结果仍为
**1/4 成功**。第 1、2 轮分别在抬升/闭合时触发约 1.000–1.001 mm 的既有
穿透阈值；第 3 轮两次候选规划均超过 60 秒；第 4 轮抬升并保持，最低
抬升 69.37 mm，最大穿透 0.872 mm。也就是说，稳定重置解决了滚动干扰，
但本次抓取率没有改善，剩余失败来自接触裕量和该位置的 IK/规划可达性。

- 完整验证视频：[外部视角](/home/sl/Documents/linker-sim/outputs/dn110_stable_random_seed7.mp4)、[RGB-D](/home/sl/Documents/linker-sim/outputs/dn110_stable_random_seed7_rgbd.mp4)
- 去掉长落稳等待的查看版：[外部视角](/home/sl/Documents/linker-sim/outputs/dn110_stable_random_seed7_review.mp4)、[RGB-D](/home/sl/Documents/linker-sim/outputs/dn110_stable_random_seed7_review_rgbd.mp4)
- [逐轮分析](/home/sl/Documents/linker-sim/outputs/dn110_stable_random_seed7_analysis.json)

## 缩短接近距离与穿透诊断模式

2026-12-08 按视频复跑相同 4 个随机位置。DN110 的预抓取退让改为按
3 cm、1.5 cm、5 cm 探索；每组 shortlist 按两种抓法与两个管口分组，
重试先尝试上一轮未规划过的候选/退让组合。穿透超过 1 mm 只记入报告，
暂不单独中止或否决抓取；碰撞体、接触和其他成功条件仍然生效。
结果仍为 **1/4**：第 4 轮成功抬升并保持 74.11 mm，穿透峰值 1.203 mm；
第 1 轮虽升高约 49 mm，但保持时仍有带面支撑接触，因此不算抓起；
第 2、3 轮的两次尝试均在 60 秒规划预算内超时。尝试日志确认短退让
和左右两个管口均参与搜索，重试候选也发生变化。当前瓶颈仍是部分姿态
的 IK/路径规划耗时，以及未脱离带面的抓取，不是穿透阈值本身。

- [外部视角查看版](/home/sl/Documents/linker-sim/outputs/dn110_short_approach_penetration_diag_seed7_review.mp4) · [RGB-D 查看版](/home/sl/Documents/linker-sim/outputs/dn110_short_approach_penetration_diag_seed7_review_rgbd.mp4)
- 完整视频：`outputs/dn110_short_approach_penetration_diag_seed7.mp4` 和 `outputs/dn110_short_approach_penetration_diag_seed7_rgbd.mp4`
- [逐轮分析](/home/sl/Documents/linker-sim/outputs/dn110_short_approach_penetration_diag_seed7_analysis.json)

## 感知与运动限制

弯管会在支撑面上滚动；不能直接沿用直管的单轴估计与坐标原点速度。
RGB-D 模式使用已知几何的 SE(3) 配准，并跟踪估计的 CAD 质心拟合平移速度。
目前接近过程仍假定朝向恒定，不预测角速度。物体尚未落稳时，
即使手掌准确到达计划位姿，也可能抓空。

早期运动试验 `outputs/dn110_se3_refined.json` 确认抓空：
手掌跟踪误差 0.43 mm，但物体接近阶段移动约 23 mm，闭合无手指接触。
不能把这个失败归因于闭合力不足，也不能把自由手库中的成功率直接当作机械臂成功率。

## IK shortlist 优化后的随机运动复验

2026-12-09：使用随机种子 19、横向/纵向位置半幅扰动 6/12 cm、yaw 55°–125°、
带速 0.01 m/s、4 秒预测窗口和每个抓取模式/管口最多 8 个候选，运行 4 轮 RGB-D
抓取与抬升。结果 **3/4**。成功的第 2、3、4 轮保持抬升分别为 66.62、71.52、
72.40 mm；使用的 object-centric 候选均来自“拇指在内、四指在外”组，但候选 ID 不同。

第 1 轮首次抓取时拇指/食指均建立了接触力，但保持阶段最低抬升为 -0.77 mm，未能抬起；
同一物体的重试在 60 秒规划预算内未找到可执行路径。该重试报告累计记录 1,152 条
筛选结果，筛选器本身耗时约 29.6 秒，说明缩小单批 shortlist 后，连续检查多个未来
拦截时刻仍会耗尽总预算。其余三轮首个尝试成功，IK 筛选耗时分别约 4.53、0.24、
0.22 秒。此次结果支持候选上限和邻近解热启动在可达场景下能快速找到解，但不表示
困难位置下的规划超时已解决。

- 外部视角视频：`outputs/dn110_ik_optimized_validation.mp4`
- RGB-D 视频：`outputs/dn110_ik_optimized_validation_rgbd.mp4`
- 第 1–4 轮报告：`outputs/dn110_ik_optimized_validation_cycle_0001.json` 至
  `outputs/dn110_ik_optimized_validation_cycle_0004.json`
