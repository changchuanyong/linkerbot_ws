# A7 + O6 MuJoCo 仿真架构

## 目标与事实边界

首个目标是探索 A7 + O6 对 DN110 管件的接近、抓取和接触控制；不连接真实机械臂或灵巧手。

当前模型入口为 `third_party/xiaobing_code/a7_o6_robot_sim/mujoco/a7_o6_dn110.xml`。参考工程的 URDF 描述包用于 ROS 可视化，MuJoCo MJCF 定义了双 A7、双 O6、桌面和 DN110 自由物体。传送带和通用 MuJoCo 控制桥仍待实现。MuJoCo 3.17.0 在 Windows 和 Spark ARM64 上均已通过模型加载，Spark 也通过初始状态的 EGL 离屏渲染。模型来源资产许可仍待确认。[Spark 验证记录](spark-deployment.md#a7--o6-mujoco-仿真独立环境)

当前 `linkerbot_ws` 里的 `pipe_sorting` 仍只做视觉位姿变换与候选 TCP 发布/可选只读 IK；`pipe_sorting.mujoco_grasp` 是一个固定场景、固定初始位姿的抓取烟雾后端，由 `tools/grasp_sim.py` 调用（尚未拆成独立的 `pipe_sorting_sim` 进程）。还没有运动规划器、抓取状态机、传送带或闭环策略。下面是采用的分阶段架构，不把尚未实现的组件描述成已有能力。

## 进程与接口

```text
fdpose（GPU 环境）
  /fdpose/pose : PoseStamped，相机坐标系观测
        │ ROS 2
        ▼
pipe_sorting（ROS 2，项目逻辑）
  时间戳/坐标检查 → 目标跟踪与未来拦截点 → TCP 目标 + 抓取请求
        │ 仿真接口（后续实现）
        ▼
pipe_sorting_sim（独立 MuJoCo 环境，后续实现）
  A7/O6 MJCF → IK → 关节控制器 → MuJoCo 执行器与接触物理
  移动 DN110 / 传送带模型 → 反馈 TCP、关节状态、接触与抓取结果
```

- **策略层只输出 TCP 目标和抓取动作**，不要求用户逐个手动编写七个关节角。
- **MuJoCo 后端**在仿真内部完成 IK 和关节级控制。当前 MJCF 使用力矩型 motor actuator；具体控制律、限幅和增益必须在加载模型后通过小步仿真确认，不能把命令直接当作已验证的控制器。
- **实机后端与仿真后端分离**。后续连接实机时，用 A7 Python SDK 和 O6 Python SDK 实现相同的高层动作接口；仿真启动路径不得导入硬件 SDK、打开 CAN 或调用实机 ROS 2 驱动。
- ROS 2 负责视觉/任务消息；MuJoCo 运行在独立 Python 环境。先用录制或合成 `PoseStamped` 做接口测试，再接 live fdpose。

## 阶段与验收

1. **模型烟雾检查**：用仿真环境的 Python 运行 `tools/inspect_mujoco_model.py --model "$A7_O6_MJCF"`，确认 MuJoCo 可加载 MJCF 并识别 A7/O6 关节与 DN110 模型。Spark 已单独确认 DN110 自由关节和初始帧渲染，交互式 Viewer 的零位、碰撞体和桌面接触检查待做。
2. **静态控制探索**：选单臂，定义 TCP 坐标系和安全工作区；先验证 FK/IK 和限位，再以小步 TCP 增量控制，观察关节状态、碰撞与数值稳定性。调试期间不用手工闭环串口/CAN。
3. **管件抓取**：实现 O6 张开/闭合映射与接触检测，分别测试管外圆夹持、孔口干涉、滑移和抬升；管件碰撞网格为近似模型，摩擦/质量/驱动约束需要标定或做敏感性分析。固定初始位姿的接近 → 合手 → 提起已在 MuJoCo 中跑通一次（`tools/grasp_sim.py`）；随机位姿、质量和摩擦扰动、滑移鲁棒性仍待验证。
4. **不停带任务**：添加传送带几何与速度、移动管件，并在仿真观测中加入可配置的延迟/噪声。控制使用带时间戳的视觉位姿估计未来拦截点；仿真真值速度只用于评测，不提供给策略。
5. **视觉软件在环**：订阅 `/fdpose/pose`，核对相机到 A7 基座标定、目标/TCP 约定和位姿时延；使用 ROS domain 隔离的录制/合成数据做回放。
6. **实机验证另立安全门**：确认标定、TCP、反馈新鲜度、工作区/碰撞保护和急停流程后，才单独启用实机 SDK。通过仿真不等于可直接上机。

## 第三方依赖决策

| 依赖 | 用途与状态 |
| --- | --- |
| `linkerbot-transport` | 保留；仅供实机 SDK/CAN 通信。 |
| `linkerbot-arm-python` | 保留；实机 A7 SDK、反馈及 IK/FK 对照，不被仿真后端导入。 |
| `linkerbot-hand-python` | 可选保留；未来 O6 实机验证，模拟手不调用它。 |
| `xiaobing_code` | 保留为 MuJoCo 参考模型源；`--with-sim-reference` 固定到 `ea57a124dcf69206755c8a0ffc88b1ecfb2508b0`。模型和网格都在该检出中。 |
| `linkerbot-arm-ros2` | 仅保留为可选实机驱动；当前带本地 A7/CAN 改动，且配置有 `auto_enable: true`，不得作为仿真入口。 |
| `linkerhand-ros2-sdk` | 暂停使用；当前本地改动配置为 `L20-11` 和 `/dev/ttyUSB0`，与 O6 仿真目标不匹配。改动保存前不删除其检出。 |
| `linker-sim-assets` | 已从本地删除；当前 A7/O6 MJCF 自带所需网格，运行不依赖此仓库。 |
| `linker-sim-mujoco` | 已从本地 `third_party/` 删除；这是 AR5/LW-v0 场景，不是 A7/O6 仿真后端。 |

根仓库忽略 `third_party/`，因此依赖提交号必须由 `tools/fetch_vendor_deps.py` 等受版本控制的清单记录；不要以根仓库 `git status` 干净推断 ignored 子仓库没有修改。
