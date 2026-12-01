# linkerbot_ws

Linkerbot A7 / A7 Lite / P7 机械臂 ROS2 工作区。

本仓库不包含上游源码，只把三个上游仓库作为 **Git submodule** 固定在已验证的提交上，
相当于一份可复现的装配单。

| 子模块 | 上游仓库 | 本地路径 |
| --- | --- | --- |
| `linkerbot-transport` | https://github.com/linker-bot/linkerbot-transport | `linkerbot-deps/linkerbot-transport` |
| `linkerbot-arm-python-sdk` | https://github.com/linker-bot/linkerbot-arm-python-sdk | `linkerbot-deps/linkerbot-arm-python` |
| `linkerbot-arm-ros2-sdk` | https://github.com/linker-bot/linkerbot-arm-ros2-sdk | `src/linkerbot-arm-ros2` |

固定提交以 `git submodule status` 为准。

## 获取与更新

新机器：

```bash
git clone --recurse-submodules <本仓库地址>
```

已经克隆过：

```bash
git submodule update --init --recursive          # 检出记录的提交
git submodule update --remote --recursive        # 跟随各上游 main（需自行验证）
```

## 运行环境

上游文档要求 ROS2 与 SDK 组合严格对应：

| 系统 | ROS2 | Python |
| --- | --- | --- |
| Ubuntu 22.04 | Humble | 3.10 |
| Ubuntu 24.04 | Jazzy | 3.12 |

pip 依赖必须装进**用系统解释器创建**、带 `--system-site-packages` 的 venv，
这样 `rclpy`（APT 安装、绑定系统 Python）与 `linkerbot_arm`（pip 安装）才能同时导入：

```bash
source /opt/ros/jazzy/setup.bash
/usr/bin/python3 -m venv --system-site-packages ~/.venvs/linkerbot-arm-jazzy
source ~/.venvs/linkerbot-arm-jazzy/bin/activate

# 约束文件来自当前工作区里的 ROS2 仓库
ARM_CONSTRAINTS=$(python src/linkerbot-arm-ros2/scripts/check_ros_environment.py --print-constraints)
python -m pip install --upgrade -c "$ARM_CONSTRAINTS" 'pip<26' setuptools wheel 'packaging>=24.2'
python -m pip install -c "$ARM_CONSTRAINTS" -e './linkerbot-deps/linkerbot-transport[can]'
python -m pip install -c "$ARM_CONSTRAINTS" -e ./linkerbot-deps/linkerbot-arm-python
python src/linkerbot-arm-ros2/scripts/check_ros_environment.py
```

`ros-jazzy-pinocchio`（或 `ros-humble-pinocchio`）由 APT 提供，**不要**再装 SDK 的
`[kinetix]` extra，否则会与 APT 的 Pinocchio / NumPy 版本冲突。

## 构建与启动

```bash
cd <工作区根目录>
source /opt/ros/jazzy/setup.bash
source ~/.venvs/linkerbot-arm-jazzy/bin/activate

python /usr/bin/colcon build --packages-select linker_arm_ros2 --symlink-install
head -n 1 install/linker_arm_ros2/lib/linker_arm_ros2/arm_node   # 必须指向 venv 的 python
source install/setup.bash

ros2 launch linker_arm_ros2 single_arm.launch.py            # 左臂
ros2 launch linker_arm_ros2 single_arm.launch.py side:=right # 右臂
ros2 launch linker_arm_ros2 dual_arm.launch.py               # 双臂
```

启动前确认 `src/linkerbot-arm-ros2/config/arm_config.yaml` 中的 `arm_type`、
`left_arm` / `right_arm` 与实机 CAN 接口一致；首次上机建议 `auto_enable: false`。

CAN 为经典 CAN、1 Mbit/s，Linux 上先配置链路：

```bash
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
```

## 本机说明

当前工作区在 Windows 上维护，只用于阅读和改动源码；ROS2 节点需要在 Ubuntu 上运行
（如 DGX Spark，Ubuntu 24.04 / aarch64 / ROS2 Jazzy）。该机器上已验证：
`check_ros_environment.py` 通过、6 组 URDF FK 正常、`colcon build` 成功、
`arm_node` shebang 指向 venv、无硬件测试 323 项通过。
