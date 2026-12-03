# 硬件与 CAN 映射（Spark 实测记录）

记录时间：2026-12-01
主机：`spark-d842`（DGX Spark，Ubuntu 24.04 aarch64，ROS2 Jazzy，Python 3.12.3）

> 2026-12-03 复查发现 `can*` 编号已变化。原右臂 USB 端口 `3-1.3` 当前对应 `can2`，接口处于 DOWN。原左臂端口 `3-1.4` 当前对应 `can3`。原 `can0` 和 `can1` 分别显示为 USB 端口 `5-1.3.1` 和 `5-1.3.2`。以下接线与驱动配置保留 2026-12-01 的记录。每次启动前按 USB 端口核对，再以电机 ID 确认设备。[检查命令](spark-deployment.md#核对右臂接口)

## 1. CAN 分配

| 接口 | 设备 | 身份 |
| --- | --- | --- |
| `can0` | **A7 右臂** | 电机 CAN ID `51`–`57`；handshake 载荷 `011b5601`（J1/J2）、`011d5601`（J3–J6）、`011d3801`（J7） |
| `can1` | **A7 左臂** | 电机 CAN ID `61`–`67`；零位 TCP `(0.0225, +0.1710, -0.5040)` |
| `can2` | **灵巧手 O6（左手）** | SN `533`，固件 `3.3.1`，产品码 `LHO6-04.2-533-L-B-1-E` |
| `can3` | **灵巧手 O6（右手）** | SN `514`，固件 `3.3.1`，产品码 `LHO6-04.2-514-R-B-1-E` |

## 2. CAN 适配器

- 4 × `XCAN-USB`（`idVendor=0c72`，`idProduct=000c`）
- USB 描述符里**没有序列号字符串**，只能用 USB 端口路径区分：
  - `can0` → `3-1.3`
  - `can1` → `3-1.4`
  - `can2` → `5-1.3.1`
  - `can3` → `5-1.3.2`
- `PCANBasic` 未安装 → `enumerate_pcan_channels()` 报 `pcanbasic library not found`

## 3. 臂的安装方式与可达范围（URDF 实测）

### 右臂（can0）

- 肩部固定关节在 `z = 1.217 m`，臂是**吊装**的
- 零位 TCP：`(0.0225, -0.1710, 0.7130)`，即全伸直、最低点
- 可达包络（4000 组随机构型）：

| 轴 | 范围 |
| --- | --- |
| x | -0.503 ～ +0.504 m |
| y | -0.678 ～ +0.141 m |
| z | +0.710 ～ +1.716 m |

- 抓取面建议 `z = 0.85～1.05`；`z ≈ 0.71` 是奇异区
- 文档里 `(0.30, -0.20, 0.20)` 的示例是左臂的，**右臂不可达**

### 左臂（can1）

- 零位 TCP：`(0.0225, +0.1710, -0.5040)`
- 可达包络：

| 轴 | 范围 |
| --- | --- |
| x | -0.502 ～ +0.503 m |
| y | -0.149 ～ +0.679 m |
| z | -0.497 ～ +0.497 m |

- 左臂零位在 `z = -0.50`（基座在原点、向下伸），与右臂的吊装基准不同，两臂的 z 值不能直接互套

## 4. 已验证的行为

- IK 单初值（零位）：12 个随机构型只有 6/12 收敛
- IK 多初值（8 组，取位移最小）：**12/12 收敛**，已写进 `tools/goto_pose.py`
- `goto_pose.py` 在 CAN down 时退出码 `5`，参数错误退出码 `2`

## 5. ROS 2 驱动的历史配置

2026-12-01 在 ROS 2 驱动的 `arm_config.yaml` 中设置了以下接口。配置随驱动迁移到 `third_party/linkerbot-arm-ros2/config/arm_config.yaml`。本机改动的备份见 `config/local/linkerbot-arm-ros2-a7-can.patch`。启用 ROS 2 驱动时按当次接线核对 CAN 接口，首次检查使用 `auto_enable: false`。

```yaml
left_arm:  "can1"    # A7 左臂（61-67）
right_arm: "can0"    # A7 右臂（51-57）
```

改动前是 `left_arm: "can4"`（接口不存在）、`right_arm: "can2"`（左手 O6）。
`build/` 和 `install/` 里的配置都是 `--symlink-install` 的符号链接，改源文件即生效，无需重新构建。

注意 `linker_arm_ros2` 用 `side` 决定电机 ID 段（左 `61-67`、右 `51-57`），所以只按接口名试 `A7(side="right")` 会漏掉左臂。

`arm_type` 已改为 `a7`（实物只有 PP 点位控制）。`position_kp` 仍保留 `25.0`，但 A7 不生效。

## 6. 环境

- venv：`~/.venvs/linkerbot-arm-jazzy`
- `linkerbot_arm`：`~/robot_stack/sources/linkerbot-arm-python-sdk`
- `linkerbot_transport`：`~/robot_stack/sources/linkerbot-transport`
- `linkerbot_hand`：**未安装**，用 `PYTHONPATH=src` 从 `~/robot_stack/sources/linkerbot-hand-python-sdk` 临时加载
- 接口检查和拉起步骤见 [Spark 部署说明](spark-deployment.md#核对右臂接口)。Spark 的 sudo 需要交互认证。

## 7. 工具

`tools/goto_pose.py`：A7 右臂走到指定 6D TCP 位姿。

```bash
python tools/goto_pose.py --can "$A7_CAN" --pose 0.0225 -0.171 0.763 0 0 0 --check-only
python tools/goto_pose.py --can "$A7_CAN" --pose X Y Z RX RY RZ --velocity 0.5 --acceleration 5.0
```

退出码：`0` 到位、`2` 参数/IK 失败、`3` 运动异常、`4` 未静止或超差、`5` 连接失败、`130` 中断。
