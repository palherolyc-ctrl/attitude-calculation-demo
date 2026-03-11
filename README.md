# Smart Tennis Dampener - Attitude Visualization Demo

PC 端上位机程序，通过 BLE 蓝牙连接 IMU 传感器（LSM6DSVTR），实时解算并 3D 可视化网球拍姿态。

## 系统架构

```
┌─────────────────┐     queue.Queue      ┌──────────────────────────────┐
│   BLE Thread     │ ──────────────────► │        Main Thread            │
│   (asyncio +     │   raw bytes         │                              │
│    bleak)        │                     │  FrameSyncParser             │
│                  │                     │      ↓                       │
│  scan/connect/   │                     │  GyroCalibrator              │
│  notify          │                     │      ↓                       │
└─────────────────┘                     │  CoordinateMapper            │
                                        │      ↓                       │
                                        │  MadgwickAHRS (6-DOF)        │
                                        │      ↓                       │
                                        │  PyQt5 + pyqtgraph.opengl   │
                                        │  (3D Tennis Racket Render)   │
                                        └──────────────────────────────┘
```

## 文件结构

| 文件 | 说明 |
|---|---|
| `main_app.py` | 主程序入口，PyQt5 UI + 渲染循环 |
| `ble_comm.py` | BLE 通信层（独立线程 + asyncio） |
| `data_parser.py` | 数据链路层解析（帧同步状态机 + 校验和验证） |
| `madgwick_ahrs.py` | 6-DOF Madgwick AHRS 姿态解算算法 |
| `calibration.py` | 陀螺仪零偏标定 + 坐标系映射 |
| `racket_model.py` | 3D 网球拍模型生成 |

## 安装与运行

```bash
# 1. 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行
python main_app.py
```

## 使用流程

1. 启动程序，点击 **Scan Devices** 扫描附近 BLE 设备
2. 从列表中选中目标设备，点击 **Connect**
3. 连接成功后自动进入 **标定阶段**（前 200 帧），保持设备静止
4. 标定完成后进入 **实时姿态追踪**，3D 球拍模型同步旋转

## 数据协议

```
AA 55 0C [gx_H gx_L] [gy_H gy_L] [gz_H gz_L] [ax_H ax_L] [ay_H ay_L] [az_H az_L] [CKSUM]
```

- 数据类型：Big-Endian int16
- 校验和：8-bit 无符号累加（从 0x0C 到 az_L）
- 陀螺仪灵敏度：0.140 dps/LSB（±4000 dps）
- 加速度计灵敏度：0.000488 g/LSB（±16 g）

## 可调参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| Sample Rate | 100 Hz | IMU 采样率，影响 Madgwick dt |
| Madgwick β | 0.1 | 算法增益，越大收敛越快但噪声也越大 |
