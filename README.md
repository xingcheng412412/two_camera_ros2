# 基于双目相机的目标检测系统

利用 ZED 双目相机结合 YOLOv8 + OpenVINO 实现实时车辆检测与 3D 测距。

---

## 系统架构

```
ZED 双目相机 (USB 3.0)
        │
        ▼
   ZED SDK (sl::Camera)
   retrieveImage / retrieveMeasure(DEPTH / XYZRGBA)
        │
        ├─── 模式 A: main5.cpp（独立程序）
        │         直接调用 ZED SDK，OpenCV 窗口显示
        │
        ├─── 模式 B: ZED ROS2 Wrapper
        │         发布标准 ROS2 Topics，RViz2 可视化
        │
        └─── 模式 C: car_detector_node（ROS2 节点）
                  直接调用 ZED SDK + YOLOv8 推理
                  发布检测结果 Topics
```

### 推理流水线（三种模式共用）

```
左目图像 → letterbox(640x640) → blobFromImage → OpenVINO InferRequest
       → 输出 [8400, 5+] → 置信度过滤(>0.5) → NMS(IoU>0.5)
       → 检测框 + 中心点 → point_cloud.getValue(cx, cy) → 3D 距离(米)
```

---

## 目录结构

```
two_camera_ros2/                          # 本仓库根目录
├── 5（复件）/
│   ├── main5.cpp                         # 模式 A：独立检测程序
│   ├── best_openvino_model/
│   │   └── best.xml                      # YOLOv8 OpenVINO 模型
│   └── tupian/                           # 截图保存目录
├── car_detector/
│   ├── src/car_detector_node.cpp         # 模式 C：ROS2 检测节点
│   └── launch/car_detector.launch.py
├── zed-ros2-interfaces/                  # ZED 自定义 ROS2 消息/服务定义
│   ├── msg/                              # 自定义消息类型（BoundingBox、Object 等）
│   ├── srv/                              # 自定义服务（SetPose、StartSvoRec 等）
│   ├── CMakeLists.txt
│   └── package.xml
├── zed-ros2-wrapper/                     # 模式 B：ZED 官方 ROS2 驱动
│   ├── zed_components/                   # 相机核心组件（双目 & 单目）
│   │   └── src/zed_camera/
│   │       ├── zed_camera_component.cpp  # 双目相机节点实现
│   │       └── zed_camera_one_component.cpp
│   ├── zed_wrapper/                      # 启动入口
│   │   ├── launch/zed_camera.launch.py
│   │   └── config/                       # 各型号参数文件（zed2i、zedx 等）
│   └── zed_ros2/                         # 元包
├── system_arch.png
└── README.md
```

---

## 依赖

| 依赖 | 版本 |
|------|------|
| ROS 2 | Humble |
| ZED SDK | 4.x |
| OpenVINO | 2023+ |
| OpenCV | 4.x |
| Eigen3 | 3.x |

---

## 运行方式

### 模式 A — 独立程序

```bash
cd ladar3-main/5（复件）
mkdir build && cd build
cmake .. && make
./main5
```

### 模式 B — ZED ROS2 Wrapper + RViz2

终端 1：
```bash
source /opt/ros/humble/setup.bash
source ~/dev_ws/install/setup.bash
ros2 launch zed_wrapper zed_camera.launch.py camera_model:=zed
```

终端 2：
```bash
source /opt/ros/humble/setup.bash
rviz2
```

RViz2 中添加以下 Topic：
- `PointCloud2` → `/zed/zed_node/point_cloud/cloud_registered`
- `Path` → `/zed/zed_node/path_odom`
- Fixed Frame 设为 `zed_left_camera_frame`

### 模式 C — car_detector ROS2 节点

```bash
source /opt/ros/humble/setup.bash
source ~/dev_ws/install/setup.bash
ros2 launch car_detector car_detector.launch.py
```

发布话题：

| 话题 | 类型 | 说明 |
|------|------|------|
| `car_detector/image_result` | `sensor_msgs/Image` | 标注后图像 |
| `car_detector/object_position` | `geometry_msgs/PointStamped` | 目标 3D 坐标（米） |

---

## 系统架构图

![系统架构图](system_arch.png)
