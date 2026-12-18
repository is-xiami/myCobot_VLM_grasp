# myCobot 280 M5 自然语言抓放（MuJoCo + VLM）

在 MuJoCo 里重建 myCobot 280 M5 + 自适应两指夹爪 + RGB-D 相机，把一句中文指令
（如"把苹果夹取到蓝色区域内"）变成完整动作：**VLM 定位目标与放置区 → 分割与点云 →
6-DoF 抓取 → IK 执行 → 抬升 → 搬运 → 放入蓝色区域**。

![初始场景](src/mycobot_vlm_grasp/images/scene_initial.png)

## 流程

```
MuJoCo 场景（桌面 + 红/绿/紫方块 + 苹果 + 蓝色放置区 + 相机）
   │ RGB-D
   ▼
VLM 双角色语义（目标物体 + 放置区域；失败退化为离线颜色规则）
   ▼
MobileSAM 掩码 → 世界系点云（去桌面 / 降采样 / 去离群）
   ▼
6-DoF 抓取检测（GraspNet；无 GPU 时自动回退几何法）
   ▼
IK + 轨迹（关节五次多项式 → 笛卡尔直线 → 分步闭爪 → 抬升）
   ▼
搬运（带物回待机）→ 预放置 → 下降 → 松爪 → 撤离 → 入区判定
```

| 目标框（绿）+ 放置区（橙） | 分割掩码 |
| --- | --- |
| ![目标框](src/mycobot_vlm_grasp/images/01_target_bbox.png) | ![掩码](src/mycobot_vlm_grasp/images/02_SAM_mask.png) |

| 抓取候选（箭头=接近方向，红叉=TCP） | 抬升瞬间 | 放置完成 |
| --- | --- | --- |
| ![抓取](src/mycobot_vlm_grasp/images/04_grasp_on_cloud.png) | ![抬升](src/mycobot_vlm_grasp/images/05_lifted_in_air.png) | ![放置](src/mycobot_vlm_grasp/images/06_placed_in_zone.png) |

## 快速开始

```bash
conda create -n vlm_grasp python=3.10 -y
conda activate vlm_grasp
pip install -r requirements.txt

# MobileSAM 权重（约 39 MB，用镜像下载）
cd src/mycobot_vlm_grasp && mkdir -p weights
curl -L -o weights/mobile_sam.pt \
  "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt"
```

接入真 VLM（可选）：把 `DASHSCOPE_API_KEY=sk-...` 写进 `vlm_grasp_ws/.env`，程序启动自动加载；
没有 Key 时全部流程仍可跑，语义退化为 HSV 颜色规则。

GraspNet（可选，仅 GPU 主检测器需要）：克隆
`https://github.com/graspnet/graspnet-baseline` 到 `vlm_grasp_ws/third_party/`，编译
`pointnet2`、`knn`，权重 `checkpoint-rs.tar` 放到 `checkpoints/`。缺 CUDA / 扩展 / 权重时自动用几何法，
日志会打印 `[检测器] geometric（GraspNet 不可用：…）`。

## 怎么用

```bash
cd src/mycobot_vlm_grasp

# 默认：指令里有区域描述就自动抓放，没有就只抓取；有显示时自动弹 MuJoCo 窗口
python -m mycobot_vlm_grasp.main --command "把苹果夹取到蓝色区域内"
python -m mycobot_vlm_grasp.main --command "把红色的方块抓起来"

# 控制开关
python -m mycobot_vlm_grasp.main --no-place --command "把苹果抓起来"   # 强制只抓取
python -m mycobot_vlm_grasp.main --place --no-via-home --command "把苹果夹取到蓝色区域内"
python -m mycobot_vlm_grasp.main --no-viewer --command "把苹果抓起来"  # 不弹窗口

# 随机化批量试验（结果写 JSON，固定种子可复现同一批布局）
python -m mycobot_vlm_grasp.main --trials 10 --seed 42 --command "把苹果夹取到蓝色区域内"

# 自检 / 重建场景（仅在改 URDF 或网格后需要）
python tools/smoke_test.py
python tools/convert_meshes.py && python tools/build_mjcf.py
```

每次运行保存过程图到 `images/`（批量加 `trial_XX_` 前缀），结束时打印目标、抬升高度、放置偏差与成功与否。

## 关键实现

- **语义**：一次请求返回 `{"pick": …, "place": …}` 两个框；无 Key 时按「夹取到 / 放进 / 放在…」拆句，
  抓取目标用深度跨度滤掉平面区域，放置区取"最宽且贴桌面"的同色块。
- **抓取检测**：GraspNet 出 6-DoF 候选后按分数 / 开口 / 竖直 30° / 接触点距目标 ≤ 20 mm 过滤 + NMS；
  回退几何法用 5° 角度扫描取最小投影宽度作闭合方向，曲面物体按外接圆定开口、闭合轴只取 0°/90°。
- **执行**：阻尼最小二乘 IK（多初值）→ 五次多项式 → 笛卡尔直线；夹爪分 12 步闭合，抬升 6 cm。
- **放置**：区域框反投影估计中心与半边长（实测 86×86 mm，基准 90×90 mm），放置位姿 = 区中心 −
  持物偏移（抓取前点云 + 桌面几何估计，不读仿真真值），绕 z 试 0°/±90°/180° 选可达朝向；
  入区判据为水平投影完整落在区内、高度合规、已松爪、撤离后仍稳定。

## 结果

| 项目 | 结果 |
| --- | --- |
| 抓取（红/绿/紫方块、苹果） | 单次全部成功，抬升 33.7–56.5 mm |
| 随机化批量（方块） | 20/20 成功；苹果 5/5 |
| 完整抓放（含带物回待机） | 红块 5/5、苹果 4/4、绿/紫各 1/1，落点偏差 1.7–10.4 mm |
| 自然语言抓放 | 离线「红块→蓝区」3.4 mm；VLM「苹果→蓝区」1.2 mm |
| 空中夹持 | 方块滑移 3.7 mm，苹果 4.3 mm；静置 1 s 位移 0 |
| 耗时 | 单次 7–13 s（含 VLM 请求 4–6 s）；几何检测 < 10 ms/帧 |

## 目录结构

```
vlm_grasp_ws/
├── requirements.txt
└── src/
    ├── mycobot_vlm_grasp/          # 本项目主体
    │   ├── mycobot_vlm_grasp/      # main / pipeline / env / vlm / grasp / control / perception
    │   ├── configs/pipeline.yaml   # 全部参数（场景、抓取、放置、VLM、试验）
    │   ├── assets/                 # 生成的 MJCF 与 STL
    │   ├── tools/                  # build_mjcf / convert_meshes / smoke_test
    │   └── images/                 # README 配图 + 运行时过程图
    └── robot_arm/                  # 模型来源：URDF/xacro、DAE 网格、相机参数
```

本链路不依赖 ROS 2 / MoveIt / Gazebo；`robot_arm` 只提供运动学与网格，MJCF 由 `tools/build_mjcf.py` 生成。

## 已知限制

- 目标与区域需在同一视角内，两框重叠或被遮挡时无法消歧；区域内不做避障选点；
- 放置使用固定俯抓姿态，未支持侧抓 / 多步重规划；
- 判定只看抬升高度与落点几何，未接入力/触觉反馈；
- 夹爪闭合为固定目标位，靠物体顶住产生夹持力。
