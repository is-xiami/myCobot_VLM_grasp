# myCobot 280 M5 自然语言指令抓取（MuJoCo + VLM）

一句话：在 MuJoCo 里重建 myCobot 280 M5 + 两指夹爪 + 手腕 RGB-D 相机，把一句中文指令
（"把苹果抓起来"）变成一次真实的 6-DoF 抓取——VLM 选目标、SAM 切轮廓、点云算位姿、
GraspNet（无 GPU 时回退几何法）出抓取、IK 与轨迹执行、抬升验证。

![空中夹持](src/mycobot_vlm_grasp/images/05_lifted_in_air.png)

## 做了什么

| 模块 | 内容 |
| --- | --- |
| 场景重建 | 把 `robot_arm` 的 URDF/xacro 按运动树转成 MJCF（fixed 关节合并、revolute 转 hinge、惯性张量特征分解），夹爪 mimic 用 `<equality><joint>` 等价实现；桌面 0.75 m，三个 30 mm 方块 + 一个 Ø36 mm 苹果 |
| 语义解析 | 当前画面 + 中文指令发给 Qwen-VL（DashScope，OpenAI 兼容），返回目标名与 bbox；无 Key / 请求失败 / 解析失败时退化成 HSV 颜色规则 |
| 分割 | ultralytics + MobileSAM 把 bbox 精修成贴合轮廓的掩码；权重缺失或面积异常时回退 bbox ∩ 有效深度 |
| 点云 | 掩码反投影到世界系，去桌面、体素降采样、按距离裁剪离群点，可导出 `.ply` |
| 抓取检测 | 默认 `GraspNetDetector`：跑官方 GraspNet-baseline 网络，过滤 + NMS 出 6-DoF 候选；无 CUDA / 扩展未编译 / 缺权重时自动回退 `GeometricGraspDetector` |
| 执行 | 阻尼最小二乘 IK（多初值）→ 关节五次多项式 → 笛卡尔直线 → 分 12 步闭爪 → 抬升 6 cm，全程可在 MuJoCo 窗口实时观看 |
| 稳定性 | 物体接触改 `condim=6` + 硬接触 + `noslip_iterations`，闭合方向取最小投影宽度，曲面物体开口按外接圆、闭合轴限定 0°/90°，解决空中旋转 / 滑移 / 掉落 |
| 可观测 | 每次运行保存 5 张关键过程图（目标框 / 掩码 / 点云 / 抓取候选 / 抬升瞬间） |

## 抓取流程

初始场景（外部第三视角）：机械臂停在待机位，末端相机朝下，桌面上是红/绿/蓝三个方块和一个苹果。

![初始场景](src/mycobot_vlm_grasp/images/scene_initial.png)

**1) 理解指令 → 目标框**

把当前帧和指令交给 VLM，要求返回一句自然语言回应 + 目标名与 bbox；解析失败自动改用离线规则。
下图为指令"把苹果抓起来"的结果（左上角标出目标框）：

![目标框](src/mycobot_vlm_grasp/images/01_target_bbox.png)

**2) 精修轮廓 → 掩码**

用 MobileSAM 把矩形框收敛成贴合物体轮廓的掩码（掩码区域填黑、白色描边）：

![SAM 掩码](src/mycobot_vlm_grasp/images/02_SAM_mask.png)

**3) 反投影 → 目标点云**

掩码 ∩ 有效深度反投影到世界系，去掉桌面点、3 mm 体素降采样、按到质心距离裁剪离群点。
曲面物体从上方只能看到上半球，所以高度用"桌面为底面 + 可见最高点"取中：

![目标点云](src/mycobot_vlm_grasp/images/03_pointcloud.png)

**4) 抓取检测 → 6-DoF 候选**

GraspNet 输出逐点抓取后按分数 / 开口 / 竖直 30° / 接触点距目标点云 ≤ 20 mm 过滤，再做 NMS，
取前 20 个；不可用时几何法用 5° 角度扫描求最小投影宽度生成候选。图中箭头为接近方向，红叉为 TCP：

![抓取候选](src/mycobot_vlm_grasp/images/04_grasp_on_cloud.png)

**5) 执行 → 抬升验证**

沿接近方向退 7 cm 预抓取 → 笛卡尔直线下降到抓取位 → 分 12 步闭合夹爪 → 抬升 6 cm，
物体 z 上升 > 20 mm 判成功。抬升瞬间换成外部第三视角再渲染一帧（末端相机看不到自己夹住的物体）：

![空中夹持](src/mycobot_vlm_grasp/images/05_lifted_in_air.png)

数据流汇总：

```
MuJoCo 场景（桌面 + 三色方块 + 苹果 + 手腕 RGB-D 相机）
        │  render_rgbd()
        ▼
VLM 语义解析（Qwen-VL，OpenAI 兼容） ──失败──▶ 离线颜色规则
        │  bbox
        ▼
MobileSAM 掩码（失败回退 bbox ∩ 有效深度）
        │
        ▼
点云（反投影 → 去桌面 → 降采样 → 去离群）
        │
        ▼
抓取检测（GraspNet 6-DoF；不可用时回退几何顶抓）
        │  T_wt（世界系 TCP 位姿，+Z 为接近方向）
        ▼
IK + 轨迹（关节空间 quintic → 直线笛卡尔 → 逐步闭爪 → 抬升）
        │
        ▼
抬升验证（物体 z 上升 > 20 mm 判定成功）
```

## 目录结构

```
vlm_grasp_ws/
├── requirements.txt          # Python 依赖（Python 3.10）
└── src/
    ├── mycobot_vlm_grasp/    # 本项目主体
    │   ├── mycobot_vlm_grasp/
    │   │   ├── main.py           # 命令行入口（单次 / 批量 / viewer）
    │   │   ├── pipeline.py       # 语义 → 掩码 → 点云 → 抓取 → 执行 → 验证
    │   │   ├── env/mujoco_env.py # 模型加载、步进、RGB-D 渲染、位姿读写
    │   │   ├── vlm/              # VlmClient（多模态）+ OfflineParser（颜色规则）
    │   │   ├── grasp/            # GraspNet 适配器 + 几何回退 + 检测器工厂
    │   │   ├── control/          # 阻尼最小二乘 IK + 分段轨迹执行
    │   │   ├── perception/       # 掩码、深度有效性、SAM 分割
    │   │   ├── pointcloud.py     # 反投影/去桌面/降采样/统计/PLY
    │   │   └── visualization.py  # 5 张过程图绘制
    │   ├── configs/pipeline.yaml # 全部参数
    │   ├── assets/               # 生成的 MJCF 与 STL
    │   ├── tools/                # build_mjcf / convert_meshes / smoke_test
    │   ├── weights/              # mobile_sam.pt（不入库）
    │   └── images/               # 过程图：README 配图 + 运行时输出（01~05）
    └── robot_arm/                # 模型来源：URDF/xacro、DAE 网格、相机参数、world
```

`robot_arm` 是本项目 MJCF 的网格与运动学来源：`tools/convert_meshes.py` 从它的
`urdf/meshes` 读 DAE 转 STL，`assets/mycobot_expanded.urdf` 是它的 xacro 展开快照。
本链路**不启动 ROS 2**，也不需要 `source /opt/ros/*/setup.bash`（避免系统 Python 3.12
与 conda 的 3.10 冲突）。

## 安装

```bash
conda create -n vlm_grasp python=3.10 -y
conda activate vlm_grasp
pip install -r requirements.txt
```

MobileSAM 权重（约 39 MB，GitHub 直连很慢，用镜像）：

```bash
cd src/mycobot_vlm_grasp
mkdir -p weights
curl -L -o weights/mobile_sam.pt \
  "https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt"
```

GraspNet（可选，只有想跑 GPU 主检测器时才需要；跳过则自动用几何法）：

```bash
cd vlm_grasp_ws                     # 工作空间根目录
mkdir -p third_party && cd third_party
git clone https://ghfast.top/https://github.com/graspnet/graspnet-baseline.git
cd graspnet-baseline/pointnet2 && python setup.py install
cd ../knn && python setup.py install
# checkpoint-rs.tar 只能从官方 release（Google Drive / 百度网盘）下载，
# 放到 third_party/graspnet-baseline/checkpoints/checkpoint-rs.tar
```

WSL2 / 无显示器环境需要 EGL 离屏渲染，代码里已经默认设置
（`mycobot_vlm_grasp/__init__.py` 中 `os.environ.setdefault("MUJOCO_GL", "egl")`），
不必再手动 export；要换渲染后端时显式设 `MUJOCO_GL=osmesa`（或 `glfw`）即可覆盖。

## 怎么用

```bash
cd src/mycobot_vlm_grasp

# 单次抓取（没有 API Key 时自动退化为颜色规则解析）
# 默认弹出 MuJoCo 窗口实时显示；无显示器时自动降级为离屏渲染
python -m mycobot_vlm_grasp.main --command "把红色的方块抓起来"
python -m mycobot_vlm_grasp.main --command "把苹果抓起来"

# 不弹窗口（后台跑、批量试验、SSH 远程）
python -m mycobot_vlm_grasp.main --no-viewer --command "把红色的方块抓起来"

# 随机化批量试验，固定种子后可重放相同的一组布局
python -m mycobot_vlm_grasp.main --command "抓取绿色方块" --trials 20 --seed 42 --output ../work/trials.json

# 自检：渲染 + 逆解 + 一次抓取
python tools/smoke_test.py

# 只改场景（URDF/mesh 变更后）
python tools/convert_meshes.py    # DAE -> STL（MuJoCo 不支持 DAE）
python tools/build_mjcf.py        # URDF + mesh -> assets/mycobot_scene.xml
```

单次运行结束时打印指令、目标、抓取开口、抬升高度、成功与否和墙钟时间；5 张过程图落在
`src/mycobot_vlm_grasp/images/`（批量试验自动加 `trial_XX_` 前缀）。

### 接入真实 VLM

默认没有 Key 时走离线颜色规则。接入阿里云百炼（DashScope）Qwen-VL：

```bash
cd vlm_grasp_ws                      # 工作空间根目录
printf 'DASHSCOPE_API_KEY=sk-你的key\n' > .env
chmod 600 .env                       # .env 已在 .gitignore 中
```

程序启动时自动加载 `.env`。模型在 `configs/pipeline.yaml` 的 `vlm.model` 里选
（当前账号可用 `qwen3-vl-plus`，旧的 `qwen-vl-plus` 已下线会返回 `404 Model not exist`）；
换其他 OpenAI 兼容服务时同时改 `vlm.base_url` 与 `vlm.api_key_env`。
模型返回 0~1000 归一化坐标时 `VlmClient` 会按数值范围自动换算成像素，解析失败则退化成离线规则。

已验证：

| 指令 | VLM 判断 | 结果 |
| --- | --- | --- |
| 把红色的方块抓起来 | 选红色 | 成功，抬升 40.8 mm |
| 把离蓝色方块最近的那个拿给我 | 选绿色（水平距离更近） | 成功，抬升 36.1 mm |

第二条指令离线颜色规则无法处理（没有颜色目标，只有相对位置约束），说明语义选择真正生效。

## 关键模块

### 抓取检测：GraspNet 与回退

`detector.type: graspnet`（默认）时跑官方 GraspNet-baseline：

```
depth ──整幅反投影──▶ 相机系场景点云 ──采样 20000 点──▶ GraspNet
      ──pred_decode──▶ 逐点 6-DoF ──过滤(分数/开口/竖直/目标)──▶ NMS ──▶ GraspCandidate
```

实现见 [graspnet_adapter.py](src/mycobot_vlm_grasp/mycobot_vlm_grasp/grasp/graspnet_adapter.py)：

- 网络、`pred_decode` 与 NMS 阈值沿用官方实现（NMS 用 numpy 复刻 graspnetAPI 的
  "位置 < 30 mm 且姿态差 < 30°" 规则，省掉 open3d / graspnetAPI 依赖）；
- 坐标约定做了一次列重排：GraspNet 的 `X=接近, Y=开合, Z=指高` → 本项目
  `Z=接近, Y=开合, X=第三轴`，因此执行层与可视化不用区分来源；
- GraspNet 的 `translation` 落在物体可见表面，TCP 取 `translation + depth × 接近方向`；
- 目标约束：接触点距目标物体点云 ≤ `graspnet.target_margin_m`（默认 20 mm），避免误抓同场景其他方块。

以下任一条件不满足时自动回退 `GeometricGraspDetector`（`detector.fallback_to_geometric: true`），
并在日志打印 `[检测器] geometric（GraspNet 不可用：…）`：

| 条件 | 检查方式 |
| --- | --- |
| NVIDIA GPU + 可用 CUDA | `torch.cuda.is_available()` |
| pointnet2 / knn 扩展已编译 | `import graspnet` 是否成功 |
| 权重就位 | `third_party/graspnet-baseline/checkpoints/checkpoint-rs.tar` 是否存在 |

几何回退的要点：水平方向 5° 角度扫描取**最小投影宽度**作闭合方向（不用 PCA，方块/球的水平
投影近各向同性会导致主轴退化，30 mm 被量成 43 mm）；高度以桌面为底面取中点；近圆形轮廓用
外接圆直径估开口，闭合轴只取 0°/90°（斜着夹球体会沿斜指面滚落）。

### SAM 分割的收益

方块彼此分开时，bbox 掩码与 MobileSAM 结果等价（多余的像素都是桌面，会被去桌面步骤剔除）；
把绿块挪到红块旁（中心距 33 mm）后差别明显：

| 掩码来源 | 点云尺寸 | TCP 与红块中心偏差 |
| --- | --- | --- |
| bbox ∩ 深度 | 28.9 × 36.3 mm（混入绿块） | 5.1 mm |
| MobileSAM | 28.9 × 29.7 mm | 1.0 mm |

代价是 CPU 上约 0.95 s/帧；不装 ultralytics 或权重缺失时自动退回 bbox 掩码，也可在
`configs/pipeline.yaml` 里把 `sam.enabled` 设为 `false` 关闭。

### 相机

默认使用固定第三视角 `overview_cam`，相机位于世界系 (0.33, 0, 1.34) m，朝向桌上抓取区。VLM、分割和深度反投影使用这一帧的 RGB-D 及对应标定。将 `scene.camera` 设为 `wrist_cam` 可切回腕部视角。抬升截图由 `images.lift_camera` 控制，默认使用斜侧方的 `external_cam`。

腕部相机复用 `robot_arm` 的相机定义。

| 项 | 来源 |
| --- | --- |
| 光心位置 | `camera_flange.urdf.xacro` 的 `camera_flange_optical_link`（相对 camera_flange 偏移 0.0415, 0, 0.002） |
| 镜头朝向 | 光学帧 +Z（相机系 x 右 / y 下 / z 前） |
| 视场 | `camera_config.yaml` 的 `horizontal_fov: 1.185` rad，按 4:3 换算 `fovy = 53.6°` |
| 近裁剪 | `camera_config.yaml` 的 `near: 0.10` 米 |

仿真桌面为 60 × 50 cm。每次运行默认生成新种子，复位后在同一可达区内随机摆放全部物体。各物体中心在世界系 X 14.5–22.0 cm、Y −8.0–8.0 cm 范围内，物体水平外接圆之间至少留出 15 mm。窗口中的青色边框标示中心采样范围。区域和净距可在 `configs/pipeline.yaml` 的 `experiment` 中调整。

运行时会显示种子和每个物体的 XY 坐标。单次抓取和 `--save-frames` 都可加 `--seed 42` 重放同一布局。批量试验从起始种子逐轮加一，结果 JSON 保存每轮种子、相机、采样位置和首帧物体位置。

## 历史结果

早期批量流程在拍摄前覆盖了随机摆放。下表中的早期批量成功数保留作为历史记录，随机首帧和新机位的复测见 [本地基线记录](../rl_grasp_ws/docs/baseline.md)。

| 项目 | 结果 |
| --- | --- |
| 单次指令抓取（红 / 绿 / 蓝） | 3/3 成功，抬升 33.7–39.9 mm |
| 20 次随机化（XY ±15 mm、随机朝向） | **20/20 成功** |
| 苹果（Ø36 mm 球体，VLM 选目标） | 单次成功（抬升 49.9 mm）；随机化 **5/5 成功** |
| 接触模型修正后方块随机化 | **5/5 成功** |
| 抓取开口 | 30 mm 方块 → 30.3 mm；Ø36 mm 苹果 → 36.1 mm |
| 空中夹持稳定性 | 方块滑移 3.7 mm / 转角 1.9°；苹果 4.3 mm / 1.2°；静置 1 s 位移 0 |
| 抓取检测耗时 | 几何回退 < 10 ms/帧（GraspNet 需 GPU） |
| 端到端墙钟 | 0.5–0.8 s（不含 VLM 请求）；含 VLM 请求约 6–11 s |


