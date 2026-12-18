"""myCobot 280 M5 + VLM 指令抓取（MuJoCo 仿真，CPU 可运行）。"""

import os

# 默认用 EGL 离屏渲染（WSL2 / 无显示器环境必须，否则渲染器初始化失败）。
# 用 setdefault：已经手动设置过（比如改用 osmesa 或 glfw）时不覆盖。
os.environ.setdefault("MUJOCO_GL", "egl")

__version__ = "0.1.0"
