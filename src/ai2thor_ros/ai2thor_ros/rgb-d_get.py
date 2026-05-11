import os
from datetime import datetime
from ai2thor.controller import Controller
import matplotlib.pyplot as plt
import numpy as np

# 初始化控制器，同时开启 RGB 和 Depth
IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080
FOV = 60  # 水平视场角（度），AI2-THOR 默认值

controller = Controller(
    scene="FloorPlan201",
    width=IMAGE_WIDTH,
    height=IMAGE_HEIGHT,
    snapToGrid=False,  # 关闭网格对齐，允许自由移动
    renderRGBImage=True,      # 开启 RGB 图
    renderDepthImage=True,      # 开启深度图
    # renderInstanceSegmentation=True,  # 可选：实例分割
    # renderSemanticSegmentation=True,  # 可选：语义分割
    # renderNormalImage=True,     # 可选：法线图
)


# reachable = controller.step(action="GetReachablePositions")
# positions = reachable.metadata["actionReturn"]
# print(positions)

# event = controller.step(action="MoveAhead")
event = controller.step(action="Teleport",
                        position={"x": -2.3737540245056152, "y": 0.9009992480278015, "z": 2.4311859607696533},
                        rotation={"x": 0, "y": 180.0, "z": 0},
                        horizon=45
                        )

agent = event.metadata["agent"]

print(agent)

rgb = event.frame           # (width, height, 3) uint8
depth = event.depth_frame   # (width, height, 1) float32, 单位：米

# 保存 RGB 和 Depth 图到 output/月日时间 目录
project_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(project_root, 'src')):
    project_root = os.path.dirname(project_root)

save_dir = os.path.join(project_root, 'output', datetime.now().strftime('%m%d%H%M%S'))
os.makedirs(save_dir, exist_ok=True)

plt.imsave(os.path.join(save_dir, 'rgb.png'), rgb)
plt.imsave(os.path.join(save_dir, 'depth.png'), depth.squeeze(), cmap='gray')
np.save(os.path.join(save_dir, 'depth_raw.npy'), depth)

# 从 FOV 和分辨率计算相机内参矩阵（针孔模型，无畸变）
fx = IMAGE_WIDTH / (2 * np.tan(np.radians(FOV) / 2))
fy = fx  # 正方形像素
cx = IMAGE_WIDTH / 2.0
cy = IMAGE_HEIGHT / 2.0

camera_intrinsics = {
    "image_width": IMAGE_WIDTH,
    "image_height": IMAGE_HEIGHT,
    "fov_deg": FOV,
    "fx": fx,
    "fy": fy,
    "cx": cx,
    "cy": cy,
    "camera_matrix": np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1]
    ]),
    "distortion_coefficients": np.zeros(5)  # AI2-THOR 无畸变
}

np.save(os.path.join(save_dir, 'camera_intrinsics.npy'), camera_intrinsics)
print(f"相机内参矩阵 K:\n{camera_intrinsics['camera_matrix']}")
print(f"焦距: fx={fx:.2f}, fy={fy:.2f}")
print(f"主点: cx={cx:.2f}, cy={cy:.2f}")

print(f"已保存到: {save_dir}")

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(rgb)
axes[0].set_title("RGB")
axes[1].imshow(depth.squeeze(), cmap='gray')
axes[1].set_title("Depth (meters)")
plt.show()

controller.stop()