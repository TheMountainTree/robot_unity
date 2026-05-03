import os
from datetime import datetime
from ai2thor.controller import Controller
import matplotlib.pyplot as plt
import numpy as np

# 初始化控制器，同时开启 RGB 和 Depth
controller = Controller(
    scene="FloorPlan10",
    width=1920,
    height=1080,
    snapToGrid=False,  # 关闭网格对齐，允许自由移动
    renderRGBImage=True,      # 开启 RGB 图
    renderDepthImage=True,      # 开启深度图
    # renderInstanceSegmentation=True,  # 可选：实例分割
    # renderSemanticSegmentation=True,  # 可选：语义分割
    # renderNormalImage=True,     # 可选：法线图
)


reachable = controller.step(action="GetReachablePositions")
positions = reachable.metadata["actionReturn"]
print(positions)

# event = controller.step(action="MoveAhead")
event = controller.step(action="Teleport",
                        position={"x": 0.25, "y": 0.9009992480278015, "z": -0.75},
                        rotation={"x": 0, "y": 90.0, "z": 0},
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

print(f"已保存到: {save_dir}")

# 可视化
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(rgb)
axes[0].set_title("RGB")
axes[1].imshow(depth.squeeze(), cmap='gray')
axes[1].set_title("Depth (meters)")
plt.show()

controller.stop()