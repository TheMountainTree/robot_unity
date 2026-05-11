import os
from datetime import datetime
import numpy as np
from ai2thor.controller import Controller
import matplotlib.pyplot as plt

# 初始化控制器，同时开启 RGB 和 Depth
IMAGE_WIDTH = 1920
IMAGE_HEIGHT = 1080
FOV = 60  # 水平视场角（度），AI2-THOR 默认值

controller = Controller(
    scene="FloorPlan303",
    width=IMAGE_WIDTH,
    height=IMAGE_HEIGHT,
    snapToGrid=False,  # 关闭网格对齐，允许自由移动
    renderRGBImage=True,      # 开启 RGB 图
    renderDepthImage=True,      # 开启深度图
    continuous=True,           # 允许非90度旋转和自定义移动距离
)

# 键盘操控说明（避开 matplotlib 默认快捷键: s=保存, q=关闭, f=全屏, r=重置）
print("=== 键盘交互控制 ===")
print("↑: 前进(0.25m)    ↓: 后退(0.25m)    ←: 左转(15°)    →: 右转(15°)")
print("u: 仰头(15°)      d: 低头(15°)       b: 大步前进(0.5m)")
print("i: 打印当前位姿    0: 保存当前帧    c: 退出并获取数据")
print("====================\n")

# 保存路径
project_root = os.path.dirname(os.path.abspath(__file__))
while not os.path.exists(os.path.join(project_root, 'src')):
    project_root = os.path.dirname(project_root)

# 相机内参（固定值）
fx = IMAGE_WIDTH / (2 * np.tan(np.radians(FOV) / 2))
fy = fx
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
    "distortion_coefficients": np.zeros(5)
}

def save_current_frame():
    """保存当前帧的 RGB、深度图和内参"""
    rgb = controller.last_event.frame
    depth = controller.last_event.depth_frame
    agent = controller.last_event.metadata["agent"]
    pos = agent["position"]

    save_dir = os.path.join(project_root, 'output', datetime.now().strftime('%m%d%H%M%S'))
    os.makedirs(save_dir, exist_ok=True)

    plt.imsave(os.path.join(save_dir, 'rgb.png'), rgb)
    plt.imsave(os.path.join(save_dir, 'depth.png'), depth.squeeze(), cmap='gray')
    np.save(os.path.join(save_dir, 'depth_raw.npy'), depth)
    np.save(os.path.join(save_dir, 'camera_intrinsics.npy'), camera_intrinsics)

    print(f"已保存到: {save_dir}")
    print(f"  位姿: x={pos['x']}, y={pos['y']}, z={pos['z']}, rot={agent['rotation']['y']}, horizon={agent['cameraHorizon']}")

fig, ax = plt.subplots(1, 1, figsize=(12, 7))
plt.subplots_adjust(bottom=0.15)

def get_display():
    """获取当前画面并显示"""
    rgb = controller.last_event.frame
    ax.clear()
    ax.imshow(rgb)
    agent = controller.last_event.metadata["agent"]
    pos = agent["position"]
    ax.set_title(f"x={pos['x']:.2f}  z={pos['z']:.2f}  rot={agent['rotation']['y']:.1f}°  horizon={agent['cameraHorizon']:.1f}°")
    fig.canvas.draw_idle()

# 初始显示
get_display()

def on_key(event):
    if event.key == 'up':
        controller.step(action="MoveAhead", moveMagnitude=0.25)
        get_display()
    elif event.key == 'b':
        controller.step(action="MoveAhead", moveMagnitude=0.5)
        get_display()
    elif event.key == 'down':
        controller.step(action="MoveBack", moveMagnitude=0.25)
        get_display()
    elif event.key == 'left':
        controller.step(action="RotateLeft", degrees=15)
        get_display()
    elif event.key == 'right':
        controller.step(action="RotateRight", degrees=15)
        get_display()
    elif event.key == 'u':
        controller.step(action="LookUp", degrees=15)
        get_display()
    elif event.key == 'd':
        controller.step(action="LookDown", degrees=15)
        get_display()
    elif event.key == 'i':
        agent = controller.last_event.metadata["agent"]
        pos = agent["position"]
        print(f"位姿: x={pos['x']}, y={pos['y']}, z={pos['z']}, rot={agent['rotation']['y']}, horizon={agent['cameraHorizon']}")
    elif event.key == '0':
        save_current_frame()
    elif event.key == 'c':
        plt.close(fig)

fig.canvas.mpl_connect('key_press_event', on_key)
plt.show()

# 退出交互后获取最终数据
agent = controller.last_event.metadata["agent"]
pos = agent["position"]
print(f"\n最终位姿: position={pos}, rotation={agent['rotation']}, horizon={agent['cameraHorizon']}")
print(f"相机内参矩阵 K:\n{camera_intrinsics['camera_matrix']}")

rgb = controller.last_event.frame
depth = controller.last_event.depth_frame

# 可视化最终 RGB 和 Depth
fig2, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(rgb)
axes[0].set_title("RGB")
axes[1].imshow(depth.squeeze(), cmap='gray')
axes[1].set_title("Depth (meters)")
plt.show()

controller.stop()