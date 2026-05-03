from ai2thor.controller import Controller
import matplotlib.pyplot as plt
import math

# ========== 参数配置区 ==========
SCENE = "FloorPlan10"
WIDTH, HEIGHT = 960, 720           # 渲染分辨率
AGENT_FRONT_DIST = 1.5             # Agent 前方注视距离（米）
CAM_OFFSET_SIDE = 0.7              # 相机侧向偏移（米）
CAM_OFFSET_BACK = 0.5              # 相机向后偏移（米）
CAM_HEIGHT = 1.6                   # 相机高度（米）
CAM_FOV = 60                       # 相机视野（度）
# =================================

controller = Controller(
    scene=SCENE,
    width=WIDTH,
    height=HEIGHT,
    renderDepthImage=True,
)

# 先获取 Agent 初始位姿，作为布设相机的参考
event = controller.step(dict(action="Pass"))
agent_pos = event.metadata["agent"]["position"]
agent_rot = event.metadata["agent"]["rotation"]

# Agent 朝向角（yaw，单位：度）
agent_yaw = agent_rot["y"]
agent_yaw_rad = math.radians(agent_yaw)

# 计算 Agent 前方目标点（基于当前朝向）
# 默认 AI2THOR Agent 面向 +z 轴为 0°
target_x = agent_pos["x"] + AGENT_FRONT_DIST * math.sin(agent_yaw_rad)
target_z = agent_pos["z"] + AGENT_FRONT_DIST * math.cos(agent_yaw_rad)
target_y = agent_pos["y"] + 1.0   # 视线高度约 1 米

print(f"Agent 位置: ({agent_pos['x']:.2f}, {agent_pos['y']:.2f}, {agent_pos['z']:.2f}), 朝向: {agent_yaw:.1f}°")
print(f"交叉注视目标: ({target_x:.2f}, {target_y:.2f}, {target_z:.2f})")

# 辅助函数：计算相机应设置的 rotation (pitch, yaw, roll)
def compute_rotation(cam_pos, target_pos):
    dx = target_pos["x"] - cam_pos["x"]
    dy = target_pos["y"] - cam_pos["y"]
    dz = target_pos["z"] - cam_pos["z"]
    
    # 水平偏航角 yaw
    yaw = math.degrees(math.atan2(dx, dz))
    # 俯仰角 pitch（向下看为负）
    dist_horiz = math.sqrt(dx**2 + dz**2)
    pitch = math.degrees(math.atan2(-dy, dist_horiz))
    
    return {"x": pitch, "y": yaw, "z": 0}

# ========== 相机 1：左侧后方 ==========
cam1_pos = {
    "x": agent_pos["x"] - CAM_OFFSET_SIDE * math.cos(agent_yaw_rad) - CAM_OFFSET_BACK * math.sin(agent_yaw_rad),
    "y": CAM_HEIGHT,
    "z": agent_pos["z"] + CAM_OFFSET_SIDE * math.sin(agent_yaw_rad) - CAM_OFFSET_BACK * math.cos(agent_yaw_rad),
}
cam1_rot = compute_rotation(cam1_pos, {"x": target_x, "y": target_y, "z": target_z})

controller.step(
    dict(
        action="AddThirdPartyCamera",
        position=cam1_pos,
        rotation=cam1_rot,
        fieldOfView=CAM_FOV,
    )
)
print(f"相机1 (左后) 位置: ({cam1_pos['x']:.2f}, {cam1_pos['y']:.2f}, {cam1_pos['z']:.2f}), "
      f"rotation: ({cam1_rot['x']:.1f}, {cam1_rot['y']:.1f}, {cam1_rot['z']:.1f})")

# ========== 相机 2：右侧后方 ==========
cam2_pos = {
    "x": agent_pos["x"] + CAM_OFFSET_SIDE * math.cos(agent_yaw_rad) - CAM_OFFSET_BACK * math.sin(agent_yaw_rad),
    "y": CAM_HEIGHT,
    "z": agent_pos["z"] - CAM_OFFSET_SIDE * math.sin(agent_yaw_rad) - CAM_OFFSET_BACK * math.cos(agent_yaw_rad),
}
cam2_rot = compute_rotation(cam2_pos, {"x": target_x, "y": target_y, "z": target_z})

controller.step(
    dict(
        action="AddThirdPartyCamera",
        position=cam2_pos,
        rotation=cam2_rot,
        fieldOfView=CAM_FOV,
    )
)
print(f"相机2 (右后) 位置: ({cam2_pos['x']:.2f}, {cam2_pos['y']:.2f}, {cam2_pos['z']:.2f}), "
      f"rotation: ({cam2_rot['x']:.1f}, {cam2_rot['y']:.1f}, {cam2_rot['z']:.1f})")

# ========== 获取所有画面 ==========
event = controller.step(dict(action="Pass"))

rgb_main = event.frame                           # Agent 主相机 RGB
depth_main = event.depth_frame                   # Agent 主相机 Depth (单位：米 或 mm，视版本而定)
rgb_third = event.third_party_camera_frames      # 第三方相机 RGB 列表
depth_third = event.third_party_depth_frames     # 第三方相机 Depth 列表 (单位：mm, shape: (H, W))

print(f"\n第三方相机数量: {len(rgb_third)}")
for i, rgb in enumerate(rgb_third):
    print(f"  相机 {i} RGB shape: {rgb.shape}")
if depth_third:
    for i, d in enumerate(depth_third):
        print(f"  相机 {i} Depth shape: {d.shape}, dtype: {d.dtype}, "
              f"min={d.min():.1f}, max={d.max():.1f}")

# ========== 可视化 ==========
fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# 主相机 RGB
axes[0, 0].imshow(rgb_main)
axes[0, 0].set_title("Agent Main Camera (RGB)", fontsize=12)
axes[0, 0].axis("off")

# 第三方相机 1（左后交叉视角）RGB
if len(rgb_third) > 0:
    axes[0, 1].imshow(rgb_third[0])
    axes[0, 1].set_title("Third-Person Left (RGB)", fontsize=12)
    axes[0, 1].axis("off")
else:
    axes[0, 1].set_visible(False)

# 第三方相机 2（右后交叉视角）RGB
if len(rgb_third) > 1:
    axes[0, 2].imshow(rgb_third[1])
    axes[0, 2].set_title("Third-Person Right (RGB)", fontsize=12)
    axes[0, 2].axis("off")
else:
    axes[0, 2].set_visible(False)

# 主相机 Depth
if depth_main is not None:
    axes[1, 0].imshow(depth_main.squeeze(), cmap="gray")
    axes[1, 0].set_title("Agent Main Camera (Depth)", fontsize=12)
    axes[1, 0].axis("off")
else:
    axes[1, 0].set_visible(False)

# 第三方相机 1 Depth
if depth_third and len(depth_third) > 0:
    axes[1, 1].imshow(depth_third[0], cmap="gray")
    axes[1, 1].set_title("Third-Person Left (Depth)", fontsize=12)
    axes[1, 1].axis("off")
else:
    axes[1, 1].set_visible(False)

# 第三方相机 2 Depth
if depth_third and len(depth_third) > 1:
    axes[1, 2].imshow(depth_third[1], cmap="gray")
    axes[1, 2].set_title("Third-Person Right (Depth)", fontsize=12)
    axes[1, 2].axis("off")
else:
    axes[1, 2].set_visible(False)

plt.suptitle(f"Scene: {SCENE} | Dual Cross-View Configuration", fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("dual_camera_cross_view.png", dpi=150, bbox_inches="tight")
plt.show()

# 如果需要单独保存每个视角，取消下面注释：
# for i, rgb in enumerate(rgb_third):
#     plt.imsave(f"third_person_cam{i}_rgb.png", rgb)
# if depth_third:
#     for i, d in enumerate(depth_third):
#         plt.imsave(f"third_person_cam{i}_depth.png", d, cmap="gray")

controller.stop()
