# ai2thor_ros

ROS2 package for integrating AI2-THOR simulator.

## Coordinate System Notice

**AI2-THOR uses a LEFT-HANDED coordinate system** (Unity convention).

### Axis Definition

| Axis | Direction | Description |
|------|-----------|-------------|
| **+X** | Forward   | Depth into the screen/scene |
| **+Y** | Up        | Vertical upward |
| **+Z** | Left      | Horizontal left |

### Left-Handed vs Right-Handed

- **AI2-THOR (Unity)**: Left-handed coordinate system (LHS)
- **ROS / Robotics convention**: Right-handed coordinate system (RHS)

In a **left-handed** system, if you point the index finger of your left hand along +X (forward) and the middle finger along +Y (up), your thumb points along +Z (left).

In a **right-handed** system (used by ROS), the same rule applies with your right hand.

### Important Implications

1. **Rotation direction**: Positive rotations follow the left-hand rule (clockwise when looking along the positive axis direction), which is opposite to the right-hand rule used in ROS.
2. **Cross product**: The direction of cross products is reversed compared to a right-handed system.
3. **Transformation conversion**: When converting poses/transforms between AI2-THOR and ROS frames, you may need to flip one axis (commonly Z) or adjust rotation signs to maintain consistency.

### Camera Horizon (Pitch)

AI2-THOR uses the `horizon` parameter to control the camera's pitch (俯仰角):

| Horizon Value | Camera Direction |
|--------------|------------------|
| **Positive (+)** | Looks **down** toward the floor |
| **Negative (-)** | Looks **up** toward the ceiling |
| **0** | Looks straight ahead (horizontal) |

For example, `horizon=30` tilts the camera 30° downward, while `horizon=-30` tilts it 30° upward.

### Example

An AI2-THOR agent rotation of `{"x": 0, "y": 90, "z": 0}` means a 90-degree turn. Because AI2-THOR uses a left-handed system, the actual direction of this rotation is opposite to what a right-handed ROS user might intuitively expect.

When integrating with ROS navigation or SLAM systems, ensure you apply the appropriate coordinate frame transformations.
