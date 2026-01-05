"""
simulate_physics.py

Simulates simplified 2-DOF robot motion and integrates usage-based wear.
"""

import numpy as np
import matplotlib.pyplot as plt

from physics_twin.usage_wear_model import UsageBasedWearModel


def simulate_robot_motion(
    total_time=20.0,
    dt=0.01
):
    """
    Simulate joint motion and compute usage-based wear.
    """

    time = np.arange(0, total_time, dt)

    # Example joint trajectories (can be replaced by real dynamics later)
    joint_pos_1 = np.sin(0.5 * time)
    joint_pos_2 = np.sin(0.3 * time)

    joint_vel_1 = np.gradient(joint_pos_1, dt)
    joint_vel_2 = np.gradient(joint_pos_2, dt)

    wear_model = UsageBasedWearModel()

    wear_history = []

    for v1, v2 in zip(joint_vel_1, joint_vel_2):
        wear = wear_model.update([v1, v2], dt)
        wear_history.append(wear.copy())

    wear_history = np.array(wear_history)

    return time, joint_pos_1, joint_pos_2, wear_history


if __name__ == "__main__":
    time, q1, q2, wear = simulate_robot_motion()

    plt.figure(figsize=(10, 6))

    plt.subplot(2, 1, 1)
    plt.plot(time, q1, label="Joint 1 Position")
    plt.plot(time, q2, label="Joint 2 Position")
    plt.legend()
    plt.ylabel("Position (rad)")
    plt.title("2-DOF Robot Motion")

    plt.subplot(2, 1, 2)
    plt.plot(time, wear[:, 0], label="Joint 1 Wear")
    plt.plot(time, wear[:, 1], label="Joint 2 Wear")
    plt.legend()
    plt.ylabel("Cumulative Wear")
    plt.xlabel("Time (s)")
    plt.title("Usage-Based Wear Accumulation")

    plt.tight_layout()
    plt.show()
