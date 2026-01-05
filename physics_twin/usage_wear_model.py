"""
usage_wear_model.py

This module converts joint motion into a cumulative wear index.
Wear is assumed to increase monotonically with usage.
"""

import numpy as np


class UsageBasedWearModel:
    def __init__(self, num_joints=2, wear_rate=0.01):
        """
        Parameters:
        - num_joints: number of robot joints
        - wear_rate: scaling factor converting motion to wear
        """
        self.num_joints = num_joints
        self.wear_rate = wear_rate
        self.cumulative_wear = np.zeros(num_joints)

    def update(self, joint_velocities, dt):
        """
        Update wear based on joint velocities.

        Parameters:
        - joint_velocities: array of joint velocities [rad/s]
        - dt: time step [s]
        """
        joint_velocities = np.array(joint_velocities)

        # Wear accumulation based on absolute motion
        wear_increment = self.wear_rate * np.abs(joint_velocities) * dt

        self.cumulative_wear += wear_increment

        return self.cumulative_wear

    def get_total_wear(self):
        """
        Returns total wear across all joints.
        """
        return np.sum(self.cumulative_wear)

    def reset(self):
        """
        Reset wear (for new experiment).
        """
        self.cumulative_wear = np.zeros(self.num_joints)
