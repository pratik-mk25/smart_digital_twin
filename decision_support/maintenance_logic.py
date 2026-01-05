"""
maintenance_logic.py

Computes a health index and maintenance decision
based on wear and model residuals.
"""

import numpy as np


class HealthIndexModel:
    def __init__(
        self,
        wear_weight=0.6,
        residual_weight=0.4,
        maintenance_threshold=0.8
    ):
        """
        Parameters:
        - wear_weight: importance of usage-based wear
        - residual_weight: importance of model deviation
        - maintenance_threshold: health level triggering maintenance
        """
        self.wear_weight = wear_weight
        self.residual_weight = residual_weight
        self.maintenance_threshold = maintenance_threshold

    def normalize(self, value, max_value):
        """
        Normalize value between 0 and 1
        """
        if max_value == 0:
            return 0.0
        return np.clip(value / max_value, 0.0, 1.0)

    def compute_health_index(
        self,
        total_wear,
        residual_energy,
        max_wear,
        max_residual
    ):
        """
        Compute health index as weighted combination
        """

        wear_norm = self.normalize(total_wear, max_wear)
        residual_norm = self.normalize(residual_energy, max_residual)

        health_index = (
            self.wear_weight * wear_norm +
            self.residual_weight * residual_norm
        )

        return health_index

    def maintenance_decision(self, health_index):
        """
        Decide maintenance action
        """
        if health_index >= self.maintenance_threshold:
            return "MAINTENANCE REQUIRED"
        elif health_index >= 0.6:
            return "MONITOR CLOSELY"
        else:
            return "NORMAL OPERATION"
