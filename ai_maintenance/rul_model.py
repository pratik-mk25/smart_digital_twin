"""
rul_model.py

Estimates Remaining Useful Life (RUL) using
a simple linear degradation trend.
"""

import numpy as np


class RULPredictor:
    def __init__(self, failure_threshold=1.0):
        """
        failure_threshold: health index at which failure is assumed
        """
        self.failure_threshold = failure_threshold

    def estimate_rul(self, time, health_history):
        """
        Estimate RUL based on health index trend.

        Parameters:
        - time: array of time values
        - health_history: array of health index values
        """

        if len(health_history) < 2:
            return np.inf

        # Linear fit: health = a*time + b
        slope, intercept = np.polyfit(time, health_history, 1)

        # If degradation is not increasing, RUL is infinite
        if slope <= 0:
            return np.inf

        current_health = health_history[-1]

        # Time until failure threshold is reached
        rul = (self.failure_threshold - current_health) / slope

        return max(rul, 0.0)
