"""
inference_pipeline.py

Runs anomaly detection and RUL estimation
based on health index history.
"""

from ai_maintenance.anomaly_model import AnomalyDetector
from ai_maintenance.rul_model import RULPredictor


class MaintenanceAI:
    def __init__(self):
        self.anomaly_detector = AnomalyDetector()
        self.rul_predictor = RULPredictor()

    def run(self, time, health_history):
        """
        Run AI inference.

        Parameters:
        - time: array of time values
        - health_history: array of health index values
        """

        current_health = health_history[-1]

        anomaly = self.anomaly_detector.detect(current_health)
        rul = self.rul_predictor.estimate_rul(time, health_history)

        return {
            "anomaly_detected": anomaly,
            "estimated_rul": rul
        }

