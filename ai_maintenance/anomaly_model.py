"""
anomaly_model.py

Simple anomaly detection based on health index threshold.
"""


class AnomalyDetector:
    def __init__(self, threshold=0.75):
        """
        threshold: health index above which anomaly is flagged
        """
        self.threshold = threshold

    def detect(self, health_index):
        """
        Returns True if anomaly detected, else False
        """
        return health_index >= self.threshold
