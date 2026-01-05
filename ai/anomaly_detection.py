import numpy as np
from sklearn.ensemble import IsolationForest

def train_anomaly_detector(residual_energy):
    """
    Train on healthy portion of data
    """
    residual_energy = residual_energy.reshape(-1, 1)

    model = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=42
    )

    model.fit(residual_energy)
    return model

def detect_anomalies(model, residual_energy):
    residual_energy = residual_energy.reshape(-1, 1)
    predictions = model.predict(residual_energy)
    # -1 = anomaly, 1 = normal
    return predictions
