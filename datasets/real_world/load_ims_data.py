"""
load_ims_data.py

Loads and preprocesses IMS bearing dataset
for degradation trend validation.
"""

import numpy as np
import pandas as pd


def load_bearing_signal(csv_path):
    """
    Load bearing vibration signal from CSV
    """
    data = pd.read_csv(csv_path, header=None)
    signal = data.values.flatten()
    return signal


def compute_health_indicator(signal, window=1000):
    """
    Compute RMS-based health indicator
    """
    health = []
    for i in range(0, len(signal) - window, window):
        segment = signal[i:i + window]
        rms = np.sqrt(np.mean(segment ** 2))
        health.append(rms)
    return np.array(health)
