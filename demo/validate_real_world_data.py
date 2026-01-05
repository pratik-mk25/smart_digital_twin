"""
validate_real_world_data.py

Validates AI maintenance logic using
real-world bearing degradation data.
"""

import numpy as np
import matplotlib.pyplot as plt

from datasets.real_world.load_ims_data import compute_health_indicator
from ai_maintenance.inference_pipeline import MaintenanceAI


def validate_with_real_data(signal):
    health_trend = compute_health_indicator(signal)
    time = np.arange(len(health_trend))

    ai = MaintenanceAI()
    result = ai.run(time, health_trend)

    return time, health_trend, result


if __name__ == "__main__":
    # SIMULATED placeholder (replace with real CSV later)
    np.random.seed(0)
    signal = np.random.normal(0, 1, 200000)
    signal[120000:] *= 3  # simulate degradation

    time, health, result = validate_with_real_data(signal)

    plt.plot(time, health)
    plt.title("Real-World Degradation Trend (Bearing)")
    plt.xlabel("Time Index")
    plt.ylabel("Health Indicator (RMS)")
    plt.grid()
    plt.show()

    print("AI Result:", result)
