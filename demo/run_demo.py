"""
run_demo.py

One-click demo for Smart Digital Twin
(Predictive Maintenance)
"""

import numpy as np
import matplotlib.pyplot as plt

from physics_twin.simulate_physics import simulate_robot_motion
from decision_support.maintenance_logic import HealthIndexModel
from ai_maintenance.inference_pipeline import MaintenanceAI


def run_demo():
    # -------------------------------
    # 1. Simulate physics + wear
    # -------------------------------
    time, q1, q2, wear = simulate_robot_motion(
        total_time=30.0,
        dt=0.05
    )

    total_wear = wear[:, 0] + wear[:, 1]

    # -------------------------------
    # 2. Compute health index
    # -------------------------------
    health_model = HealthIndexModel()

    max_wear = 1.2 *  np.max(total_wear)
    max_residual = 0.3  # assumed nominal bound

    # Simulated ROM residual energy (slowly increasing)
    residual_energy = 0.05 + 0.004 * time

    health_history = []
    for w, r in zip(total_wear, residual_energy):
        h = health_model.compute_health_index(
            total_wear=w,
            residual_energy=r,
            max_wear=max_wear,
            max_residual=max_residual
        )
        health_history.append(h)

    health_history = np.array(health_history)

    # -------------------------------
    # 3. AI inference
    # -------------------------------
    ai = MaintenanceAI()
    ai_result = ai.run(time, health_history)

    # -------------------------------
    # 4. Operator-friendly output
    # -------------------------------
    print("\n===== SMART DIGITAL TWIN STATUS =====")
    print(f"Current Health Index : {health_history[-1]:.2f}")
    print(f"Anomaly Detected     : {ai_result['anomaly_detected']}")
    print(f"Estimated RUL        : {ai_result['estimated_rul']:.2f} time-units")

    decision = health_model.maintenance_decision(health_history[-1])
    print(f"Maintenance Action  : {decision}")
    print("====================================\n")

    # -------------------------------
    # 5. Visualization (single dashboard)
    # -------------------------------
    plt.figure(figsize=(10, 6))

    plt.plot(time, health_history, label="Health Index", linewidth=2)
    plt.axhline(0.6, color="orange", linestyle="--", label="Monitor Threshold")
    plt.axhline(0.8, color="red", linestyle="--", label="Maintenance Threshold")

    plt.xlabel("Time")
    plt.ylabel("Health Index")
    plt.title("Smart Digital Twin – Predictive Maintenance Demo")
    plt.legend()
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    run_demo()
