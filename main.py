import numpy as np
import matplotlib.pyplot as plt

# Simulation
from sim.simulate import simulate

# ROM
from rom.pod_rom import compute_pod_basis, project_to_rom, reconstruct_from_rom

# AI
from ai.anomaly_detection import train_anomaly_detector, detect_anomalies
from ai.rul_estimation import estimate_rul_average

# =====================================================
# System Parameters
# =====================================================
params = {
    "m1": 1.0,
    "m2": 0.8,
    "l1": 1.0,
    "l2": 0.7,
    "b1": 0.05,
    "b2": 0.05,
    "degradation_rate": 0.02,      # joint wear
    "motor_efficiency": 1.0,
    "motor_degradation_rate": 0.01 # motor aging
}

# =====================================================
# Run High-Fidelity Simulation
# =====================================================
t, states, measured_q = simulate(params)

# =====================================================
# Reduced-Order Model (POD)
# =====================================================
X = states                           # (4 x N)
Vr = compute_pod_basis(X, r=2)
Z = project_to_rom(X, Vr)
X_rom = reconstruct_from_rom(Z, Vr)

rom_error = np.linalg.norm(X - X_rom) / np.linalg.norm(X)

# =====================================================
# ROM Residuals (Health Indicator)
# =====================================================
residuals = X - X_rom
residual_energy = np.linalg.norm(residuals, axis=0)

# =====================================================
# CUMULATIVE DAMAGE MODEL (Irreversible)
# =====================================================
damage_rate = 0.01  # tuning parameter
damage = np.cumsum(residual_energy) * damage_rate

# =====================================================
# HEALTH INDEX (Trend Extraction)
# =====================================================
window = int(0.1 * len(residual_energy))  # 10% window
window = max(window, 5)

health_index = np.convolve(
    damage,
    np.ones(window) / window,
    mode="same"
)

# =====================================================
# AI: Anomaly Detection
# =====================================================
model = train_anomaly_detector(residual_energy)
anomalies = detect_anomalies(model, residual_energy)

# =====================================================
# MAINTENANCE THRESHOLD (on Health Index)
# =====================================================
healthy_fraction = 0.2
N_healthy = int(len(health_index) * healthy_fraction)

healthy_damage = health_index[:N_healthy]
threshold = 2.0 * np.max(healthy_damage)

# =====================================================
# RUL ESTIMATION (Linear + Polynomial Average)
# =====================================================
rul_avg, rul_linear, rul_poly = estimate_rul_average(
    t, health_index, threshold
)

# =====================================================
# TERMINAL OUTPUT
# =====================================================
print("\n========== SMART DIGITAL TWIN ==========")
print(f"ROM Relative Error        : {rom_error:.4f}")
print(f"Maintenance Threshold    : {threshold:.3f}")
print(f"Linear RUL                : {rul_linear:.2f} s")
print(f"Polynomial RUL            : {rul_poly:.2f} s")
print(f"Average RUL               : {rul_avg:.2f} s")
print(f"Detected Anomalies        : {(anomalies == -1).sum()}")
print("=======================================\n")

# =====================================================
# DASHBOARD (SINGLE WINDOW)
# =====================================================
fig, axs = plt.subplots(4, 1, figsize=(11, 14), sharex=True)

# ---- Joint Angles ----
axs[0].plot(t, states[0], label="q1 (true)")
axs[0].plot(t, measured_q[0], "--", label="q1 (measured)")
axs[0].plot(t, states[1], label="q2 (true)")
axs[0].plot(t, measured_q[1], "--", label="q2 (measured)")
axs[0].set_ylabel("Joint Angle [rad]")
axs[0].set_title("2-DOF Robotic Arm Motion")
axs[0].legend()
axs[0].grid()

# ---- Health Index ----
axs[1].plot(t, health_index)
axs[1].axhline(threshold, color="red", linestyle="--", label="Maintenance Threshold")
axs[1].set_ylabel("Health Index")
axs[1].set_title("Health Index (Smoothed ROM Residual)")
axs[1].legend()
axs[1].grid()

# ---- Anomaly Detection ----
axs[2].plot(t, residual_energy, label="Residual Energy")
axs[2].scatter(
    t[anomalies == -1],
    residual_energy[anomalies == -1],
    color="red",
    label="Detected Anomaly"
)
axs[2].set_ylabel("Residual Energy")
axs[2].set_title("AI-Based Anomaly Detection")
axs[2].legend()
axs[2].grid()

# ---- RUL Visualization ----
axs[3].plot(t, health_index, label="Health Index")
axs[3].axhline(threshold, color="red", linestyle="--", label="Threshold")
axs[3].set_title(f"RUL Prediction (Avg RUL ≈ {rul_avg:.2f} s)")
axs[3].legend()
axs[3].grid()

plt.tight_layout()
plt.show()
