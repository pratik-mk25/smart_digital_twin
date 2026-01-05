import numpy as np
def arm_dynamics(t, x, u, params):
    """
    2-DOF robotic arm with friction degradation
    """

    q1, q2, dq1, dq2 = x
    tau1_cmd, tau2_cmd = u

    # Base parameters
    m1, m2 = params["m1"], params["m2"]
    l1, l2 = params["l1"], params["l2"]
    g = 9.81

    # 🔥 Friction degradation model
    b1_0, b2_0 = params["b1"], params["b2"]
    alpha = params["degradation_rate"]

    b1 = b1_0 * (1 + alpha * t)
    b2 = b2_0 * (1 + alpha * t)

    # -----------------------------
    # Motor degradation
    # -----------------------------
    eta0 = params["motor_efficiency"]
    beta = params["motor_degradation_rate"]

    eta = max(eta0 * (1 - beta * t), 0.2)  # prevent zero torque

    tau1 = eta * tau1_cmd
    tau2 = eta * tau2_cmd

    # Inertia matrix (simplified)
    M = np.array([
        [m1*l1**2 + m2*(l1**2 + l2**2), m2*l1*l2],
        [m2*l1*l2, m2*l2**2]
    ])

    # Friction (velocity dependent)
    F = np.array([
        b1 * dq1,
        b2 * dq2
    ])

    # Gravity
    G = np.array([
        (m1*l1 + m2*l1)*g*np.cos(q1),
        m2*l2*g*np.cos(q2)
    ])

    tau = np.array([tau1, tau2])
    ddq = np.linalg.inv(M) @ (tau - F - G)

    return np.array([dq1, dq2, ddq[0], ddq[1]])

