import numpy as np
from scipy.integrate import solve_ivp
from sim.arm_dynamics import arm_dynamics
from sim.sensors import noisy_measurement

def simulate(params, t_final=10.0):
    x0 = np.array([0.2, 0.1, 0.0, 0.0])

    def control_law(t):
        return np.array([
            2.0*np.sin(t),
            1.5*np.cos(t)
        ])

    def dyn(t, x):
        return arm_dynamics(t, x, control_law(t), params)

    sol = solve_ivp(dyn, [0, t_final], x0, max_step=0.01)

    measured_q = noisy_measurement(sol.y[0:2, :])

    return sol.t, sol.y, measured_q
