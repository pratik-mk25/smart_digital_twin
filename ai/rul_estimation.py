import numpy as np

def estimate_rul_linear(time, residual, threshold):
    """
    Linear regression based RUL
    """
    coeffs = np.polyfit(time, residual, 1)
    slope, intercept = coeffs

    if slope <= 0:
        return np.inf

    t_fail = (threshold - intercept) / slope
    return max(t_fail - time[-1], 0)


def estimate_rul_polynomial(time, residual, threshold):
    """
    2nd order polynomial RUL
    """
    coeffs = np.polyfit(time, residual, 2)

    a, b, c = coeffs
    roots = np.roots([a, b, c - threshold])

    # Choose future root
    future_roots = roots[np.isreal(roots)].real
    future_roots = future_roots[future_roots > time[-1]]

    if len(future_roots) == 0:
        return np.inf

    return future_roots.min() - time[-1]


def estimate_rul_average(time, residual, threshold):
    rul_lin = estimate_rul_linear(time, residual, threshold)
    rul_poly = estimate_rul_polynomial(time, residual, threshold)

    return (rul_lin + rul_poly) / 2, rul_lin, rul_poly
