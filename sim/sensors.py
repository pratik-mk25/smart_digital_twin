import numpy as np

def noisy_measurement(true_value, noise_std=0.01):
    return true_value + np.random.normal(0, noise_std, size=true_value.shape)
