import numpy as np

def compute_pod_basis(X, r=2):
    """
    X: state snapshot matrix (n_states x n_samples)
    r: reduced order
    """
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Vr = U[:, :r]   # dominant modes
    return Vr

def project_to_rom(X, Vr):
    return Vr.T @ X

def reconstruct_from_rom(Z, Vr):
    return Vr @ Z
