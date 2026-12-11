"""Ensemble Kalman filter analysis step (stochastic EnKF with perturbed observations).

Model-agnostic: it only sees an ensemble state matrix, so the same code works for
WOFOST, a hydrological model or a toy linear system (see tests).
"""
from __future__ import annotations

import numpy as np


def enkf_analysis(X: np.ndarray, y: np.ndarray, R: np.ndarray, H: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
    """Update an ensemble with observations.

    X : (N, n) forecast ensemble, N members, n state variables
    y : (m,)   observations
    R : (m, m) observation error covariance
    H : (m, n) linear observation operator (selects observed states)
    Returns the (N, n) analysis ensemble.
    """
    N = X.shape[0]
    A = X - X.mean(axis=0)
    P = A.T @ A / (N - 1)                       # forecast error covariance (n, n)
    S = H @ P @ H.T + R                         # innovation covariance (m, m)
    K = P @ H.T @ np.linalg.inv(S)              # Kalman gain (n, m)
    Y = y + rng.multivariate_normal(np.zeros(len(y)), R, size=N)  # perturbed obs (N, m)
    return X + (Y - X @ H.T) @ K.T


def es_mda_update(theta: np.ndarray, D: np.ndarray, y: np.ndarray, R: np.ndarray,
                  alpha: float, rng: np.random.Generator) -> np.ndarray:
    """One ES-MDA step (Emerick & Reynolds, 2013): update parameters from predicted observations.

    theta : (N, p) parameter ensemble
    D     : (N, m) model-predicted observations for each member (whole season)
    y     : (m,)   observations;  R : (m, m) their error covariance
    alpha : error inflation for this iteration; the 1/alpha over all iterations must sum to 1.
    """
    N = theta.shape[0]
    dT, dD = theta - theta.mean(axis=0), D - D.mean(axis=0)
    C_td = dT.T @ dD / (N - 1)                  # parameter-prediction cross-covariance (p, m)
    C_dd = dD.T @ dD / (N - 1)                  # prediction covariance (m, m)
    K = C_td @ np.linalg.inv(C_dd + alpha * R)  # (p, m)
    Y = y + np.sqrt(alpha) * rng.multivariate_normal(np.zeros(len(y)), R, size=N)
    return theta + (Y - D) @ K.T
