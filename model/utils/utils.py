"""
General utility functions for DCM.

Provides error metrics computation and result saving utilities.
"""

import numpy as np
import os
import json
from typing import Dict, Any, Optional, Union

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


def compute_error_metrics(
    c_pred: Union[np.ndarray, "torch.Tensor"],
    c_exact: Union[np.ndarray, "torch.Tensor"],
) -> Dict[str, float]:
    """
    Compute error metrics between predicted and exact solutions.

    Args:
        c_pred: Predicted solution
        c_exact: Exact solution

    Returns:
        Dictionary with L2_Error, L_Inf_Error, Relative_L2_Error, MSE, MAE
    """
    if _HAS_TORCH and torch.is_tensor(c_pred):
        c_pred = c_pred.detach().cpu().numpy()
    if _HAS_TORCH and torch.is_tensor(c_exact):
        c_exact = c_exact.detach().cpu().numpy()

    c_pred = np.asarray(c_pred, dtype=np.float64)
    c_exact = np.asarray(c_exact, dtype=np.float64)
    error = c_pred - c_exact

    l2_norm = np.linalg.norm(error.ravel())
    exact_norm = np.linalg.norm(c_exact.ravel())

    return {
        'L2_Error': float(l2_norm),
        'L_Inf_Error': float(np.max(np.abs(error))),
        'Relative_L2_Error': float(l2_norm / (exact_norm + 1e-30)),
        'MSE': float(np.mean(error ** 2)),
        'MAE': float(np.mean(np.abs(error))),
    }


def save_results(
    results: Dict[str, Any],
    output_dir: str,
    filename: str = "results.json",
):
    """
    Save results dictionary to a JSON file.

    Args:
        results: Results dictionary (numpy arrays are converted to lists)
        output_dir: Output directory path
        filename: Output filename
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    serializable = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable[key] = value.tolist()
        elif _HAS_TORCH and torch.is_tensor(value):
            serializable[key] = value.detach().cpu().numpy().tolist()
        elif isinstance(value, dict):
            serializable[key] = {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in value.items()
            }
        else:
            serializable[key] = value

    with open(filepath, 'w') as f:
        json.dump(serializable, f, indent=4)

    print(f"Results saved to {os.path.abspath(filepath)}")


def print_error_report(
    pressure_error: Optional[float] = None,
    velocity_error: Optional[float] = None,
    concentration_error: Optional[float] = None,
):
    """
    Print a formatted error report.

    Args:
        pressure_error: Relative L2 error of pressure
        velocity_error: Relative L2 error of velocity
        concentration_error: Relative L2 error of concentration
    """
    print("=" * 70)
    if pressure_error is not None:
        print(f"Relative L2 error of pressure      p : {pressure_error:.6e}")
    if velocity_error is not None:
        print(f"Relative L2 error of velocity   (u,v): {velocity_error:.6e}")
    if concentration_error is not None:
        print(f"Relative L2 error of concentration c : {concentration_error:.6e}")
    print("=" * 70)


def get_device(device_str: Optional[str] = None):
    """
    Get torch device.

    Args:
        device_str: Device string ('cuda', 'cpu', or None for auto-detect)

    Returns:
        torch.device or str ('cpu')
    """
    if not _HAS_TORCH:
        if device_str is not None:
            return device_str
        return "cpu"
    if device_str is not None:
        return torch.device(device_str)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
