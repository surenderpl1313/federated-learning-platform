"""
Federated Aggregation Server Algorithms.
Includes:
1. Standard FedAvg (Baseline Federated Averaging)
2. Coordinate-wise Median Aggregator (Byzantine Robust)
3. 3-Sigma Gradient Norm Anomaly Detector
4. Variance-Reduced Momentum-based Aggregation (Mitigates DP noise)
"""

import numpy as np
from typing import Any, Dict, List, Tuple, Optional
from collections import defaultdict


class FederatedAggregator:
    """
    Coordinates aggregation of updates into global model parameters.
    """
    def __init__(self, global_weights: Dict[str, np.ndarray], momentum_beta: float = 0.9):
        self.global_weights = {k: v.copy() for k, v in global_weights.items()}
        self.momentum_beta = momentum_beta
        # Velocity / momentum buffer v_t for variance-reduced averaging
        self.momentum_buffer: Dict[str, np.ndarray] = {
            k: np.zeros_like(v) for k, v in global_weights.items()
        }

    def fedavg(self, client_deltas: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """
        Standard FedAvg:
        Delta_avg = (1 / m) * sum(Delta_i)
        """
        if not client_deltas:
            return {k: np.zeros_like(v) for k, v in self.global_weights.items()}

        m = len(client_deltas)
        avg_deltas = {}
        for k in self.global_weights:
            stacked = np.stack([d[k] for d in client_deltas], axis=0)
            avg_deltas[k] = np.mean(stacked, axis=0).astype(np.float32)
        return avg_deltas

    def coordinate_wise_median(self, client_deltas: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
        """
        Byzantine-Robust Coordinate-wise Median Aggregation:
        Delta_j = Median({Delta_{1, j}, Delta_{2, j}, ..., Delta_{m, j}})
        Resistant up to 50% arbitrary malicious corruption.
        """
        if not client_deltas:
            return {k: np.zeros_like(v) for k, v in self.global_weights.items()}

        median_deltas = {}
        for k in self.global_weights:
            stacked = np.stack([d[k] for d in client_deltas], axis=0)
            median_deltas[k] = np.median(stacked, axis=0).astype(np.float32)
        return median_deltas

    def detect_byzantine_clients(
        self,
        client_ids: List[str],
        client_deltas: List[Dict[str, np.ndarray]],
        threshold_sigma: float = 2.5
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """
        Anomaly Detection using Robust Gradient Norm Distribution Analysis.
        Uses Median and Median Absolute Deviation (MAD), or standard deviation with robust scale,
        to detect outliers without being blinded by sample variance inflation.
        Flags: | ||Delta_i||_2 - Median(norms) | > threshold * scale
        """
        if len(client_deltas) <= 2:
            return [], []

        norms = []
        for d in client_deltas:
            sq_norm = sum(np.sum(np.square(v)) for v in d.values())
            norms.append(float(np.sqrt(sq_norm)))

        norms = np.array(norms)
        med_norm = float(np.median(norms))
        # Median Absolute Deviation (MAD)
        mad = float(np.median(np.abs(norms - med_norm)))
        # Consistent estimator of standard deviation for normal distribution
        robust_std = 1.4826 * mad if mad > 1e-6 else float(np.std(norms))
        scale = max(robust_std, 1e-6)

        suspicious_ids = []
        forensics_records = []

        for cid, norm in zip(client_ids, norms):
            score = abs(norm - med_norm) / scale
            is_outlier = score > threshold_sigma
            if is_outlier:
                suspicious_ids.append(cid)

            forensics_records.append({
                "client_id": cid,
                "norm": round(norm, 4),
                "mean_norm": round(med_norm, 4),
                "std_norm": round(scale, 4),
                "sigma_deviation": round(score, 2),
                "status": "REJECTED_BYZANTINE" if is_outlier else "ACCEPTED"
            })

        return suspicious_ids, forensics_records

    def apply_variance_reduced_step(
        self,
        aggregated_deltas: Dict[str, np.ndarray],
        learning_rate: float = 1.0
    ) -> Dict[str, np.ndarray]:
        """
        Variance-Reduced Global Aggregation:
        v_t <- beta * v_{t-1} + (1 - beta) * g_t
        theta_t <- theta_{t-1} + lr * v_t
        (Note: Since deltas are Delta_theta = theta_local - theta_global, we add them)
        """
        for k in self.global_weights:
            # Update momentum buffer
            self.momentum_buffer[k] = (
                self.momentum_beta * self.momentum_buffer[k] +
                (1.0 - self.momentum_beta) * aggregated_deltas[k]
            )
            # Apply smoothed update to global parameters
            self.global_weights[k] += (learning_rate * self.momentum_buffer[k]).astype(np.float32)

        return self.global_weights
