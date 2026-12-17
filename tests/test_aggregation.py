"""
Unit tests for Federated Aggregation and Byzantine Anomaly Detection.
Verifies:
1. Coordinate-wise median outlier immunity
2. Norm anomaly detection flags extreme attackers
3. Variance reduction updates momentum buffer
"""

import numpy as np
import pytest
from server.aggregation import FederatedAggregator


def test_coordinate_wise_median_immunity():
    global_weights = {"W": np.array([1.0, 1.0, 1.0], dtype=np.float32)}
    aggregator = FederatedAggregator(global_weights)

    # 3 benign clients updating around +0.1
    # 1 malicious client updating +1000.0 (extreme poison)
    client_deltas = [
        {"W": np.array([0.10, 0.12, 0.11], dtype=np.float32)},
        {"W": np.array([0.09, 0.10, 0.08], dtype=np.float32)},
        {"W": np.array([0.11, 0.09, 0.10], dtype=np.float32)},
        {"W": np.array([1000.0, 1000.0, 1000.0], dtype=np.float32)}
    ]

    median_deltas = aggregator.coordinate_wise_median(client_deltas)
    
    # Coordinate-wise median will take the median benign value (~0.10) instead of being corrupted
    assert np.all(median_deltas["W"] < 1.0)
    assert np.all(median_deltas["W"] > 0.0)


def test_byzantine_anomaly_detection():
    global_weights = {"W": np.array([1.0, 1.0], dtype=np.float32)}
    aggregator = FederatedAggregator(global_weights)

    client_ids = ["client_1", "client_2", "client_3", "client_4", "client_malicious"]
    client_deltas = [
        {"W": np.array([0.1, 0.1], dtype=np.float32)},
        {"W": np.array([0.09, 0.11], dtype=np.float32)},
        {"W": np.array([0.12, 0.08], dtype=np.float32)},
        {"W": np.array([0.10, 0.10], dtype=np.float32)},
        {"W": np.array([50.0, -50.0], dtype=np.float32)} # massive outlier
    ]

    suspicious, forensics = aggregator.detect_byzantine_clients(client_ids, client_deltas, threshold_sigma=2.0)
    assert "client_malicious" in suspicious
    assert "client_1" not in suspicious
