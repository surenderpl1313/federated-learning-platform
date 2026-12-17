"""
Data generation utilities for Federated Learning.
Supports IID, Non-IID (Dirichlet / Label Skew), and synthetic classification problems.
"""

import numpy as np
from typing import Dict, List, Tuple


def generate_synthetic_fl_dataset(
    num_samples: int = 1500,
    input_dim: int = 64,
    num_classes: int = 10,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates synthetic feature data and labels mimicking multi-class image embeddings/features.
    """
    rng = np.random.default_rng(seed)
    
    # Generate class centroids
    centroids = rng.normal(0, 2.5, size=(num_classes, input_dim))
    
    samples_per_class = num_samples // num_classes
    X_list = []
    y_list = []
    
    for c in range(num_classes):
        cluster_noise = rng.normal(0, 1.2, size=(samples_per_class, input_dim))
        X_c = centroids[c] + cluster_noise
        y_c = np.full(samples_per_class, c, dtype=np.int64)
        X_list.append(X_c)
        y_list.append(y_c)
        
    X = np.vstack(X_list).astype(np.float32)
    y = np.concatenate(y_list).astype(np.int64)
    
    # Shuffle
    indices = rng.permutation(len(y))
    return X[indices], y[indices]


def partition_data(
    X: np.ndarray,
    y: np.ndarray,
    num_clients: int = 5,
    non_iid: bool = True,
    alpha: float = 0.5,
    seed: int = 42
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Partitions dataset across clients.
    If non_iid=True, uses Dirichlet distribution with parameter alpha (smaller alpha = more non-IID/skewed).
    """
    rng = np.random.default_rng(seed)
    num_classes = len(np.unique(y))
    client_data = {}
    
    if not non_iid:
        # Uniform IID partitioning
        indices = rng.permutation(len(y))
        chunks = np.array_split(indices, num_clients)
        for i, idx in enumerate(chunks):
            client_id = f"client_{i+1}"
            client_data[client_id] = (X[idx], y[idx])
        return client_data

    # Non-IID Partitioning via Dirichlet Distribution
    class_indices = [np.where(y == c)[0] for c in range(num_classes)]
    client_indices = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        c_idx = rng.permutation(class_indices[c])
        # Dirichlet proportions for this class across clients
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        # Scale to counts
        counts = (proportions * len(c_idx)).astype(int)
        # Fix remainder
        counts[-1] = len(c_idx) - np.sum(counts[:-1])
        
        start = 0
        for i in range(num_clients):
            end = start + counts[i]
            client_indices[i].extend(c_idx[start:end])
            start = end

    for i in range(num_clients):
        client_id = f"client_{i+1}"
        idx = np.array(client_indices[i], dtype=int)
        if len(idx) == 0:
            # Fallback if unlucky Dirichlet assignment
            idx = rng.choice(len(y), size=20, replace=False)
        rng.shuffle(idx)
        client_data[client_id] = (X[idx], y[idx])

    return client_data
