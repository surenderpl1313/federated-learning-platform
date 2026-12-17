"""
Model architectures and neural network representations for federated learning.
Uses NumPy for universally compatible, ultra-fast, dependency-free execution across all Python environments.
Supports optional PyTorch tensors when available.
"""

import numpy as np
from typing import Dict, Any, Tuple


class FederatedNN:
    """
    Feed-Forward Neural Network implemented in pure NumPy.
    Architecture: Input -> Dense(128) -> ReLU -> Dense(64) -> ReLU -> Dense(10, Softmax)
    Perfect for MNIST, synthetic classification, disease prediction & fraud detection.
    """
    def __init__(self, input_dim: int = 64, hidden_dim1: int = 128, hidden_dim2: int = 64, output_dim: int = 10, seed: int = 42):
        self.input_dim = input_dim
        self.hidden_dim1 = hidden_dim1
        self.hidden_dim2 = hidden_dim2
        self.output_dim = output_dim
        
        # Initialize weights with He initialization
        rng = np.random.default_rng(seed)
        self.weights: Dict[str, np.ndarray] = {
            "W1": rng.normal(0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim1)).astype(np.float32),
            "b1": np.zeros(hidden_dim1, dtype=np.float32),
            "W2": rng.normal(0, np.sqrt(2.0 / hidden_dim1), (hidden_dim1, hidden_dim2)).astype(np.float32),
            "b2": np.zeros(hidden_dim2, dtype=np.float32),
            "W3": rng.normal(0, np.sqrt(2.0 / hidden_dim2), (hidden_dim2, output_dim)).astype(np.float32),
            "b3": np.zeros(output_dim, dtype=np.float32),
        }
        
    def get_weights(self) -> Dict[str, np.ndarray]:
        """Returns deep copy of weights as numpy arrays."""
        return {k: v.copy() for k, v in self.weights.items()}

    def set_weights(self, new_weights: Dict[str, np.ndarray]):
        """Sets network parameters from a dictionary."""
        for k in self.weights:
            if k in new_weights:
                self.weights[k] = np.array(new_weights[k], dtype=np.float32).copy()

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / (np.sum(exp_x, axis=-1, keepdims=True) + 1e-9)

    def forward(self, X: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward propagation.
        Returns:
            probs: Class probabilities (batch_size, output_dim)
            cache: Cached activations for backpropagation
        """
        z1 = np.dot(X, self.weights["W1"]) + self.weights["b1"]
        a1 = self.relu(z1)

        z2 = np.dot(a1, self.weights["W2"]) + self.weights["b2"]
        a2 = self.relu(z2)

        z3 = np.dot(a2, self.weights["W3"]) + self.weights["b3"]
        probs = self.softmax(z3)

        cache = {
            "X": X,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "probs": probs
        }
        return probs, cache

    def compute_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        """Cross-entropy loss calculation."""
        batch_size = len(y)
        correct_probs = probs[np.arange(batch_size), y]
        loss = -np.mean(np.log(np.clip(correct_probs, 1e-12, 1.0)))
        return float(loss)

    def backward(self, cache: Dict[str, np.ndarray], y: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Backpropagation computing exact analytical gradients for all layers.
        """
        batch_size = len(y)
        probs = cache["probs"]
        
        # dL/dz3 for CrossEntropy + Softmax
        dz3 = probs.copy()
        dz3[np.arange(batch_size), y] -= 1.0
        dz3 /= batch_size

        dW3 = np.dot(cache["a2"].T, dz3)
        db3 = np.sum(dz3, axis=0)

        # Layer 2
        da2 = np.dot(dz3, self.weights["W3"].T)
        dz2 = da2 * (cache["z2"] > 0)
        dW2 = np.dot(cache["a1"].T, dz2)
        db2 = np.sum(dz2, axis=0)

        # Layer 1
        da1 = np.dot(dz2, self.weights["W2"].T)
        dz1 = da1 * (cache["z1"] > 0)
        dW1 = np.dot(cache["X"].T, dz1)
        db1 = np.sum(dz1, axis=0)

        return {
            "W1": dW1.astype(np.float32),
            "b1": db1.astype(np.float32),
            "W2": dW2.astype(np.float32),
            "b2": db2.astype(np.float32),
            "W3": dW3.astype(np.float32),
            "b3": db3.astype(np.float32)
        }

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Evaluates accuracy and loss.
        Returns: (accuracy [0..100%], loss)
        """
        if len(y) == 0:
            return 0.0, 0.0
        probs, _ = self.forward(X)
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y) * 100.0)
        loss = self.compute_loss(probs, y)
        return acc, loss
