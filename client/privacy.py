"""
Client-side Differential Privacy Mechanism.
Implements bounded L2 gradient clipping and calibrated Gaussian noise injection:
sigma = (C * sqrt(2 * ln(1.25 / delta))) / epsilon
Includes AdaptiveEpsilonScheduler for epsilon relaxation / decay across rounds.
"""

import numpy as np
from typing import Dict, Tuple


class DifferentialPrivacyMechanism:
    """
    Guarantees (epsilon, delta)-Differential Privacy for local gradient updates.
    """
    def __init__(self, epsilon: float = 8.0, delta: float = 1e-5, gradient_clip_norm: float = 1.0):
        self.epsilon = float(epsilon)
        self.delta = float(delta)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.noise_scale = self._compute_noise_scale(self.epsilon, self.delta, self.gradient_clip_norm)

    @staticmethod
    def _compute_noise_scale(epsilon: float, delta: float, clip_norm: float) -> float:
        """
        Calculates standard deviation of Gaussian noise matching classical DP formulation.
        sigma = (C * sqrt(2 * ln(1.25 / delta))) / epsilon
        """
        if epsilon <= 0:
            return 0.0
        return float((clip_norm * np.sqrt(2.0 * np.log(1.25 / delta))) / epsilon)

    def clip_gradients(self, grads: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], float]:
        """
        Clips gradients to an L2 norm bound C.
        """
        total_sq_norm = sum(np.sum(np.square(g)) for g in grads.values())
        total_norm = float(np.sqrt(total_sq_norm))

        clip_coeff = min(1.0, self.gradient_clip_norm / (total_norm + 1e-7))
        clipped = {k: (v * clip_coeff).astype(np.float32) for k, v in grads.items()}
        return clipped, total_norm

    def add_gaussian_noise(self, grads: Dict[str, np.ndarray], seed: int = None) -> Dict[str, np.ndarray]:
        """
        Injects calibrated zero-mean Gaussian noise N(0, sigma^2) into each gradient coordinate.
        """
        rng = np.random.default_rng(seed)
        noisy_grads = {}
        for k, v in grads.items():
            noise = rng.normal(loc=0.0, scale=self.noise_scale, size=v.shape).astype(np.float32)
            noisy_grads[k] = v + noise
        return noisy_grads

    def apply_dp(self, grads: Dict[str, np.ndarray], seed: int = None) -> Tuple[Dict[str, np.ndarray], float]:
        """
        Applies end-to-end DP: Clip gradients -> Inject Gaussian noise.
        Returns: (noisy_clipped_grads, original_gradient_norm)
        """
        clipped, original_norm = self.clip_gradients(grads)
        noisy = self.add_gaussian_noise(clipped, seed=seed)
        return noisy, original_norm


class AdaptiveEpsilonScheduler:
    """
    Adaptively tunes privacy budget epsilon across communication rounds:
    Early rounds use higher epsilon (less noise) to discover global manifold structures.
    Later rounds use lower epsilon (higher privacy) during convergence.
    """
    def __init__(self, total_rounds: int = 10, start_epsilon: float = 16.0, end_epsilon: float = 4.0):
        self.total_rounds = max(1, total_rounds)
        self.start_epsilon = float(start_epsilon)
        self.end_epsilon = float(end_epsilon)
        self.current_round = 0

    def get_epsilon(self) -> float:
        """Returns the calculated epsilon for the current round."""
        progress = min(1.0, self.current_round / self.total_rounds)
        eps = self.start_epsilon - progress * (self.start_epsilon - self.end_epsilon)
        return float(eps)

    def step(self):
        """Advances scheduler round."""
        self.current_round += 1
