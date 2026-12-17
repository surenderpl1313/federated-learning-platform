"""
Unit test suite for Differential Privacy mechanism.
Verifies:
1. L2 gradient clipping constraint
2. Noise scale computation
3. Gaussian noise dispersion
4. Adaptive epsilon scheduling
"""

import numpy as np
import pytest
from client.privacy import DifferentialPrivacyMechanism, AdaptiveEpsilonScheduler


def test_gradient_clipping_bounds():
    clip_norm = 1.0
    dp = DifferentialPrivacyMechanism(epsilon=8.0, delta=1e-5, gradient_clip_norm=clip_norm)
    
    # Large mock gradients
    grads = {
        "W1": np.array([[5.0, -10.0], [8.0, 4.0]], dtype=np.float32),
        "b1": np.array([3.0, 4.0], dtype=np.float32)
    }
    
    clipped, original_norm = dp.clip_gradients(grads)
    
    # Verify original norm exceeded clip_norm
    assert original_norm > clip_norm
    
    # Verify clipped norm is <= clip_norm + tolerance
    clipped_sq_norm = sum(np.sum(np.square(v)) for v in clipped.values())
    clipped_norm = np.sqrt(clipped_sq_norm)
    assert clipped_norm <= clip_norm + 1e-5


def test_gaussian_noise_injection():
    dp = DifferentialPrivacyMechanism(epsilon=8.0, delta=1e-5, gradient_clip_norm=1.0)
    
    # Zero gradients
    grads = {"W": np.zeros((100, 100), dtype=np.float32)}
    noisy = dp.add_gaussian_noise(grads, seed=42)
    
    # Verify standard deviation matches noise_scale
    sample_std = np.std(noisy["W"])
    assert sample_std > 0.0
    assert abs(sample_std - dp.noise_scale) < 0.05


def test_adaptive_epsilon_scheduler():
    scheduler = AdaptiveEpsilonScheduler(total_rounds=10, start_epsilon=16.0, end_epsilon=4.0)
    
    assert scheduler.get_epsilon() == 16.0
    
    # Advance half way
    for _ in range(5):
        scheduler.step()
    assert abs(scheduler.get_epsilon() - 10.0) < 0.1
    
    # Advance to end
    for _ in range(5):
        scheduler.step()
    assert abs(scheduler.get_epsilon() - 4.0) < 0.1
