"""
Local Client Training Execution Engine.
Manages local datasets, SGD iterations, differential privacy noise injection,
proximal terms for non-IID data handling (FedProx), and Byzantine attack simulations.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from shared.models import FederatedNN
from client.privacy import DifferentialPrivacyMechanism
from client.encryption import ChaCha20Encryptor


class ClientTrainer:
    """
    Executes local model training on decentralized data.
    """
    def __init__(
        self,
        client_id: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        model: Optional[FederatedNN] = None,
        is_malicious: bool = False,
        attack_type: Optional[str] = None, # 'random_noise', 'sign_flip', 'extreme_scaling'
        encryptor: Optional[ChaCha20Encryptor] = None
    ):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.num_samples = len(y_train)
        self.model = model or FederatedNN(input_dim=X_train.shape[1], output_dim=len(np.unique(y_train)))
        self.is_malicious = is_malicious
        self.attack_type = attack_type
        self.encryptor = encryptor or ChaCha20Encryptor()

    def train_locally(
        self,
        global_weights: Dict[str, np.ndarray],
        epochs: int = 2,
        batch_size: int = 32,
        lr: float = 0.05,
        dp_mechanism: Optional[DifferentialPrivacyMechanism] = None,
        mu_proximal: float = 0.01
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
        """
        Executes local SGD with FedProx proximal term and optional DP noise.
        Computes model update delta: Delta_theta = theta_local - theta_global.
        
        Returns:
            delta_weights: The parameter update dict
            metrics: Dictionary of local loss, acc, norm, and privacy info
        """
        # Load starting global model parameters
        self.model.set_weights(global_weights)
        initial_weights = self.model.get_weights()

        num_samples = len(self.y_train)
        indices = np.arange(num_samples)

        epoch_loss = 0.0
        for _ in range(epochs):
            np.random.shuffle(indices)
            for start_idx in range(0, num_samples, batch_size):
                batch_idx = indices[start_idx:start_idx + batch_size]
                X_batch = self.X_train[batch_idx]
                y_batch = self.y_train[batch_idx]

                probs, cache = self.model.forward(X_batch)
                grads = self.model.backward(cache, y_batch)

                # Proximal term for Non-IID robustness (FedProx): mu * (theta_local - theta_global)
                current_weights = self.model.get_weights()
                for k in grads:
                    prox_term = mu_proximal * (current_weights[k] - initial_weights[k])
                    grads[k] += prox_term

                # Apply DP if specified
                if dp_mechanism is not None:
                    grads, _ = dp_mechanism.apply_dp(grads)

                # SGD update
                for k in self.model.weights:
                    self.model.weights[k] -= lr * grads[k]

                epoch_loss += self.model.compute_loss(probs, y_batch)

        # Compute weight update delta: Delta = theta_final - theta_initial
        final_weights = self.model.get_weights()
        deltas = {k: (final_weights[k] - initial_weights[k]).astype(np.float32) for k in final_weights}

        # Calculate L2 norm of update
        sq_norm = sum(np.sum(np.square(d)) for d in deltas.values())
        update_norm = float(np.sqrt(sq_norm))

        # Check if malicious Byzantine attack should be executed
        if self.is_malicious:
            deltas = self._craft_byzantine_attack(deltas)
            sq_norm = sum(np.sum(np.square(d)) for d in deltas.values())
            update_norm = float(np.sqrt(sq_norm))

        # Evaluate local accuracy
        acc, loss = self.model.evaluate(self.X_train, self.y_train)

        metrics = {
            "client_id": self.client_id,
            "num_samples": self.num_samples,
            "local_accuracy": round(acc, 2),
            "local_loss": round(loss, 4),
            "update_norm": round(update_norm, 4),
            "is_malicious": self.is_malicious
        }

        return deltas, metrics

    def _craft_byzantine_attack(self, deltas: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Crafts adversarial updates to simulate Byzantine sabotage."""
        crafted = {}
        attack = self.attack_type or 'extreme_scaling'
        
        for k, v in deltas.items():
            if attack == 'sign_flip':
                # Reverse the gradient direction entirely
                crafted[k] = -10.0 * v
            elif attack == 'random_noise':
                # Inject massive disruptive Gaussian noise
                crafted[k] = np.random.normal(0, 5.0, size=v.shape).astype(np.float32)
            else: # 'extreme_scaling'
                # Blow up updates by 50x to pull global weights into divergence
                crafted[k] = 50.0 * v
        return crafted

    def get_encrypted_update(self, deltas: Dict[str, np.ndarray]) -> str:
        """Encrypts deltas with AEAD ChaCha20-Poly1305."""
        return self.encryptor.encrypt_weights(deltas)
