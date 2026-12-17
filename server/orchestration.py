"""
Server Orchestrator for Privacy-Preserving Federated Learning.
Coordinates round cycles:
1. Client selection & dispatch
2. Local training simulation (or remote payload ingestion)
3. Cryptographic decryption & validation
4. Byzantine outlier detection & filtering
5. Robust aggregation (FedAvg / Coordinate-wise Median / Momentum)
6. Global test evaluation & compliance logging to SQLite
"""

import time
import numpy as np
from typing import Dict, List, Any, Optional
from shared.models import FederatedNN
from shared.datasets import generate_synthetic_fl_dataset, partition_data
from client.training import ClientTrainer
from client.privacy import DifferentialPrivacyMechanism, AdaptiveEpsilonScheduler
from client.encryption import KeyManager
from server.aggregation import FederatedAggregator
from server.database import MetricsDatabase


class FederatedOrchestrator:
    """
    Central Coordinator managing federated learning experiments and production rounds.
    """
    def __init__(
        self,
        num_clients: int = 5,
        byzantine_ratio: float = 0.2,
        non_iid: bool = True,
        privacy_enabled: bool = True,
        start_epsilon: float = 8.0,
        aggregation_method: str = "median", # 'fedavg' or 'median'
        db_path: str = "data/federated_training.db",
        seed: int = 42
    ):
        self.num_clients = num_clients
        self.byzantine_ratio = byzantine_ratio
        self.non_iid = non_iid
        self.privacy_enabled = privacy_enabled
        self.aggregation_method = aggregation_method
        self.db = MetricsDatabase(db_path)
        self.key_manager = KeyManager()
        self.seed = seed

        # Generate global test set and partitioned client training sets
        self.X_all, self.y_all = generate_synthetic_fl_dataset(num_samples=2000, seed=seed)
        split_idx = int(0.8 * len(self.y_all))
        self.X_train_full = self.X_all[:split_idx]
        self.y_train_full = self.y_all[:split_idx]
        self.X_test = self.X_all[split_idx:]
        self.y_test = self.y_all[split_idx:]

        # Global Model
        self.global_model = FederatedNN(input_dim=self.X_all.shape[1], output_dim=10, seed=seed)
        self.aggregator = FederatedAggregator(self.global_model.get_weights())

        # Setup DP Scheduler
        self.scheduler = AdaptiveEpsilonScheduler(total_rounds=10, start_epsilon=start_epsilon, end_epsilon=4.0)
        
        # Partition data across clients
        self.client_partitions = partition_data(
            self.X_train_full, self.y_train_full,
            num_clients=self.num_clients, non_iid=self.non_iid, seed=seed
        )

        # Initialize clients
        num_malicious = int(np.round(self.num_clients * self.byzantine_ratio))
        self.clients: Dict[str, ClientTrainer] = {}
        client_ids = list(self.client_partitions.keys())

        for idx, cid in enumerate(client_ids):
            X_c, y_c = self.client_partitions[cid]
            is_mal = (idx < num_malicious)
            attack = "extreme_scaling" if is_mal else None
            encryptor = self.key_manager.get_encryptor(cid)
            self.clients[cid] = ClientTrainer(
                client_id=cid,
                X_train=X_c,
                y_train=y_c,
                is_malicious=is_mal,
                attack_type=attack,
                encryptor=encryptor
            )

        self.current_round = 0
        self.history = []

    def run_round(self, local_epochs: int = 2, batch_size: int = 32, lr: float = 0.05) -> Dict[str, Any]:
        """
        Executes one complete federated training round.
        """
        round_start_time = time.time()
        self.current_round += 1
        current_epsilon = self.scheduler.get_epsilon() if self.privacy_enabled else 0.0
        delta = 1e-5

        # DP mechanism for this round
        dp_mech = DifferentialPrivacyMechanism(epsilon=current_epsilon, delta=delta) if self.privacy_enabled else None

        # Step 1: Client local training & encryption
        client_deltas_raw = {}
        client_metrics_list = []
        encrypted_payloads = {}

        global_weights = self.global_model.get_weights()

        for cid, client in self.clients.items():
            deltas, metrics = client.train_locally(
                global_weights=global_weights,
                epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                dp_mechanism=dp_mech
            )
            # Authenticated AEAD Encryption step
            encrypted_b64 = client.get_encrypted_update(deltas)
            encrypted_payloads[cid] = encrypted_b64
            client_metrics_list.append(metrics)

        # Step 2: Server decrypts updates
        decrypted_deltas = {}
        for cid, enc_b64 in encrypted_payloads.items():
            encryptor = self.key_manager.get_encryptor(cid)
            decrypted = encryptor.decrypt_weights(enc_b64)
            decrypted_deltas[cid] = decrypted

        # Step 3: Byzantine Outlier Detection (Norm Analysis)
        client_ids = list(decrypted_deltas.keys())
        deltas_list = [decrypted_deltas[cid] for cid in client_ids]

        suspicious_ids, forensics = self.aggregator.detect_byzantine_clients(
            client_ids=client_ids,
            client_deltas=deltas_list,
            threshold_sigma=2.5
        )

        # Log forensic records
        for f in forensics:
            self.db.log_byzantine_detection(
                round_id=self.current_round,
                client_id=f["client_id"],
                norm=f["norm"],
                mean_norm=f["mean_norm"],
                std_norm=f["std_norm"],
                sigma_deviation=f["sigma_deviation"],
                status=f["status"]
            )

        # Filter out Byzantine updates if using robust pipeline
        valid_deltas = [
            decrypted_deltas[cid] for cid in client_ids
            if cid not in suspicious_ids
        ]
        
        # Step 4: Aggregation
        if self.aggregation_method == "fedavg":
            # If standard FedAvg without filtering is tested, keep all
            if len(valid_deltas) == 0:
                valid_deltas = deltas_list
            aggregated_delta = self.aggregator.fedavg(valid_deltas)
        else: # Coordinate-wise median
            if len(valid_deltas) == 0:
                valid_deltas = deltas_list
            aggregated_delta = self.aggregator.coordinate_wise_median(valid_deltas)

        # Step 5: Variance-Reduced step updating global model
        updated_weights = self.aggregator.apply_variance_reduced_step(aggregated_delta, learning_rate=1.0)
        self.global_model.set_weights(updated_weights)

        # Step 6: Global Model Evaluation on test set
        test_acc, test_loss = self.global_model.evaluate(self.X_test, self.y_test)
        round_duration = time.time() - round_start_time

        # Step 7: Record metrics to Database
        self.db.log_round(
            round_id=self.current_round,
            num_clients=len(self.clients),
            num_byzantine=len(suspicious_ids),
            aggregation_method=self.aggregation_method,
            global_accuracy=test_acc,
            global_loss=test_loss,
            round_time_seconds=round_duration,
            epsilon=current_epsilon,
            delta=delta
        )

        for m in client_metrics_list:
            is_rejected = m["client_id"] in suspicious_ids
            self.db.log_client_training(
                round_id=self.current_round,
                client_id=m["client_id"],
                num_samples=m["num_samples"],
                local_accuracy=m["local_accuracy"],
                local_loss=m["local_loss"],
                update_norm=m["update_norm"],
                is_malicious=m["is_malicious"],
                rejected=is_rejected
            )

        # Advance epsilon scheduler
        self.scheduler.step()

        result = {
            "round_id": self.current_round,
            "global_accuracy": round(test_acc, 2),
            "global_loss": round(test_loss, 4),
            "participants": len(self.clients),
            "byzantine_detected": suspicious_ids,
            "byzantine_count": len(suspicious_ids),
            "epsilon": round(current_epsilon, 2),
            "delta": delta,
            "duration_seconds": round(round_duration, 3),
            "aggregation_method": self.aggregation_method
        }
        self.history.append(result)
        return result
