"""
SQLite Database Storage and Metrics Logger.
Maintains persistent records of:
- Training rounds (round_id, accuracy, loss, participants, byzantine_detected, round_time)
- Byzantine anomaly logs (client_id, norm, deviation_sigma, status)
- Privacy accounting (epsilon, delta, cumulative_epsilon)
"""

import sqlite3
import os
from datetime import datetime
from typing import Dict, List, Any, Optional


class MetricsDatabase:
    """
    Thread-safe SQLite database manager for FL telemetry and compliance audit trails.
    """
    def __init__(self, db_path: str = "data/federated_training.db"):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.init_database()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for high concurrency
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def init_database(self):
        """Initializes tables schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Rounds table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS rounds (
                round_id INTEGER PRIMARY KEY,
                timestamp TEXT,
                num_clients INTEGER,
                num_byzantine INTEGER,
                aggregation_method TEXT,
                global_accuracy REAL,
                global_loss REAL,
                round_time_seconds REAL,
                epsilon REAL,
                delta REAL
            )
            """)

            # Anomaly detections table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS byzantine_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_id INTEGER,
                client_id TEXT,
                norm REAL,
                mean_norm REAL,
                std_norm REAL,
                sigma_deviation REAL,
                status TEXT,
                timestamp TEXT
            )
            """)

            # Client participation table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS client_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_id INTEGER,
                client_id TEXT,
                num_samples INTEGER,
                local_accuracy REAL,
                local_loss REAL,
                update_norm REAL,
                is_malicious INTEGER,
                rejected INTEGER
            )
            """)

            conn.commit()

    def log_round(
        self,
        round_id: int,
        num_clients: int,
        num_byzantine: int,
        aggregation_method: str,
        global_accuracy: float,
        global_loss: float,
        round_time_seconds: float,
        epsilon: float,
        delta: float
    ):
        """Logs aggregated statistics for a training round."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT OR REPLACE INTO rounds (
                round_id, timestamp, num_clients, num_byzantine,
                aggregation_method, global_accuracy, global_loss,
                round_time_seconds, epsilon, delta
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                round_id,
                datetime.now().isoformat(),
                num_clients,
                num_byzantine,
                aggregation_method,
                float(global_accuracy),
                float(global_loss),
                float(round_time_seconds),
                float(epsilon),
                float(delta)
            ))
            conn.commit()

    def log_byzantine_detection(
        self,
        round_id: int,
        client_id: str,
        norm: float,
        mean_norm: float,
        std_norm: float,
        sigma_deviation: float,
        status: str
    ):
        """Records an anomaly event for security forensics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO byzantine_logs (
                round_id, client_id, norm, mean_norm, std_norm,
                sigma_deviation, status, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                round_id, client_id, float(norm), float(mean_norm),
                float(std_norm), float(sigma_deviation), status,
                datetime.now().isoformat()
            ))
            conn.commit()

    def log_client_training(
        self,
        round_id: int,
        client_id: str,
        num_samples: int,
        local_accuracy: float,
        local_loss: float,
        update_norm: float,
        is_malicious: bool,
        rejected: bool
    ):
        """Logs per-client metrics."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO client_records (
                round_id, client_id, num_samples, local_accuracy,
                local_loss, update_norm, is_malicious, rejected
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                round_id, client_id, num_samples, float(local_accuracy),
                float(local_loss), float(update_norm), int(is_malicious), int(rejected)
            ))
            conn.commit()

    def get_all_rounds(self) -> List[Dict[str, Any]]:
        """Retrieves history of training rounds ordered chronologically."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM rounds ORDER BY round_id ASC")
            return [dict(row) for row in cursor.fetchall()]

    def get_byzantine_logs(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieves recent anomaly detection logs."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM byzantine_logs ORDER BY id DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_client_records(self, round_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieves client participation records."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if round_id is not None:
                cursor.execute("SELECT * FROM client_records WHERE round_id = ? ORDER BY client_id ASC", (round_id,))
            else:
                cursor.execute("SELECT * FROM client_records ORDER BY id DESC LIMIT 100")
            return [dict(row) for row in cursor.fetchall()]

    def clear_database(self):
        """Resets training history for new experiments."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM rounds")
            cursor.execute("DELETE FROM byzantine_logs")
            cursor.execute("DELETE FROM client_records")
            conn.commit()
