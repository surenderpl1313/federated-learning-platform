"""
End-to-End System Integration Test.
Runs a 3-round training cycle across multiple clients with Differential Privacy,
AEAD ChaCha20 encryption, Byzantine corruption, and SQLite database logging.
"""

import os
import pytest
from server.orchestration import FederatedOrchestrator
from server.database import MetricsDatabase


def test_full_pipeline_round_execution(tmp_path):
    test_db = str(tmp_path / "test_fl.db")
    
    orchestrator = FederatedOrchestrator(
        num_clients=5,
        byzantine_ratio=0.2, # 1 malicious client
        non_iid=True,
        privacy_enabled=True,
        start_epsilon=8.0,
        aggregation_method="median",
        db_path=test_db,
        seed=123
    )

    # Run 3 training rounds
    for r in range(3):
        res = orchestrator.run_round(local_epochs=2, lr=0.05)
        assert res["round_id"] == r + 1
        assert res["participants"] == 5
        assert res["duration_seconds"] > 0
        assert "client_1" in res["byzantine_detected"] or len(res["byzantine_detected"]) >= 1

    # Verify Database entries
    db = MetricsDatabase(test_db)
    rounds = db.get_all_rounds()
    assert len(rounds) == 3
    assert rounds[-1]["round_id"] == 3
    assert rounds[-1]["num_byzantine"] >= 1
    
    # Verify Byzantine detection records
    logs = db.get_byzantine_logs()
    assert len(logs) > 0
    assert any(l["status"] == "REJECTED_BYZANTINE" for l in logs)
