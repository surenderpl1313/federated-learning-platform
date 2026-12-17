"""
Command-line runner and demo script for Privacy-Preserving Federated Learning.
Demonstrates:
- Initializing FL server with edge clients
- Executing multiple training rounds with Differential Privacy
- Encrypting client updates with AEAD ChaCha20-Poly1305
- Catching and rejecting Byzantine malicious attackers
- Convergence progression and SQLite persistence
"""

import sys
import os
import argparse

# Ensure current directory is on PYTHONPATH
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from server.orchestration import FederatedOrchestrator
from server.database import MetricsDatabase


def main():
    parser = argparse.ArgumentParser(description="Privacy-Preserving Federated Learning CLI")
    parser.add_argument("--clients", type=int, default=5, help="Number of edge clients (default: 5)")
    parser.add_argument("--rounds", type=int, default=5, help="Number of federated training rounds (default: 5)")
    parser.add_argument("--byzantine-ratio", type=float, default=0.2, help="Ratio of malicious clients (default: 0.2)")
    parser.add_argument("--epsilon", type=float, default=8.0, help="Initial privacy budget epsilon (default: 8.0)")
    parser.add_argument("--aggregation", choices=["median", "fedavg"], default="median", help="Aggregation rule (default: median)")
    parser.add_argument("--non-iid", action="store_true", default=True, help="Use non-IID Dirichlet partition")
    parser.add_argument("--no-dp", action="store_true", help="Disable differential privacy noise injection")
    
    args = parser.parse_args()

    print("\n" + "="*70)
    print("[*] PRIVACY-PRESERVING FEDERATED LEARNING PLATFORM")
    print("    Integrating Differential Privacy, AEAD Encryption & Byzantine Defense")
    print("="*70)
    print("Configurations:")
    print(f" - Edge Clients:        {args.clients}")
    print(f" - Malicious Ratio:     {int(args.byzantine_ratio * 100)}%")
    print(f" - Differential Privacy: {'Disabled' if args.no_dp else f'Enabled (eps={args.epsilon})'}")
    print(f" - Data Distribution:   {'Non-IID (Skewed)' if args.non_iid else 'IID'}")
    print(f" - Aggregation Rule:    {args.aggregation.upper()}")
    print("="*70 + "\n")

    db_file = "data/federated_training.db"
    db = MetricsDatabase(db_file)
    db.clear_database()

    orchestrator = FederatedOrchestrator(
        num_clients=args.clients,
        byzantine_ratio=args.byzantine_ratio,
        non_iid=args.non_iid,
        privacy_enabled=not args.no_dp,
        start_epsilon=args.epsilon,
        aggregation_method=args.aggregation,
        db_path=db_file
    )

    for r in range(args.rounds):
        res = orchestrator.run_round(local_epochs=2, lr=0.05)
        byz_str = ", ".join(res["byzantine_detected"]) if res["byzantine_detected"] else "None detected"
        print(f"Round {res['round_id']:02d}/{args.rounds:02d} | "
              f"Acc: {res['global_accuracy']:5.2f}% | "
              f"Loss: {res['global_loss']:.4f} | "
              f"eps: {res['epsilon']:4.1f} | "
              f"Byzantine Blocked: [{byz_str}] | "
              f"Time: {res['duration_seconds']:.2f}s")

    print("\n" + "="*70)
    print("[+] Federated Learning completed successfully!")
    print(f"[*] Database updated: {os.path.abspath(db_file)}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
