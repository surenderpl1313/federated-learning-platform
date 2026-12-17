# Privacy-Preserving Federated Learning Platform

A comprehensive, production-grade federated learning platform engineered for secure distributed AI model training across privacy-sensitive domains (Healthcare, Banking/Finance, and Research).

---

## 📌 Project Overview & Research Highlights

Traditional centralized machine learning aggregates raw user/patient records onto central servers, violating data protection regulations (GDPR, HIPAA, CCPA). Federated Learning (FL) resolves this by keeping raw data on local edge devices and sharing only weight updates.

However, standard FL still faces critical vulnerabilities:
1. **Privacy Leakage**: Model gradients can leak raw data via gradient inversion and membership inference attacks.
2. **Model Poisoning**: Malicious edge participants can craft Byzantine updates to corrupt the global model.
3. **Non-IID Divergence**: Highly skewed decentralized data distributions cause client drift.
4. **Communication Overhead**: Heavy cryptographic protocols (like homomorphic encryption) impose prohibitive latency.

### 🌟 Key Integrated Innovations
- **Differential Privacy (DP)**: Local $L_2$ gradient clipping and calibrated Gaussian noise injection ($\sigma = \frac{C \sqrt{2 \ln(1.25/\delta)}}{\epsilon}$) with an **Adaptive Epsilon Scheduler** ($\epsilon=16 \to 4$).
- **End-to-End Cryptography**: High-performance authenticated AEAD encryption via **ChaCha20-Poly1305** ($<50\text{ms}$ latency with 96-bit unique nonces).
- **Byzantine-Robust Defense**: Robust coordinate-wise median aggregation combined with a **Median Absolute Deviation (MAD) 3-$\sigma$ gradient norm anomaly detector** that isolates malicious attackers.
- **Variance-Reduced Momentum Aggregation**: Momentum buffer ($\beta=0.9$) that smooths out DP-induced gradient noise and accelerates global convergence.
- **Interactive Web Dashboard**: Live web interface displaying convergence metrics, privacy budget telemetry, and real-time Byzantine forensics.

---

## 🏗️ Project Architecture

```
federated-learning-platform/
├── client/                     # Edge client implementation
│   ├── privacy.py              # Differential Privacy (Gaussian noise & clipping)
│   ├── encryption.py           # ChaCha20-Poly1305 AEAD encryption & key manager
│   └── training.py             # Local SGD, FedProx proximal term & Byzantine attack simulation
├── server/                     # Central Aggregator & Coordinator
│   ├── aggregation.py          # FedAvg, Coordinate-wise Median & Byzantine detector
│   ├── orchestration.py        # Round dispatch, client coordination & evaluation
│   ├── database.py             # SQLite WAL metrics logger & compliance audit trails
│   └── app.py                  # FastAPI server & interactive live dashboard
├── shared/                     # Common utilities & datasets
│   ├── models.py               # Feed-forward neural network
│   └── datasets.py             # Synthetic classification generator & Dirichlet Non-IID partitioner
├── tests/                      # Automated test suite
│   ├── test_privacy.py         # DP bounds, clipping and noise verification
│   ├── test_encryption.py      # Encryption, decryption & tamper resistance tests
│   ├── test_aggregation.py     # Median aggregation & Byzantine detection tests
│   └── test_e2e.py             # End-to-end multi-round integration test
├── data/                       # Persistent SQLite database storage
├── run_demo.py                 # Command-line interface for fast demonstrations
├── requirements.txt            # Python dependencies
└── .env.example                # Environment configuration template
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Installation
Ensure you have Python 3.8+ installed. Install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
Run the test suite to verify all mathematical bounds, cryptographic integrity, and end-to-end integration:
```bash
python -m pytest tests -v
```

### 3. Launch CLI Demonstration
Run a 5-round training simulation directly in your terminal:
```bash
python run_demo.py --rounds 5 --clients 5 --byzantine-ratio 0.2
```

### 4. Start the Interactive Web Dashboard
Run the FastAPI application:
```bash
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```
Open your browser and navigate to:
**[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 📊 Live Dashboard Features
- **Real-Time Telemetry**: Displays global accuracy, cross-entropy loss, cumulative $\epsilon$ privacy budget, and blocked malicious attacks.
- **Dynamic Charting**: Interactive Chart.js graphs illustrating model convergence across communication rounds.
- **Security Forensics Table**: Displays gradient norms, $\sigma$-deviations, and audit verdicts for every edge client.
- **Interactive Controls**: Customize edge client counts, Byzantine ratio, toggle Differential Privacy, and run single or batch rounds on demand.

---

## 🎓 Viva & Presentation Talking Points
1. **How is privacy preserved?** Raw data never leaves edge nodes. Updates are bounded by $L_2$ clipping and perturbed using calibrated Gaussian noise satisfying $(\epsilon, \delta)$-Differential Privacy before being encrypted with ChaCha20-Poly1305.
2. **How does the server stop poisoning?** The server computes gradient norms and uses Median Absolute Deviation (MAD) to filter out outliers. It then applies coordinate-wise median aggregation, which mathematically tolerates up to $50\%$ Byzantine attackers.
3. **How is noise mitigated?** Differential privacy noise introduces gradient variance. Our server incorporates a momentum buffer ($\beta=0.9$) that smooths out variance over rounds without needing extra communication.
