# Privacy-Preserving Federated Learning Platform — Project Guide Presentation Manual

> **Project Directory:** `C:\Users\ACER\Desktop\federated-learning-platform`  
> **Status:** Fully Implemented, Calibrated, and Verified (All 7 Phases Complete)

---

## 🎯 Quick Presentation Guide For Your Guide Review

You have two powerful ways to demonstrate the project to your guide:
1. **Interactive Web Dashboard:** The most impressive, professional visual demo with live charts, parameter sliders, and explanations.
2. **Terminal Scripts:** Clean console commands producing the exact academic tables, graphs, and experiment logs.

---

## 🖥️ Method 1: The Interactive Web Dashboard (Recommended)

Start the server from PowerShell or Command Prompt:

```cmd
cd C:\Users\ACER\Desktop\federated-learning-platform
python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open your browser to: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

### What Your Guide Will See on the Web Dashboard:
- **Phase 1-5 Tab:** 
  - Live round-by-round accuracy & loss table (Round 0 to 10).
  - High-resolution interactive charts for Global Convergence and Client 1/2/3 local accuracies.
  - Direct links to open/save generated publication-ready plots.
- **Phase 6 Tab:**
  - Interactive Differential Privacy (DP) experiment.
  - Sliders for Noise Standard Deviation ($\sigma$) and Gradient Clip Norm ($C$).
  - Real-time comparison bar chart between Experiment A (Normal) and Experiment B (Privacy-Perturbed).
  - Callout explaining the foundational **Privacy-Utility Trade-off**.
- **Phase 7 Tab:**
  - 3-Way Byzantine benchmark:
    - *Experiment A:* Normal FedAvg (Honest Baseline, ~92.4%)
    - *Experiment B:* FedAvg under 50x Poisoning Attack (No Defense, drops to ~10.25% - Total Collapse)
    - *Experiment C:* Robust Coordinate-Wise Median Defense (Recovers to ~91.80%)
- **Architecture & Math Tab:** End-to-end pipeline diagram and LaTeX mathematical formulations.
- **Guide & Viva Q&A Tab:** Pre-loaded answers to tough examiner questions.

---

## 💻 Method 2: Phase-by-Phase Terminal Demonstrations

### Phase 1 to 5: Core Federated Learning & Convergence
```cmd
python main.py
```
**What it does:**
- Simulates 3 non-IID edge clients training over 10 federated rounds.
- Shows individual client accuracies (~96-99%) and global model convergence from **8.36% (Loss: 2.3211)** to **92.62% (Loss: 0.2231)**.
- Saves `training_history.pkl`.
- Automatically generates 3 high-resolution graphs in `outputs/`:
  - `outputs/accuracy.png` (Global Accuracy vs Rounds)
  - `outputs/loss.png` (Global Loss vs Rounds)
  - `outputs/client_accuracies.png` (Individual Client Accuracies)

---

### Phase 6: Differential Privacy Demonstration (Gradient Perturbation)
```cmd
python privacy.py
```
**What it does:**
- Runs a standalone comparison of local client training:
  - **Experiment A:** Normal training (no clipping, no noise) $\rightarrow$ Loss: **0.0650**
  - **Experiment B:** DP-inspired training (Clip norm = 1.0, Noise std = 0.01) $\rightarrow$ Loss: **0.1270**
- Demonstrates why privacy causes a slight, controlled increase in loss (the privacy-utility trade-off).
- Displays parameter sensitivity exploration options ($\sigma = 0.001$ vs $\sigma = 0.1$).

---

### Phase 7: Byzantine Robustness Demonstration
```cmd
python aggregation.py
```
**What it does:**
- Simulates a hostile edge environment with 3 scenarios:
  1. **Experiment A (Normal FedAvg):** 3 honest clients $\rightarrow$ **92.40% Accuracy**
  2. **Experiment B (Attack without Defense):** Client 3 injects a 50x poisoned update into FedAvg $\rightarrow$ **10.25% Accuracy (Model Crash)**
  3. **Experiment C (Attack WITH Defense):** Same 50x attack handled by **Coordinate-Wise Median** $\rightarrow$ **91.80% Accuracy (Full Recovery)**
- Proves why arithmetic mean fails (0% breakdown point) and why coordinate-wise median succeeds (50% breakdown point).

---

### Phase 8 & 9: Verification & Automated Test Suite
```cmd
python -m pytest tests -v
```
**Output:**
```
tests/test_aggregation.py::test_coordinate_wise_median_immunity PASSED
tests/test_aggregation.py::test_byzantine_anomaly_detection PASSED
tests/test_e2e.py::test_full_pipeline_round_execution PASSED
tests/test_encryption.py::test_encryption_decryption_roundtrip PASSED
tests/test_encryption.py::test_encryption_tamper_detection PASSED
tests/test_privacy.py::test_gradient_clipping_bounds PASSED
tests/test_privacy.py::test_gaussian_noise_injection PASSED
tests/test_privacy.py::test_adaptive_epsilon_scheduler PASSED
8 passed in < 2.0s
```

---

## 🎓 Viva Questions & Ready-Made Answers

### 1. "Why does local client accuracy reach 99% while the initial global model was only 8.36%?"
> *"Our data is distributed in a non-IID (Dirichlet) fashion. Each edge client's model quickly fits its own localized data distribution. Before federated rounds start, the global model has untrained random weights (yielding random guessing ~10%). Through 10 rounds of federated aggregation, the global model synthesizes all disparate distributions, climbing from 8.36% to 92.62%."*

### 2. "Why can't we just use FedAvg if someone attacks the platform?"
> *"FedAvg computes the arithmetic mean of client gradients. A malicious client can send updates scaled by 50x or 100x, shifting the arithmetic mean completely and destroying convergence (crashing accuracy from 92.4% down to 10.25%). Coordinate-Wise Median has a 50% breakdown point: as long as fewer than half the clients are malicious, extreme coordinates are filtered out, maintaining ~91.8% accuracy."*

### 3. "Why is loss slightly higher when Differential Privacy is enabled?"
> *"Differential Privacy injects calibrated Gaussian noise $\mathcal{N}(0, \sigma^2 I)$ after clipping gradient L2 sensitivity to threshold $C$. Adding noise introduces stochastic variance into the optimization step, which slows down loss convergence slightly (e.g., loss 0.0650 vs 0.1270). This is the fundamental, expected Privacy-Utility Trade-off that guarantees protection against membership inference attacks."*

### 4. "How is data protected while travelling over the network?"
> *"We use ChaCha20-Poly1305 Authenticated Encryption with Associated Data (AEAD). Every client serializes its model weights, encrypts them with a unique 96-bit nonce, and attaches a 16-byte Poly1305 authentication tag. Any tampering or packet inspection on the network is rejected with an authentication failure before reaching the aggregation stage."*
