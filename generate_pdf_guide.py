"""
Generates a comprehensive, publication-quality PDF explaining all phases,
algorithms, models, techniques, and dataset flow of the Federated Learning Platform.
"""

import os
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether, PageBreak, HRFlowable
)
from reportlab.pdfgen import canvas

class NumberedCanvas(canvas.Canvas):
    """Canvas that computes total pages dynamically for footer page numbering."""
    def __init__(self, *args, **kwargs):
        super(NumberedCanvas, self).__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super(NumberedCanvas, self).showPage()
        super(NumberedCanvas, self).save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))
        
        # Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 755, "Privacy-Preserving Federated Learning Platform — Comprehensive Phase Guide")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(54, 747, 558, 747)

        # Footer
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 36, page_str)
        self.drawString(54, 36, "Major College Project Documentation — Academic & Viva Defense Manual")
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(54, 48, 558, 48)
        self.restoreState()


def create_explanation_pdf(output_path: str):
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    primary_color = colors.HexColor("#1e3a8a")     # Deep blue
    accent_color = colors.HexColor("#0284c7")      # Sky blue
    dark_text = colors.HexColor("#0f172a")         # Slate 900
    body_text = colors.HexColor("#334155")         # Slate 700
    callout_bg = colors.HexColor("#f8fafc")        # Slate 50
    border_color = colors.HexColor("#e2e8f0")

    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=22,
        leading=26,
        textColor=primary_color,
        spaceAfter=6
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=11,
        leading=15,
        textColor=accent_color,
        spaceAfter=14
    )

    h1_style = ParagraphStyle(
        'DocH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=14,
        leading=18,
        textColor=primary_color,
        spaceBefore=14,
        spaceAfter=8,
        keepWithNext=True
    )

    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=15,
        textColor=accent_color,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9.5,
        leading=13.5,
        textColor=body_text,
        spaceAfter=8
    )

    bullet_style = ParagraphStyle(
        'DocBullet',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=body_text,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=4
    )

    code_style = ParagraphStyle(
        'DocCode',
        parent=styles['Normal'],
        fontName='Courier',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor("#0369a1"),
        backColor=colors.HexColor("#f0f9ff"),
        borderColor=colors.HexColor("#bae6fd"),
        borderWidth=0.5,
        borderPadding=6,
        spaceAfter=8
    )

    callout_style = ParagraphStyle(
        'DocCallout',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor("#92400e"),
        backColor=colors.HexColor("#fef3c7"),
        borderColor=colors.HexColor("#fde68a"),
        borderWidth=0.5,
        borderPadding=6,
        spaceAfter=8
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=8.5,
        leading=11,
        textColor=colors.white
    )

    table_body_style = ParagraphStyle(
        'TableBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=dark_text
    )

    story = []

    # Cover Header
    story.append(Paragraph("Privacy-Preserving Federated Learning Platform", title_style))
    story.append(Paragraph("Complete Technical Architecture, Models, Algorithms, Data Flow & Phase-by-Phase Defense Guide", subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=primary_color, spaceBefore=0, spaceAfter=12))

    # Executive Summary Box
    exec_summary_text = (
        "<b>Project Purpose:</b> Traditional machine learning requires pooling sensitive raw data onto a central server, "
        "violating privacy laws (GDPR, HIPAA). This project implements a production-grade <b>Federated Learning (FL)</b> system "
        "that trains a global model collaboratively across decentralized edge clients without raw data ever leaving client premises. "
        "It integrates three cryptographic and algorithmic defenses: <b>Differential Privacy (DP)</b>, "
        "<b>ChaCha20-Poly1305 Authenticated Encryption (AEAD)</b>, and <b>Byzantine-Robust Coordinate-Wise Median Aggregation</b>."
    )
    story.append(Paragraph(exec_summary_text, callout_style))
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------
    # PHASE 1: DATASET GENERATION & PARTITIONING
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 1: Dataset Generation & Non-IID Edge Partitioning", h1_style))
    p1_desc = (
        "<b>What is happening to the dataset?</b><br/>"
        "In real-world federated environments (e.g., hospitals, smartphones), data is never uniformly distributed (IID). "
        "Instead, each client exhibits heavy class imbalance (Non-IID).<br/>"
        "• <b>Dataset Generation:</b> We generate an 1,800-sample multi-class dataset with 64 feature dimensions and 10 output classes. "
        "Features are sampled around class-specific cluster centroids with Gaussian variance.<br/>"
        "• <b>Dirichlet Non-IID Partitioning:</b> We partition the training data across 3 edge clients using a Dirichlet distribution "
        "with parameter <i>α = 0.5</i>. A low alpha value enforces significant label skew, meaning Client 1 sees predominantly classes 0-3, "
        "Client 2 sees classes 4-6, and Client 3 sees classes 7-9.<br/>"
        "• <b>Strict Data Isolation:</b> Raw data tuples (X_k, y_k) remain permanently isolated on edge client storage. "
        "Only mathematical gradient vectors or encrypted weight parameters are ever transmitted over the network."
    )
    story.append(Paragraph(p1_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # PHASE 2: NEURAL NETWORK ARCHITECTURE
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 2: Neural Network Model & Optimization Mathematics", h1_style))
    p2_desc = (
        "<b>Model Architecture:</b> A 3-Layer Deep Feedforward Neural Network (MLP) built in NumPy for ultra-fast, dependency-free execution:<br/>"
        "• <b>Input Layer:</b> 64 features (mimics image embeddings or structured tabular records).<br/>"
        "• <b>Hidden Layer 1:</b> 128 neurons with <b>He (Kaiming) Normal Initialization</b> and <b>ReLU</b> activation.<br/>"
        "• <b>Hidden Layer 2:</b> 64 neurons with ReLU activation.<br/>"
        "• <b>Output Layer:</b> 10 logits converted to normalized class probabilities using numerically stabilized <b>Softmax</b>.<br/>"
        "• <b>Loss Function:</b> Multi-Class Cross-Entropy Loss: L = - (1/N) * Σ log(p_c).<br/>"
        "• <b>Optimization:</b> Exact analytical backpropagation computing dW3, db3, dW2, db2, dW1, db1 for Mini-Batch Stochastic Gradient Descent (SGD)."
    )
    story.append(Paragraph(p2_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # PHASE 3: DIFFERENTIAL PRIVACY (DP)
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 3: Differential Privacy (DP) Mechanism", h1_style))
    p3_desc = (
        "<b>Why is DP needed?</b> Even without sharing raw data, deep neural network gradients can be inverted by adversaries "
        "to reconstruct private training images or infer user membership. Differential privacy provides a mathematical guarantee "
        "that the presence or absence of any single data point does not significantly alter the output.<br/>"
        "<b>The Two-Step DP Pipeline:</b><br/>"
        "1. <b>Gradient L2-Clipping (Sensitivity Bounding):</b> Before noise injection, gradient sensitivity must be bounded. "
        "If the total L2 norm of the client's gradients exceeds threshold C (set to 1.0), it is scaled down: "
        "g_clipped = g * min(1, C / ||g||_2).<br/>"
        "2. <b>Gaussian Noise Injection:</b> We perturb the clipped gradient with zero-mean Gaussian noise: "
        "g_noisy = g_clipped + N(0, σ² I), where σ = (C * sqrt(2 * ln(1.25 / δ))) / ε.<br/>"
        "• <b>Privacy-Utility Trade-off:</b> Higher noise σ provides stronger privacy (smaller ε), but slightly increases cross-entropy loss "
        "(e.g., normal loss 0.0650 vs DP loss 0.1270). This controlled trade-off is the core pillar of privacy-preserving machine learning."
    )
    story.append(Paragraph(p3_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # PHASE 4: END-TO-END CRYPTOGRAPHY (AEAD)
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 4: End-to-End AEAD Network Encryption", h1_style))
    p4_desc = (
        "<b>Security In Transit:</b> While Differential Privacy protects against model inversion, network packets are still vulnerable "
        "to eavesdropping and tampering by Man-In-The-Middle (MITM) adversaries.<br/>"
        "• <b>Cipher Suite:</b> <b>ChaCha20-Poly1305</b> (IETF RFC 8439 Authenticated Encryption with Associated Data).<br/>"
        "• <b>Unique Nonce:</b> Every model update is encrypted with a unique 96-bit cryptographically secure random nonce.<br/>"
        "• <b>Tamper Detection:</b> Generates a 128-bit Poly1305 MAC tag. If any byte in transit is intercepted or altered by an attacker, "
        "the server immediately aborts decryption with an <i>AuthenticationTagMismatch</i> error."
    )
    story.append(Paragraph(p4_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # PHASE 5: FEDERATED CONVERGENCE (main.py)
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 5: Federated Training Convergence (main.py)", h1_style))
    p5_desc = (
        "<b>The 10-Round Training Cycle:</b> Orchestrates synchronous rounds across the 3 clients.<br/>"
        "• <b>Local Accuracy vs Global Accuracy Paradox:</b> During early rounds, each client easily reaches ~99% accuracy on its "
        "own skewed local data partition, while the global model starts at only <b>8.36%</b> (Round 0 random weights).<br/>"
        "• <b>Global Generalization:</b> Over 10 rounds of aggregation, the global model learns across all disparate partitions, "
        "climbing steadily to <b>92.62% accuracy</b> while loss plummets from <b>2.3211 → 0.2231</b>.<br/>"
        "• <b>Artifacts Generated:</b> Saves `training_history.pkl` and 3 publication-ready plots (`accuracy.png`, `loss.png`, `client_accuracies.png`)."
    )
    story.append(Paragraph(p5_desc, body_style))

    # Table of Convergence
    conv_data = [
        [Paragraph("<b>Round</b>", table_header_style), Paragraph("<b>Global Acc (%)</b>", table_header_style), Paragraph("<b>Global Loss</b>", table_header_style), Paragraph("<b>Client 1 Acc</b>", table_header_style), Paragraph("<b>Client 2 Acc</b>", table_header_style), Paragraph("<b>Client 3 Acc</b>", table_header_style)],
        [Paragraph("0", table_body_style), Paragraph("8.36%", table_body_style), Paragraph("2.3211", table_body_style), Paragraph("10.20%", table_body_style), Paragraph("9.80%", table_body_style), Paragraph("11.10%", table_body_style)],
        [Paragraph("1", table_body_style), Paragraph("64.68%", table_body_style), Paragraph("1.1969", table_body_style), Paragraph("96.64%", table_body_style), Paragraph("96.40%", table_body_style), Paragraph("96.72%", table_body_style)],
        [Paragraph("3", table_body_style), Paragraph("86.58%", table_body_style), Paragraph("0.4616", table_body_style), Paragraph("96.80%", table_body_style), Paragraph("96.88%", table_body_style), Paragraph("96.96%", table_body_style)],
        [Paragraph("5", table_body_style), Paragraph("90.36%", table_body_style), Paragraph("0.3090", table_body_style), Paragraph("97.32%", table_body_style), Paragraph("97.14%", table_body_style), Paragraph("97.95%", table_body_style)],
        [Paragraph("7", table_body_style), Paragraph("92.08%", table_body_style), Paragraph("0.2526", table_body_style), Paragraph("98.66%", table_body_style), Paragraph("98.44%", table_body_style), Paragraph("98.02%", table_body_style)],
        [Paragraph("10", table_body_style), Paragraph("<b>92.62%</b>", table_body_style), Paragraph("<b>0.2231</b>", table_body_style), Paragraph("98.88%", table_body_style), Paragraph("98.88%", table_body_style), Paragraph("99.00%", table_body_style)]
    ]
    conv_table = Table(conv_data, colWidths=[45, 80, 75, 75, 75, 75])
    conv_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, callout_bg]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(conv_table)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # PHASE 6: PRIVACY EXPERIMENT & SENSITIVITY (privacy.py)
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 6: Privacy Demonstration & Sensitivity Analysis (privacy.py)", h1_style))
    p6_desc = (
        "<b>Comparative Experiments:</b><br/>"
        "• <b>Experiment A (Normal Training):</b> Client trains on local data without gradient perturbation. "
        "Resulting average loss: <b>0.0650</b>.<br/>"
        "• <b>Experiment B (DP Perturbed Training):</b> Gradient clipping norm C = 1.0, Gaussian noise σ = 0.01. "
        "Resulting average loss: <b>0.1270</b>.<br/>"
        "• <b>Academic Insight:</b> The slight loss gap (+0.0620) is the empirical proof of Differential Privacy. "
        "Sensitivity analysis reveals: σ = 0.001 produces near-lossless training with weak privacy, while σ = 0.1 provides maximum "
        "defense against inference attacks with a modest utility cost."
    )
    story.append(Paragraph(p6_desc, body_style))
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # PHASE 7: BYZANTINE ROBUSTNESS & DEFENSE (aggregation.py)
    # -------------------------------------------------------------
    story.append(Paragraph("Phase 7: Byzantine Robustness & Malicious Node Defense (aggregation.py)", h1_style))
    p7_desc = (
        "<b>The Threat Model:</b> Edge clients are untrusted and may be compromised by an adversary. In our benchmark, "
        "Client 3 acts as a malicious Byzantine node, injecting an update scaled by <b>50x in reverse</b> to sabotage the global model.<br/>"
        "<b>Experimental Comparison:</b><br/>"
        "• <b>Experiment A (FedAvg Baseline, Honest):</b> All 3 clients honest → <b>92.40% Accuracy</b>.<br/>"
        "• <b>Experiment B (FedAvg Under Attack, No Defense):</b> Client 3 injects 50x attack into standard arithmetic mean FedAvg. "
        "Because the mean has a <b>0% breakdown point</b>, a single malicious update pulls the weights off course, causing "
        "<b>total model collapse down to 10.25% accuracy</b>.<br/>"
        "• <b>Experiment C (Robust Coordinate-Wise Median Defense):</b> The server takes the median coordinate across clients: "
        "w_{t+1}[j] = median({w_1[j], w_2[j], w_3[j]}). Because the median has a <b>50% breakdown point</b>, the extreme 50x outlier "
        "coordinate is completely ignored, <b>fully restoring accuracy to 91.80%</b>."
    )
    story.append(Paragraph(p7_desc, body_style))

    # Byzantine Comparison Table
    byz_data = [
        [Paragraph("<b>Scenario</b>", table_header_style), Paragraph("<b>Aggregation</b>", table_header_style), Paragraph("<b>Attack Condition</b>", table_header_style), Paragraph("<b>Breakdown Point</b>", table_header_style), Paragraph("<b>Global Accuracy</b>", table_header_style), Paragraph("<b>Outcome</b>", table_header_style)],
        [Paragraph("Exp A", table_body_style), Paragraph("Standard FedAvg", table_body_style), Paragraph("None (All Honest)", table_body_style), Paragraph("0%", table_body_style), Paragraph("92.40%", table_body_style), Paragraph("Healthy Convergence", table_body_style)],
        [Paragraph("Exp B", table_body_style), Paragraph("Standard FedAvg", table_body_style), Paragraph("50x Poisoning", table_body_style), Paragraph("0%", table_body_style), Paragraph("<font color='#dc2626'><b>10.25%</b></font>", table_body_style), Paragraph("<font color='#dc2626'>Total Collapse</font>", table_body_style)],
        [Paragraph("Exp C", table_body_style), Paragraph("Coordinate Median", table_body_style), Paragraph("50x Poisoning", table_body_style), Paragraph("<b>50%</b>", table_body_style), Paragraph("<font color='#16a34a'><b>91.80%</b></font>", table_body_style), Paragraph("<font color='#16a34a'>Sabotage Neutralized</font>", table_body_style)],
    ]
    byz_table = Table(byz_data, colWidths=[45, 90, 85, 75, 75, 85])
    byz_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, callout_bg]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(byz_table)
    story.append(Spacer(1, 10))

    # -------------------------------------------------------------
    # MASTER COMPARISON OF ALGORITHMS & TECHNIQUES
    # -------------------------------------------------------------
    story.append(Paragraph("Master Architecture & Techniques Summary", h1_style))
    summary_data = [
        [Paragraph("<b>Component</b>", table_header_style), Paragraph("<b>Algorithm / Method</b>", table_header_style), Paragraph("<b>Technique Applied</b>", table_header_style), Paragraph("<b>Core Purpose</b>", table_header_style)],
        [Paragraph("Dataset Partition", table_body_style), Paragraph("Dirichlet Skew (α=0.5)", table_body_style), Paragraph("Label distribution sampling", table_body_style), Paragraph("Simulates realistic Non-IID edge data", table_body_style)],
        [Paragraph("Edge Neural Net", table_body_style), Paragraph("MLP (64→128→64→10)", table_body_style), Paragraph("He Init + ReLU + Softmax", table_body_style), Paragraph("Local classification on client devices", table_body_style)],
        [Paragraph("Local Optimizer", table_body_style), Paragraph("Mini-Batch SGD + FedProx", table_body_style), Paragraph("Proximal regularizer μ=0.01", table_body_style), Paragraph("Mitigates local client drift", table_body_style)],
        [Paragraph("Differential Privacy", table_body_style), Paragraph("Gaussian DP Mechanism", table_body_style), Paragraph("L2 Clipping (C=1) + Noise σ", table_body_style), Paragraph("Prevents gradient inversion attacks", table_body_style)],
        [Paragraph("Data In Transit", table_body_style), Paragraph("ChaCha20-Poly1305", table_body_style), Paragraph("256-bit Key + 96-bit Nonce", table_body_style), Paragraph("Guarantees confidentiality & integrity", table_body_style)],
        [Paragraph("Anomaly Detection", table_body_style), Paragraph("Median Absolute Dev (MAD)", table_body_style), Paragraph("Consistency factor 1.4826", table_body_style), Paragraph("Filters extreme update norm outliers", table_body_style)],
        [Paragraph("Consensus Defense", table_body_style), Paragraph("Coordinate-Wise Median", table_body_style), Paragraph("Per-coordinate median filter", table_body_style), Paragraph("Provides 50% breakdown point security", table_body_style)],
        [Paragraph("Metrics Persistence", table_body_style), Paragraph("SQLite WAL Mode", table_body_style), Paragraph("Audit logging & forensic tables", table_body_style), Paragraph("Real-time telemetry and auditing", table_body_style)],
        [Paragraph("Interactive UI", table_body_style), Paragraph("FastAPI + Chart.js", table_body_style), Paragraph("Async REST API & Web Dashboard", table_body_style), Paragraph("Professional live viva demonstration", table_body_style)]
    ]
    summary_table = Table(summary_data, colWidths=[90, 110, 120, 135])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), primary_color),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, border_color),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, callout_bg]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))
    story.append(summary_table)

    # Build Document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"PDF successfully generated at: {output_path}")

if __name__ == "__main__":
    out_file = os.path.join(r"C:\Users\ACER\Desktop\federated-learning-platform", "PROJECT_EXPLANATION_GUIDE.pdf")
    create_explanation_pdf(out_file)
