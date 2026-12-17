"""
Generates a publication-grade IEEE Architecture Diagram for the
Privacy-Preserving & Byzantine-Robust Federated Learning Platform.
Outputs:
  - outputs/ieee_architecture_diagram.png (300 DPI)
  - outputs/ieee_architecture_diagram.pdf (Vector PDF for LaTeX / IEEE)
  - outputs/ieee_architecture_diagram.svg (Vector SVG)
"""

import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, facecolor='#ffffff', edgecolor='#1e3a8a',
             lw=1.4, linestyle='-', radius=0.12, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder
    )
    ax.add_patch(box)
    return box


def draw_arrow(ax, start, end, color='#334155', lw=1.4, style='-|>',
               mutation_scale=12, linestyle='-', connectionstyle='arc3,rad=0.0', zorder=3):
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style,
        color=color,
        linewidth=lw,
        linestyle=linestyle,
        mutation_scale=mutation_scale,
        connectionstyle=connectionstyle,
        zorder=zorder
    )
    ax.add_patch(arrow)
    return arrow


def generate_ieee_diagram():
    os.makedirs("outputs", exist_ok=True)

    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

    fig, ax = plt.subplots(figsize=(14, 8.2), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#ffffff')
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis('off')

    # Colors (IEEE-friendly professional palette)
    NAVY = '#1e3a8a'
    BLUE = '#2563eb'
    LIGHT_BLUE = '#eff6ff'
    TEAL = '#0f766e'
    LIGHT_TEAL = '#f0fdfa'
    SLATE = '#334155'
    LIGHT_SLATE = '#f8fafc'
    BORDER_SLATE = '#94a3b8'
    CRIMSON = '#b91c1c'
    LIGHT_RED = '#fef2f2'
    AMBER = '#b45309'
    LIGHT_AMBER = '#fffbeb'
    PURPLE = '#6d28d9'
    LIGHT_PURPLE = '#f5f3ff'

    # ---------------------------------------------------------
    # Top Broadcast Loop (Global Model w_{t+1} -> Edge Clients)
    # ---------------------------------------------------------
    ax.plot([11.6, 2.5, 2.5], [7.82, 7.82, 7.42],
            color=BLUE, lw=1.6, linestyle='--', zorder=1)
    draw_arrow(ax, (2.5, 7.50), (2.5, 7.36), color=BLUE, lw=1.6)
    ax.text(6.05, 7.93,
            r"Global Model Broadcast: $w_{t+1} \rightarrow$ Edge Clients (Round $t+1$)",
            ha='center', va='center', fontsize=9.5, fontweight='bold', color=NAVY,
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#ffffff', edgecolor=BLUE, lw=0.9))

    # ---------------------------------------------------------
    # SECTION 1: DECENTRALIZED EDGE CLIENTS (x: 0.3 to 4.7)
    # ---------------------------------------------------------
    draw_box(ax, 0.3, 0.4, 4.4, 6.95, facecolor='#f8fafc', edgecolor=BORDER_SLATE,
             lw=1.2, linestyle='--', radius=0.15, zorder=1)
    ax.text(2.5, 7.12, "Decentralized Edge Clients (Local Premises)",
            ha='center', va='center', fontsize=10, fontweight='bold', color=SLATE)

    # Honest Client 1
    draw_box(ax, 0.5, 4.95, 4.0, 1.9, facecolor=LIGHT_BLUE, edgecolor=NAVY, lw=1.4, radius=0.1)
    ax.text(2.5, 6.62, "Honest Client 1 (Edge Node)",
            ha='center', va='center', fontsize=9.2, fontweight='bold', color=NAVY)
    ax.text(2.5, 6.28, r"Local Non-IID Data $(X_1, y_1)$ [Dirichlet $\alpha=0.5$]",
            ha='center', va='center', fontsize=8, color=SLATE)
    ax.text(2.5, 5.95, r"3-Layer MLP ($64 \rightarrow 128 \rightarrow 64 \rightarrow 10$, ReLU)",
            ha='center', va='center', fontsize=8, color=SLATE)
    ax.text(2.5, 5.62, r"Mini-Batch SGD + FedProx ($\mu=0.01$)",
            ha='center', va='center', fontsize=8, color=SLATE)
    draw_box(ax, 0.7, 5.08, 3.6, 0.36, facecolor=LIGHT_TEAL, edgecolor=TEAL, lw=1.0, radius=0.06, zorder=3)
    ax.text(2.5, 5.26, r"DP: L2 Clip ($C=1.0$) + Noise $\mathcal{N}(0, \sigma^2 I)$",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color=TEAL, zorder=4)

    # Honest Client 2..K-1
    draw_box(ax, 0.5, 2.75, 4.0, 1.9, facecolor=LIGHT_BLUE, edgecolor=NAVY, lw=1.4, radius=0.1)
    ax.text(2.5, 4.42, r"Honest Clients $2 \dots K-1$",
            ha='center', va='center', fontsize=9.2, fontweight='bold', color=NAVY)
    ax.text(2.5, 4.08, r"Local Non-IID Data $(X_k, y_k)$ [Raw Data Isolated]",
            ha='center', va='center', fontsize=8, color=SLATE)
    ax.text(2.5, 3.75, r"3-Layer MLP ($64 \rightarrow 128 \rightarrow 64 \rightarrow 10$, Softmax)",
            ha='center', va='center', fontsize=8, color=SLATE)
    ax.text(2.5, 3.42, r"Mini-Batch SGD + FedProx ($\mu=0.01$)",
            ha='center', va='center', fontsize=8, color=SLATE)
    draw_box(ax, 0.7, 2.88, 3.6, 0.36, facecolor=LIGHT_TEAL, edgecolor=TEAL, lw=1.0, radius=0.06, zorder=3)
    ax.text(2.5, 3.06, r"DP: L2 Clip ($C=1.0$) + Noise $\mathcal{N}(0, \sigma^2 I)$",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color=TEAL, zorder=4)

    # Byzantine / Malicious Client
    draw_box(ax, 0.5, 0.65, 4.0, 1.8, facecolor=LIGHT_RED, edgecolor=CRIMSON,
             lw=1.5, linestyle='--', radius=0.1)
    ax.text(2.5, 2.18, "Byzantine / Malicious Client",
            ha='center', va='center', fontsize=9.2, fontweight='bold', color=CRIMSON)
    ax.text(2.5, 1.80, "Compromised Edge Node (Adversary)",
            ha='center', va='center', fontsize=8, color=SLATE)
    ax.text(2.5, 1.44, r"Attack Vectors: $50\times$ Scaling, Sign-Flip, Noise",
            ha='center', va='center', fontsize=8, fontweight='bold', color=CRIMSON)
    ax.text(2.5, 1.05, r"Injects Poisoned Update $\tilde{w}_{\mathrm{mal}}$",
            ha='center', va='center', fontsize=8, color=SLATE)

    # ---------------------------------------------------------
    # SECTION 2: SECURE TRANSPORT LAYER (x: 5.2 to 7.2)
    # ---------------------------------------------------------
    draw_box(ax, 5.2, 2.3, 2.0, 3.5, facecolor=LIGHT_AMBER, edgecolor=AMBER, lw=1.5, radius=0.12)
    ax.text(6.2, 5.42, "Secure Transport", ha='center', va='center',
            fontsize=9.5, fontweight='bold', color=AMBER)
    ax.text(6.2, 5.10, "Channel", ha='center', va='center',
            fontsize=9.5, fontweight='bold', color=AMBER)

    draw_box(ax, 5.35, 3.35, 1.7, 1.45, facecolor='#ffffff', edgecolor=AMBER, lw=1.1, radius=0.08, zorder=3)
    ax.text(6.2, 4.52, "ChaCha20-Poly1305", ha='center', va='center',
            fontsize=8.3, fontweight='bold', color=SLATE, zorder=4)
    ax.text(6.2, 4.24, "AEAD Encryption", ha='center', va='center',
            fontsize=8.0, color=AMBER, fontweight='bold', zorder=4)
    ax.text(6.2, 3.92, "256-bit Symmetric Key", ha='center', va='center', fontsize=7.5, color=SLATE, zorder=4)
    ax.text(6.2, 3.68, "96-bit Random Nonce", ha='center', va='center', fontsize=7.5, color=SLATE, zorder=4)
    ax.text(6.2, 3.46, "128-bit Poly1305 Tag", ha='center', va='center', fontsize=7.5, color=SLATE, zorder=4)

    ax.text(6.2, 2.75, "Base64 Encrypted\nWeight Payloads", ha='center', va='center',
            fontsize=7.8, color=SLATE, style='italic')

    # Arrows: Clients -> Secure Transport
    draw_arrow(ax, (4.5, 5.90), (5.2, 4.45), color=NAVY, lw=1.4)
    draw_arrow(ax, (4.5, 3.70), (5.2, 4.05), color=NAVY, lw=1.4)
    draw_arrow(ax, (4.5, 1.55), (5.2, 3.55), color=CRIMSON, lw=1.4, linestyle='--')

    # ---------------------------------------------------------
    # SECTION 3: CENTRAL AGGREGATION SERVER (x: 7.7 to 11.4)
    # ---------------------------------------------------------
    draw_box(ax, 7.7, 0.4, 3.7, 6.95, facecolor='#f8fafc', edgecolor=NAVY, lw=1.6, radius=0.15, zorder=1)
    ax.text(9.55, 7.10, "Central Aggregation Server",
            ha='center', va='center', fontsize=10, fontweight='bold', color=NAVY)

    # Step 1: AEAD Decryption
    draw_box(ax, 7.9, 5.75, 3.3, 1.05, facecolor='#ffffff', edgecolor=AMBER, lw=1.3, radius=0.08, zorder=2)
    ax.text(9.55, 6.53, "1. AEAD Decryption & Verification",
            ha='center', va='center', fontsize=8.8, fontweight='bold', color=AMBER)
    ax.text(9.55, 6.22, "Verify 128-bit Poly1305 MAC Tag",
            ha='center', va='center', fontsize=7.8, color=SLATE)
    ax.text(9.55, 5.94, "Reject Tampered / Corrupted Packets",
            ha='center', va='center', fontsize=7.8, color=CRIMSON)

    # Step 2: MAD Anomaly Detection
    draw_box(ax, 7.9, 4.10, 3.3, 1.30, facecolor=LIGHT_RED, edgecolor=CRIMSON, lw=1.3, radius=0.08, zorder=2)
    ax.text(9.55, 5.14, "2. MAD Anomaly Detection Filter",
            ha='center', va='center', fontsize=8.8, fontweight='bold', color=CRIMSON)
    ax.text(9.55, 4.82, r"$\mathrm{MAD} = 1.4826 \cdot \mathrm{median}(|x_i - \tilde{x}|)$",
            ha='center', va='center', fontsize=8.0, color=SLATE)
    ax.text(9.55, 4.49, r"Flag & Quarantine Norm Outliers ($> 3\sigma$)",
            ha='center', va='center', fontsize=7.8, color=SLATE)
    ax.text(9.55, 4.24, "Blocks Malicious Client Updates",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color=CRIMSON)

    # Step 3: Byzantine-Robust Aggregation
    draw_box(ax, 7.9, 2.35, 3.3, 1.35, facecolor=LIGHT_BLUE, edgecolor=BLUE, lw=1.4, radius=0.08, zorder=2)
    ax.text(9.55, 3.44, "3. Byzantine-Robust Aggregation",
            ha='center', va='center', fontsize=8.8, fontweight='bold', color=NAVY)
    ax.text(9.55, 3.12, "Coordinate-Wise Median Consensus",
            ha='center', va='center', fontsize=8.2, fontweight='bold', color=BLUE)
    ax.text(9.55, 2.80, r"$w_{t+1}[j] = \mathrm{median}(\{w_1[j], \dots, w_K[j]\})$",
            ha='center', va='center', fontsize=8.0, color=SLATE)
    ax.text(9.55, 2.50, "50% Breakdown Point Immunity",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color=TEAL)

    # Step 4: Momentum & Global Model
    draw_box(ax, 7.9, 0.70, 3.3, 1.25, facecolor=LIGHT_TEAL, edgecolor=TEAL, lw=1.4, radius=0.08, zorder=2)
    ax.text(9.55, 1.68, "4. Variance Reduction & Global Model",
            ha='center', va='center', fontsize=8.8, fontweight='bold', color=TEAL)
    ax.text(9.55, 1.36, r"Momentum Buffer ($\beta = 0.9$)",
            ha='center', va='center', fontsize=8.0, color=SLATE)
    ax.text(9.55, 1.02, r"Updated Global Weights $w_{t+1}$",
            ha='center', va='center', fontsize=8.4, fontweight='bold', color=NAVY)

    # Arrow: Transport -> Server Step 1
    draw_arrow(ax, (7.2, 4.45), (7.9, 6.25), color=SLATE, lw=1.5)

    # Internal Server Vertical Arrows
    draw_arrow(ax, (9.55, 5.75), (9.55, 5.40), color=SLATE, lw=1.4)
    draw_arrow(ax, (9.55, 4.10), (9.55, 3.70), color=SLATE, lw=1.4)
    draw_arrow(ax, (9.55, 2.35), (9.55, 1.95), color=SLATE, lw=1.4)

    # Broadcast return connection from Step 4 to top loop (right side of server box)
    ax.plot([11.2, 11.6, 11.6, 9.6], [1.32, 1.32, 7.82, 7.82],
            color=BLUE, lw=1.6, linestyle='--', zorder=1)

    # ---------------------------------------------------------
    # SECTION 4: PERSISTENCE & MONITORING (x: 11.9 to 13.8)
    # ---------------------------------------------------------
    draw_box(ax, 11.9, 4.25, 1.9, 2.35, facecolor=LIGHT_PURPLE, edgecolor=PURPLE, lw=1.4, radius=0.1)
    ax.text(12.85, 6.32, "Audit & Persistence", ha='center', va='center',
            fontsize=9.0, fontweight='bold', color=PURPLE)
    ax.text(12.85, 5.95, "SQLite WAL DB", ha='center', va='center',
            fontsize=8.3, fontweight='bold', color=SLATE)
    ax.text(12.85, 5.55, "• Round Metrics", ha='center', va='center', fontsize=7.6, color=SLATE)
    ax.text(12.85, 5.25, "• Client Norm Logs", ha='center', va='center', fontsize=7.6, color=SLATE)
    ax.text(12.85, 4.95, "• Byzantine Alerts", ha='center', va='center', fontsize=7.6, color=CRIMSON)
    ax.text(12.85, 4.55, "training_history.pkl", ha='center', va='center', fontsize=7.4, color=SLATE, style='italic')

    draw_box(ax, 11.9, 1.25, 1.9, 2.35, facecolor=LIGHT_SLATE, edgecolor=SLATE, lw=1.4, radius=0.1)
    ax.text(12.85, 3.32, "Web Dashboard", ha='center', va='center',
            fontsize=9.0, fontweight='bold', color=NAVY)
    ax.text(12.85, 2.95, "FastAPI + Chart.js", ha='center', va='center',
            fontsize=8.2, fontweight='bold', color=BLUE)
    ax.text(12.85, 2.55, "• Convergence Plots", ha='center', va='center', fontsize=7.6, color=SLATE)
    ax.text(12.85, 2.25, "• DP Noise Sliders", ha='center', va='center', fontsize=7.6, color=SLATE)
    ax.text(12.85, 1.95, "• Attack Benchmarks", ha='center', va='center', fontsize=7.6, color=SLATE)
    ax.text(12.85, 1.55, "REST API (:8000)", ha='center', va='center', fontsize=7.4, color=SLATE, style='italic')

    # Arrows: Server -> Persistence & Dashboard
    draw_arrow(ax, (11.2, 4.75), (11.9, 5.40), color=PURPLE, lw=1.3)
    draw_arrow(ax, (12.85, 4.25), (12.85, 3.60), color=SLATE, lw=1.3)

    # Save outputs in 3 formats
    png_path = os.path.join("outputs", "ieee_architecture_diagram.png")
    pdf_path = os.path.join("outputs", "ieee_architecture_diagram.pdf")
    svg_path = os.path.join("outputs", "ieee_architecture_diagram.svg")

    plt.tight_layout(pad=0.3)
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='#ffffff')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='#ffffff')
    plt.savefig(svg_path, bbox_inches='tight', facecolor='#ffffff')
    plt.close()

    print(f"[OK] Saved PNG (300 DPI): {png_path}")
    print(f"[OK] Saved Vector PDF:    {pdf_path}")
    print(f"[OK] Saved Vector SVG:    {svg_path}")


if __name__ == "__main__":
    generate_ieee_diagram()
