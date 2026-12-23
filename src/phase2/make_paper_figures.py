"""Generate 4 publication-quality figures (PNG 300 DPI + PDF) for manuscript_v3."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "figure.dpi": 300,
})

OUT_DIR = Path("runs/paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_csv_dict(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_fig1():
    """Figure 1: Pipeline overview of Retrospective Value Cache Editing & Subspace Decomposition."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-0.35, 4.15)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fa", ec="#2b5c8f", lw=1.4, fontsize=8.8, bold=False):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.08",
                                   facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold" if bold else "normal", color="#1a1a1a")

    def arrow(x1, y1, x2, y2, label="", color="#333333", rad=0.0, ly=0.14):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                                    color=color, lw=1.4, connectionstyle=f"arc3,rad={rad}"))
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2 + ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=8.2, color=color, fontweight="bold")

    # Top row: main pipeline
    box(0.2, 2.65, 1.85, 1.15, "1. Cached Prefix\nPassage P + Evidence E\n(Frozen KV cache $V_0$)", fc="#f2f4f8", ec="#4a5568")
    box(2.50, 2.65, 1.85, 1.15, "2. Self-Memo M\nGreedy CoT summary\nof resolved bindings", fc="#fff7e6", ec="#c05621")
    box(4.80, 2.65, 2.35, 1.15, "3. Two-Branch Replay\nReplay P (M visible vs. masked)\n$\\Delta V = V_{\\mathrm{vis}} - V_{\\mathrm{blk}}$\n(7.5 ms extract, excl. memo gen)", fc="#e6fffa", ec="#2c7a7b", fontsize=8.4)
    box(7.60, 2.65, 2.68, 1.15, "4. Sparse In-Place Writeback\nL16 H0 + L17 H3, clause-final last2\n$V' = V_0 + \\beta\\Delta V$ (4.0 KiB)\nDiscard M (0 KiB extra KV)", fc="#ebf8ff", ec="#2b6cb0", bold=True, fontsize=8.4)

    arrow(2.05, 3.22, 2.50, 3.22)
    arrow(4.35, 3.22, 4.80, 3.22)
    arrow(7.15, 3.22, 7.60, 3.22)

    # Feedback arrow from step 4 back to step 1's P cache
    arrow(8.94, 2.65, 1.12, 2.65,
          label="Retrospective writeback into P's Value cache (weights frozen; M discarded before Q)",
          color="#2b6cb0", rad=-0.16, ly=-0.15)

    # Bottom row: Intra-head orthogonal subspace dissociation inside L16 H0
    ax.plot([0.2, 10.28], [1.88, 1.88], color="#cbd5e0", ls="--", lw=1.0)
    ax.text(5.24, 1.66, "Intra-Head Orthogonal Decomposition inside Single 128-dim KV Head (L16 H0)",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#2d3748")

    box(0.35, 0.45, 2.25, 0.95, "Dev-Set SVD Basis $U$\n($r=16$, uncentered, 8 dev w)\n$D = D_\\parallel + D_\\perp$", fc="#f7fafc", ec="#4a5568")
    box(3.35, 0.45, 3.05, 0.95, "Parallel Subspace $D_\\parallel = UU^\\top D$\nSelective for Candidate Salience (SAL)\nDistractor Elimination (dist +138)", fc="#fefcbf", ec="#b7791f")
    box(7.10, 0.45, 3.15, 0.95, "Orthogonal Complement $D_\\perp = (I-UU^\\top)D$\nSelective for Queryable Binding (EIM REL)\nFoil Discrimination (foil +44)", fc="#e9d8fd", ec="#6b46c1")

    arrow(2.60, 0.92, 3.35, 0.92, color="#b7791f")
    # Clean elbow connector below the middle box so nothing clips!
    ax.plot([1.48, 1.48, 8.68, 8.68], [0.45, 0.05, 0.05, 0.37], color="#6b46c1", lw=1.4)
    ax.annotate("", xy=(8.68, 0.45), xytext=(8.68, 0.30),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color="#6b46c1", lw=1.4))

    fig.tight_layout(pad=0.25)
    fig.savefig(OUT_DIR / "fig1_overview.png", dpi=300)
    fig.savefig(OUT_DIR / "fig1_overview.pdf")
    plt.close(fig)


def make_fig2():
    """Figure 2: (a) 16-head scan in Qwen L16..19 vs Llama L12..15 max; (b) 200-world Sufficiency, Knockout & Position Localization."""
    h16 = read_csv_dict(Path("runs/phase4d_qwen_hub200/phase4d_16heads.csv"))
    p4e = {(r["mask"], r["arm"]): r for r in read_csv_dict(Path("runs/phase4e_head_dissection/phase4e_qwen_200w_summary.csv"))}
    p4s = {r["arm"]: r for r in read_csv_dict(Path("runs/phase4e_head_dissection/phase4e_supplement_summary.csv"))}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.05, 1.25]})

    labels = [f"L{r['layer']} H{r['kv_head']}" for r in h16]
    vals = [float(r["acc_delta"]) * 100.0 for r in h16]
    colors = ["#1f77b4" if l == "L16 H0" else ("#ff7f0e" if l == "L17 H3" else "#a0aec0") for l in labels]
    x = np.arange(len(labels))
    ax1.bar(x, vals, color=colors, edgecolor="#2d3748", linewidth=0.6)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.axhline(1.17, color="#c53030", ls="--", lw=1.1, label="Llama-3.1-8B L12..15 max (L13 H3: +1.17pt, NS)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
    ax1.set_ylabel("Accuracy Gain vs. BASE (pt)")
    ax1.set_title("(a) Individual KV-Head Scan (Qwen L16..19)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.set_ylim(-1.2, 8.6)
    ax1.annotate("L16 H0\n(+7.23pt)", xy=(0, 7.23), xytext=(2.2, 7.2),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.0), fontsize=8.5, fontweight="bold", color="#1f77b4")

    arms_b = [
        ("L16..19 Full\n(16 heads)", p4e[("M_off", "L16_19_full_1.36")], "#4a5568"),
        ("Minus L16 H0\n(15 heads)", p4e[("M_off", "L16_19_minus_L16H0")], "#a0aec0"),
        ("Minus 2 Heads\n(14 heads)", p4e[("M_off", "L16_19_minus_2heads")], "#cbd5e0"),
        ("L16 H0 Random\n(matched L2)", p4e[("M_off", "L16_H0_random_1.36")], "#e2e8f0"),
        ("L16 H0 Alone\n(1 head, β=1.36)", p4e[("M_off", "L16_H0_raw_1.36")], "#2b6cb0"),
        ("2 Heads\n(β=2.0, 14.1 KiB)", p4e[("M_off", "two_heads_raw_2.00")], "#1a365d"),
        ("2 Heads × last2\n(β=2.0, 4.0 KiB)", p4s["two_heads_last2_2.00"], "#2c7a7b"),
        ("2 Heads × last1\n(β=2.0, 2.0 KiB)", p4s["two_heads_last1_2.00"], "#38b2ac"),
    ]
    y = np.arange(len(arms_b))[::-1]
    means = [float(r["acc_delta"]) * 100.0 for _, r, _ in arms_b]
    lo = [means[i] - float(arms_b[i][1]["acc_ci95_lo"]) * 100.0 for i in range(len(arms_b))]
    hi = [float(arms_b[i][1]["acc_ci95_hi"]) * 100.0 - means[i] for i in range(len(arms_b))]
    cols_b = [c for _, _, c in arms_b]

    ax2.barh(y, means, xerr=[lo, hi], color=cols_b, edgecolor="#2d3748", linewidth=0.6, capsize=3, height=0.68)
    ax2.axvline(0, color="#333333", lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([a for a, _, _ in arms_b], fontsize=8.5)
    ax2.set_xlabel("M_off Accuracy Gain vs. BASE (pt, 95% CI, N=200 worlds)")
    ax2.set_title("(b) Sufficiency, Knockout & Sparse Localization")
    ax2.set_xlim(-1.5, 11.8)
    for yi, m, h in zip(y, means, hi):
        ax2.text(m + h + 0.18, yi, f"{m:+.2f}pt", va="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_localization.png", dpi=300)
    fig.savefig(OUT_DIR / "fig2_localization.pdf")
    plt.close(fig)


def make_fig3():
    """Figure 3: (a1-a3) Native-unit Intra-Head Double Dissociation inside L16 H0; (b) Accuracy-Memory Trade-off."""
    p4e = {(r["mask"], r["arm"]): r for r in read_csv_dict(Path("runs/phase4e_head_dissection/phase4e_qwen_200w_summary.csv"))}
    p4s = {r["arm"]: r for r in read_csv_dict(Path("runs/phase4e_head_dissection/phase4e_supplement_summary.csv"))}

    fig = plt.figure(figsize=(12.2, 4.3))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[0.85, 0.55, 0.55, 1.55], wspace=0.42)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[0, 3])

    par_m = p4e[("M_off", "L16_H0_par_1.36")]
    svd_m = p4e[("M_off", "L16_H0_svd16_b2")]
    par_e = p4e[("EIM_off", "L16_H0_par_1.36")]
    svd_e = p4e[("EIM_off", "L16_H0_svd16_b2")]
    c_par, c_svd = "#dd6b20", "#6b46c1"

    # (a1) Net accuracy transitions (raw counts out of 3,200)
    x1 = np.arange(2)
    w = 0.35
    ax1.bar(x1 - w / 2, [float(par_m["net_dist"]), float(par_m["net_foil"])], width=w,
            label=r"$D_\parallel$ (par_1.36)", color=c_par, edgecolor="#2d3748", lw=0.6)
    ax1.bar(x1 + w / 2, [float(svd_m["net_dist"]), float(svd_m["net_foil"])], width=w,
            label=r"$D_\perp$ (svd16_b2)", color=c_svd, edgecolor="#2d3748", lw=0.6)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["dist→gold", "foil→gold"], fontsize=8.5)
    ax1.set_ylabel("Net Count (/3,200)")
    ax1.set_title("(a1) Transitions\n(L16 H0)")
    ax1.legend(loc="upper right", fontsize=7.5)
    ax1.set_ylim(-60, 165)

    # (a2) Salience shift (SAL, native logits)
    ax2.bar([0, 1], [float(par_m["sal_shift"]), float(svd_m["sal_shift"])], width=0.55,
            color=[c_par, c_svd], edgecolor="#2d3748", lw=0.6)
    ax2.axhline(0, color="#333333", lw=0.8)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([r"$D_\parallel$", r"$D_\perp$"], fontsize=9)
    ax2.set_ylabel("SAL (logits)")
    ax2.set_title("(a2) Salience\n(M_off)")
    ax2.set_ylim(-0.8, 1.75)

    # (a3) EIM_off Relational Binding (REL, native logits)
    ax3.bar([0, 1], [float(par_e["rel_mean"]), float(svd_e["rel_mean"])], width=0.55,
            color=[c_par, c_svd], edgecolor="#2d3748", lw=0.6)
    ax3.axhline(0, color="#333333", lw=0.8)
    ax3.set_xticks([0, 1])
    ax3.set_xticklabels([r"$D_\parallel$", r"$D_\perp$"], fontsize=9)
    ax3.set_ylabel("REL (logits)")
    ax3.set_title("(a3) Binding\n(EIM_off)")
    ax3.set_ylim(-0.01, 0.06)

    # (b) Accuracy-Memory Trade-off (log x-axis with explicit 0 KiB placement)
    pts = [
        ("L16 H0 × last2 (2 KiB edit)", 0.0, float(p4e[("M_off", "L16_H0_pos_last2")]["acc_delta"]) * 100, "#38b2ac", "o", (4.5, 3.6)),
        ("L16..19 Full (112.8 KiB edit)", 0.0, float(p4e[("M_off", "L16_19_full_1.36")]["acc_delta"]) * 100, "#4a5568", "s", (4.5, 6.2)),
        ("2h × last2 β=2 (4 KiB edit)", 0.0, float(p4s["two_heads_last2_2.00"]["acc_delta"]) * 100, "#2c7a7b", "D", (4.5, 9.2)),
        ("2h × item_tail β=2 (14.1 KiB edit)", 0.0, float(p4e[("M_off", "two_heads_raw_2.00")]["acc_delta"]) * 100, "#1a365d", "*", (4.5, 12.2)),
        ("M_on (+955 KiB KV)", float(p4s["M_on"]["extra_kv_kb"]), float(p4s["M_on"]["acc_delta"]) * 100, "#c05621", "^", (18.0, 14.8)),
        ("Plain Replay (+2,511 KiB KV)", float(p4s["Plain_Replay_noM"]["extra_kv_kb"]), float(p4s["Plain_Replay_noM"]["acc_delta"]) * 100, "#975a16", "P", (22.0, 10.6)),
    ]
    for lbl, kv, gain, col, mk, (tx, ty) in pts:
        xp = 1.0 if kv == 0 else kv + 1.0
        sz = 130 if mk == "*" else 75
        ax4.scatter([xp], [gain], color=col, marker=mk, s=sz, edgecolor="#1a202c", zorder=5)
        ax4.annotate(f"{lbl}: {gain:+.2f}pt", xy=(xp, gain), xytext=(tx, ty),
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.75),
                     fontsize=7.6, color=col, fontweight="bold", va="center")

    ax4.set_xscale("log")
    ax4.set_xticks([1, 10, 100, 1000, 3000])
    ax4.set_xticklabels(["0 KiB\n(Zero Extra*)", "10", "100", "1,000", "3,000"], fontsize=8.5)
    ax4.set_xlabel("Extra Retained KV Cache (KiB, log; *0 at x=1)")
    ax4.set_ylabel("M_off Accuracy Gain vs. BASE (pt)")
    ax4.set_title("(b) Accuracy–Memory Trade-off (200 worlds)")
    ax4.set_xlim(0.7, 5500)
    ax4.set_ylim(2.5, 18.2)
    ax4.grid(True, which="major", ls=":", alpha=0.45)

    fig.subplots_adjust(left=0.06, right=0.97, top=0.85, bottom=0.17)
    fig.savefig(OUT_DIR / "fig3_dissociation_pareto.png", dpi=300)
    fig.savefig(OUT_DIR / "fig3_dissociation_pareto.pdf")
    plt.close(fig)


def make_fig4():
    """Figure 4: (a) 200-World Natural Prose; (b) 3-Step Iterative Revision; (c) Closed-Loop Mixed Revision by Type."""
    p5a_cat = read_csv_dict(Path("runs/phase5/phase5a_confirm200/phase5a_by_category.csv"))
    p5a_sum = {r["arm"]: r for r in read_csv_dict(Path("runs/phase5/phase5a_confirm200/phase5a_summary.csv"))}
    p5b = {(int(r["step"]), r["arm"]): r for r in read_csv_dict(Path("runs/phase5/phase5b_iterative/phase5b_summary.csv"))}
    p5c_rt = {(r["rev_type"], r["arm"]): float(r["acc_delta"]) * 100.0
              for r in read_csv_dict(Path("runs/phase5/phase5c_closedloop/phase5c_partA_by_revtype.csv"))}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.1), gridspec_kw={"width_ratios": [1.15, 1.05, 1.0]})

    # Panel A: Natural Prose 200w
    cats = ["Cat1_Mystery", "Cat2_Meeting", "Cat3_Foreshadow", "Cat4_Coref", "Overall (200w)"]
    cat_labels = ["Mystery\n(50w)", "Meeting\n(50w)", "Foreshadow\n(50w)", "Coref\n(50w)", "Overall\n(200w)"]
    cat_map = {(r["category"], r["arm"]): float(r["acc_delta"]) * 100.0 for r in p5a_cat}

    def get_series(arm):
        return [cat_map[(c, arm)] for c in cats[:-1]] + [float(p5a_sum[arm]["acc_delta"]) * 100.0]

    x = np.arange(len(cats))
    w = 0.26
    ax1.bar(x - w, get_series("M_on"), width=w, label="M_on (+2,060 KiB KV)", color="#e53e3e", edgecolor="#2d3748", lw=0.6)
    ax1.bar(x, get_series("VEdit_2h_all_2.00"), width=w, label="VEdit 2h full (86 KiB, 0 KV)", color="#2b6cb0", edgecolor="#2d3748", lw=0.6)
    ax1.bar(x + w, get_series("VEdit_2h_sent_last2_2.00"), width=w, label="VEdit 2h sent_last2 (6 KiB, 0 KV)", color="#38b2ac", edgecolor="#2d3748", lw=0.6)
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels, fontsize=8)
    ax1.set_ylabel("Accuracy Delta vs. BASE (pt)")
    ax1.set_title("(a) Natural Prose (200w, Fixed 2 Heads)")
    ax1.legend(loc="lower right", fontsize=7.3)
    ax1.set_ylim(-9.2, 6.2)

    # Panel B: 3-Step Iterative Revision & Contamination
    steps = [1, 2, 3]
    series = [
        ("Iter_Overwrite (4 KiB, 0 KV)", "Iter_Overwrite", "#2b6cb0", "o", "-"),
        ("Iter_Cumulative (0 KV)", "Iter_Cumulative", "#319795", "s", "--"),
        ("Context_Append (+0.9–2.8 MiB)", "Context_Append", "#dd6b20", "^", "-."),
        ("ContamAll_Overwrite (wrong)", "ContamAll_Overwrite", "#9b2c2c", "v", ":"),
        ("ContamAll_Cumulative (wrong)", "ContamAll_Cumulative", "#e53e3e", "X", "-"),
    ]
    for lbl, arm, col, mk, ls in series:
        ys = [float(p5b[(s, arm)]["acc_delta"]) * 100.0 for s in steps]
        ax2.plot(steps, ys, label=lbl, color=col, marker=mk, linestyle=ls, lw=1.7, markersize=6)
    ax2.axhline(0, color="#333333", lw=0.8)
    ax2.set_xticks(steps)
    ax2.set_xticklabels(["Step 1\n(Init Fix)", "Step 2\n(Re-Corr)", "Step 3\n(3rd Rev)"], fontsize=8)
    ax2.set_ylabel("Accuracy Delta vs. BASE (pt)")
    ax2.set_title("(b) 3-Step Revision & Contamination")
    ax2.legend(loc="lower left", fontsize=7.0)
    ax2.set_ylim(-14.2, 8.2)
    ax2.grid(True, ls=":", alpha=0.4)

    # Panel C: Closed-Loop Mixed Revision by Type (Flip / Partial / NoChange)
    rtypes = ["Flip", "Partial", "NoChange"]
    rt_labels = ["Flip\n(22w)", "Partial\n(21w)", "NoChange\n(21w)"]
    xc = np.arange(len(rtypes))
    wc = 0.20
    c_arms = [
        ("Context_Append", "#dd6b20", "Context_Append"),
        ("Context_Replace", "#718096", "Context_Replace"),
        ("Iter_Overwrite_ClosedLoop", "#2b6cb0", "Iter_Overwrite (CL)"),
        ("Iter_Cumulative_ClosedLoop", "#319795", "Iter_Cumulative (CL)"),
    ]
    for idx_a, (arm, col, lbl) in enumerate(c_arms):
        offs = (idx_a - 1.5) * wc
        ys = [p5c_rt[(rt, arm)] for rt in rtypes]
        ax3.bar(xc + offs, ys, width=wc, label=lbl, color=col, edgecolor="#2d3748", lw=0.5)
    ax3.axhline(0, color="#333333", lw=0.8)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(rt_labels, fontsize=8.5)
    ax3.set_ylabel("Accuracy Delta vs. BASE (pt)")
    ax3.set_title("(c) Closed-Loop Mixed Revision")
    ax3.legend(loc="lower right", fontsize=7.1)
    ax3.set_ylim(-12.5, 6.2)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_prose_iterative.png", dpi=300)
    fig.savefig(OUT_DIR / "fig4_prose_iterative.pdf")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated 4 upgraded figures in", OUT_DIR)
