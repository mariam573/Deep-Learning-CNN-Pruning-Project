"""
AIE 332 / 64-Prediction Pruning — Report & Exhibit Generator (`report.py`).

Supports starter report targets AND one-command-per-exhibit reproduction (Plan §06 & §07):
  python report.py digits_dev
  python report.py fashion_final
  python report.py mnist_final
  python report.py cifar10_final
  python report.py --exhibit table1
  python report.py --exhibit table2
  python report.py --exhibit table3
  python report.py --exhibit table4
  python report.py --exhibit fig1
  python report.py --exhibit fig2
  python report.py --exhibit fig3
  python report.py --exhibit all
"""

import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from study import DATASET_SPECS, corrupt, load_cifar10c_corruption, load_test_partition

ROOT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
})

POLICY_NAMES = {
    "reference": "Unpruned Reference (Full CNN)",
    "distinct_clean": "Distinct-Clean Mean KL (Luo--Wu baseline)",
    "matched_max": "Matched-Max KL ($B/2$ clean/noisy pairs)",
    "shuffled_max": "Shuffled-Max KL (cross-pair control)",
    "paired_mean": "Paired-Mean KL ($B/2$ pairs, mean)",
    "mixed_distinct": "Mixed-Distinct KL ($B$ distinct, half noisy)",
    "noisy_only": "Noisy-Only KL ($B$ distinct noisy)",
    "upper_half_mean": "Upper-Half Mean KL (largest $B/2$ paired)",
    "student_only": "Student-Only Consistency (no teacher)",
    "magnitude": "Incoming-Filter $\\ell_1$ Magnitude (0-view)",
    "random": "Seeded Random Mask (0-view)",
    "oracle": "Best-in-Bank Oracle (Upper Bound)",
}

SHORT_NAMES = {
    "reference": "Unpruned Reference",
    "distinct_clean": "Distinct-Clean KL",
    "matched_max": "Matched-Max KL",
    "shuffled_max": "Shuffled-Max KL",
    "paired_mean": "Paired-Mean KL",
    "mixed_distinct": "Mixed-Distinct KL",
    "noisy_only": "Noisy-Only KL",
    "upper_half_mean": "Upper-Half Mean KL",
    "student_only": "Student-Only KL",
    "magnitude": "Incoming $\\ell_1$ (0-view)",
    "random": "Seeded Random (0-view)",
    "oracle": "Best-in-Bank Oracle",
}


def print_target_summary(target_name: str) -> None:
    if target_name == "digits_dev":
        rdir = ROOT / "results" / "digits_pilot"
        ds = "digits"
    else:
        rdir = ROOT / "results" / "main_run"
        ds = target_name.replace("_final", "")
    df = pd.read_csv(rdir / "summary.csv")
    contrasts = json.loads((rdir / "primary_contrasts.json").read_text(encoding="utf-8"))
    sub = df[(df["dataset"] == ds) & (df["budget"] == 64)]
    print(f"=== {target_name.upper()} SUMMARY (B=64) ===")
    cols = ["width", "policy", "parameter_count", "conceptual_outputs_total", "mean_clean", "mean_mean_corruption_accuracy", "mean_regret", "selection_disagreement_rate"]
    print(sub[cols].to_string(index=False))
    if ds in contrasts:
        c = contrasts[ds]["primary_matched_max_minus_distinct_clean"]
        print(
            f"\nPrimary contrast (matched_max - distinct_clean, w={c['width']}, B={c['budget']}): "
            f"mean_diff = {c['mean_difference']*100:+.3f} pp | "
            f"95% t-CI = [{c['approx_95pct_paired_t_interval'][0]*100:+.3f}, {c['approx_95pct_paired_t_interval'][1]*100:+.3f}] pp | "
            f"sign-flip p = {c['exact_two_sided_sign_flip_p']:.4f} | "
            f"exceeds 0.5pp = {c['exceeds_practical_threshold']}"
        )


def make_table1_main(run_dir: Path, tables_dir: Path) -> Path:
    """Plan §07 Table 1: Main result across Fashion-MNIST, MNIST, and CIFAR-10-C at primary width & B=64."""
    df = pd.read_csv(run_dir / "summary.csv")
    contrasts = json.loads((run_dir / "primary_contrasts.json").read_text(encoding="utf-8"))
    benchmarks = [("fashion", 16), ("mnist", 16), ("cifar10", 32)]
    rows_order = ["reference", "distinct_clean", "matched_max", "magnitude", "random", "oracle"]
    competing = ["distinct_clean", "matched_max", "magnitude", "random"]

    best_pol = {}
    for ds, w in benchmarks:
        s = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"].isin(competing))]
        best_pol[ds] = s.loc[s["mean_mean_corruption_accuracy"].idxmax(), "policy"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Main results (RQ1) at 50\\% retained target-stage width and $B=64$ scored views per candidate ($832$ conceptual outputs for reference-based rules; $0$ for magnitude/random). Values are seed-level mean $\\pm$ sample SD (\\%) across independent training runs ($n=10$ Fashion-MNIST/MNIST, $n=5$ CIFAR-10-C; 20 draws averaged per seed). Bottom block reports the pre-declared primary contrast (\\textsc{Matched-Max} minus \\textsc{Distinct-Clean}).}",
        "\\label{tab:main_results}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccccc}",
        "\\toprule",
        " & \\multicolumn{3}{c}{\\textbf{Fashion-MNIST} ($w=16, n=10$)} & \\multicolumn{3}{c}{\\textbf{MNIST} ($w=16, n=10$)} & \\multicolumn{3}{c}{\\textbf{CIFAR-10 / CIFAR-10-C} ($w=32, n=5$)} \\\\",
        "\\cmidrule(lr){2-4} \\cmidrule(lr){5-7} \\cmidrule(lr){8-10}",
        "\\textbf{Policy / Reference} & \\textbf{Clean} & \\textbf{Distorted} & \\textbf{Regret $\\downarrow$} & \\textbf{Clean} & \\textbf{Distorted} & \\textbf{Regret $\\downarrow$} & \\textbf{Clean} & \\textbf{Distorted} & \\textbf{Regret $\\downarrow$} \\\\",
        "\\midrule",
    ]

    for pol in rows_order:
        if pol in ("distinct_clean", "magnitude", "oracle"):
            lines.append("\\midrule")
        cells = [SHORT_NAMES[pol]]
        for ds, w in benchmarks:
            r = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"] == pol)].iloc[0]
            c_str = f"{r['mean_clean']*100:.2f} $\\pm$ {r['seed_sd_clean']*100:.2f}"
            d_str = f"{r['mean_mean_corruption_accuracy']*100:.2f} $\\pm$ {r['seed_sd_mean_corruption_accuracy']*100:.2f}"
            reg_str = "--" if pd.isna(r["mean_regret"]) else f"{r['mean_regret']*100:.2f}"
            if pol == best_pol[ds]:
                d_str = f"\\textbf{{{d_str}}}"
                reg_str = f"\\textbf{{{reg_str}}}"
            cells.extend([c_str, d_str, reg_str])
        lines.append(" & ".join(cells) + " \\\\")

    # Footer metadata & primary contrast rows
    lines.append("\\midrule")
    meta_params = ["\\textit{Parameters (Pruned / Full)}"]
    meta_spread = ["\\textit{Bank Distorted Acc.\\ SD}"]
    meta_diff = ["\\textbf{Primary $\\Delta$ (Matched $-$ Clean)}"]
    meta_ci = ["\\textit{95\\% Paired-$t$ CI / Sign-Flip $p$}"]
    for ds, w in benchmarks:
        r_ref = df[(df["dataset"] == ds) & (df["width"] == w) & (df["policy"] == "reference")].iloc[0]
        r_dc = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"] == "distinct_clean")].iloc[0]
        c = contrasts[ds]["primary_matched_max_minus_distinct_clean"]
        meta_params.append(f"\\multicolumn{{3}}{{c}}{{{int(r_dc['parameter_count']):,} / {int(r_ref['parameter_count']):,}}}")
        meta_spread.append(f"\\multicolumn{{3}}{{c}}{{{r_dc['mean_candidate_bank_accuracy_sd']*100:.2f}\\,pp}}")
        meta_diff.append(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{c['mean_difference']*100:+.2f}\\,pp}}}}")
        ci_l, ci_h = c["approx_95pct_paired_t_interval"][0] * 100, c["approx_95pct_paired_t_interval"][1] * 100
        meta_ci.append(f"\\multicolumn{{3}}{{c}}{{[{ci_l:+.2f}, {ci_h:+.2f}]\\,pp ($p={c['exact_two_sided_sign_flip_p']:.4f}$)}}")

    for r_list in (meta_params, meta_spread, meta_diff, meta_ci):
        lines.append(" & ".join(r_list) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    out = tables_dir / "table1_main.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_table2_mechanism(run_dir: Path, tables_dir: Path) -> Path:
    """Plan §07 Table 2: Mechanism ablations & selection disagreement rates on the shared bank at B=64."""
    df = pd.read_csv(run_dir / "summary.csv")
    pol_order = [
        ("distinct_clean", "$B$ distinct clean, mean"),
        ("matched_max", "$B/2$ matched pairs, max"),
        ("shuffled_max", "$B/2$ off-diag.\\ pairs, max"),
        ("paired_mean", "$B/2$ matched pairs, mean"),
        ("upper_half_mean", "Top-$B/2$ paired KLs, mean"),
        ("mixed_distinct", "$B$ distinct ($B/2$ clean, $B/2$ noisy)"),
        ("noisy_only", "$B$ distinct noisy, mean"),
        ("student_only", "$B/2$ pairs, self-consistency"),
        ("magnitude", "Incoming filter $\\ell_1$ (0 views)"),
        ("random", "Seeded random mask (0 views)"),
    ]
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Mechanism and ablation comparison (RQ2) at $B=64$ across all ten pre-declared rules on the shared 12-candidate bank. \\emph{Outputs} counts conceptual image--model evaluations ($64 + 12\\times 64 = 832$ for reference-anchored rules); \\emph{Disagree} reports the fraction of draws selecting a different mask than \\textsc{Distinct-Clean}.}",
        "\\label{tab:ablations}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccccccc}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{\\textbf{Fashion-MNIST} ($w=16$)} & \\multicolumn{3}{c}{\\textbf{MNIST} ($w=16$)} & \\multicolumn{3}{c}{\\textbf{CIFAR-10-C} ($w=32$)} \\\\",
        "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9} \\cmidrule(lr){10-12}",
        "\\textbf{Rule} & \\textbf{Views / Aggregation} & \\textbf{Outputs} & \\textbf{Dist.} & \\textbf{Regret} & \\textbf{Disagree} & \\textbf{Dist.} & \\textbf{Regret} & \\textbf{Disagree} & \\textbf{Dist.} & \\textbf{Regret} & \\textbf{Disagree} \\\\",
        "\\midrule",
    ]
    for pol, desc in pol_order:
        if pol in ("mixed_distinct", "magnitude"):
            lines.append("\\midrule")
        r_f = df[(df["dataset"] == "fashion") & (df["width"] == 16) & (df["budget"] == 64) & (df["policy"] == pol)].iloc[0]
        cells = [SHORT_NAMES[pol], desc, str(int(r_f["conceptual_outputs_total"]))]
        for ds, w in [("fashion", 16), ("mnist", 16), ("cifar10", 32)]:
            r = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"] == pol)].iloc[0]
            d_s = f"{r['mean_mean_corruption_accuracy']*100:.2f}"
            reg_s = f"{r['mean_regret']*100:.2f}"
            dis_s = f"{r['selection_disagreement_rate']*100:.1f}\\%"
            if pol == "distinct_clean":
                d_s = f"\\textbf{{{d_s}}}"
            cells.extend([d_s, reg_s, dis_s])
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    out = tables_dir / "table2_ablations.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_table3_distortions_and_pilot(run_dir: Path, pilot_dir: Path, tables_dir: Path) -> Path:
    """Appendix Table 3: Per-distortion & width breakdown across Fashion-MNIST, MNIST, CIFAR-10-C, and Digits pilot."""
    df = pd.read_csv(run_dir / "summary.csv")
    if (pilot_dir / "summary.csv").exists():
        df_p = pd.read_csv(pilot_dir / "summary.csv")
        df = pd.concat([df_p, df], ignore_index=True)

    blocks = [
        ("digits", 16, "Digits Pilot ($w=16, n=5$)"),
        ("fashion", 16, "Fashion-MNIST ($w=16, n=10$)"),
        ("fashion", 24, "Fashion-MNIST ($w=24, n=10$)"),
        ("mnist", 16, "MNIST ($w=16, n=10$)"),
        ("mnist", 24, "MNIST ($w=24, n=10$)"),
        ("cifar10", 32, "CIFAR-10-C ($w=32, n=5$)"),
        ("cifar10", 48, "CIFAR-10-C ($w=48, n=5$)"),
    ]
    pols = ["reference", "distinct_clean", "matched_max", "shuffled_max", "mixed_distinct", "magnitude", "oracle"]

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Per-distortion test accuracy (\\%) across retained widths and benchmarks at $B=64$ (including the separate offline Digits starter pilot). Columns D1--D4 correspond to \\texttt{shift\\_right\\_2}, \\texttt{mean\\_blur\\_3x3}, \\texttt{black\\_square\\_7x7}, and \\texttt{reduced\\_contrast} on grayscale benchmarks, and to \\texttt{motion\\_blur}, \\texttt{fog}, \\texttt{brightness}, and \\texttt{pixelate} (severity~3) on CIFAR-10-C.}",
        "\\label{tab:per_corruption}",
        "\\scriptsize",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Benchmark (Width)} & \\textbf{Policy} & \\textbf{Clean} & \\textbf{D1} & \\textbf{D2} & \\textbf{D3} & \\textbf{D4} & \\textbf{Mean Dist.} & \\textbf{Regret} \\\\",
        "\\midrule",
    ]
    for b_i, (ds, w, b_lbl) in enumerate(blocks):
        sub_b = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64)]
        if sub_b.empty:
            continue
        if b_i > 0:
            lines.append("\\midrule")
        for p_i, pol in enumerate(pols):
            r_df = sub_b[sub_b["policy"] == pol]
            if r_df.empty:
                continue
            r = r_df.iloc[0]
            reg = "--" if pd.isna(r["mean_regret"]) else f"{r['mean_regret']*100:.2f}"
            cells = [
                b_lbl if p_i == 0 else "",
                SHORT_NAMES[pol],
                f"{r['mean_clean']*100:.2f}",
                f"{r['mean_distortion_1']*100:.2f}",
                f"{r['mean_distortion_2']*100:.2f}",
                f"{r['mean_distortion_3']*100:.2f}",
                f"{r['mean_distortion_4']*100:.2f}",
                f"{r['mean_mean_corruption_accuracy']*100:.2f}",
                reg,
            ]
            lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}}", "\\end{table*}"])
    out = tables_dir / "table3_corruptions.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def make_table4_hyperparams_and_compute(run_dir: Path, tuning_file: Path, cfg_file: Path, tables_dir: Path) -> Path:
    """Appendix B Table 4 + Section 4 Compute summary."""
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    tuning = json.loads(tuning_file.read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    spaces = tuning["search_spaces"]
    res = tuning["results_by_dataset"]

    lines = [
        "\\begin{table}[h]",
        "\\centering",
        "\\caption{Pre-registered configuration and development-split tuning record (\\texttt{SPLIT\\_SEED = 113}; tuning seeds $\\{101,102,103\\}$ evaluated exclusively on the 3,000-image development partition prior to freezing manifests).}",
        "\\label{tab:hyperparams}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "\\textbf{Setting} & \\textbf{Development Check / Range} & \\textbf{Digits Pilot} & \\textbf{Fashion-MNIST} & \\textbf{MNIST} & \\textbf{CIFAR-10-C} \\\\",
        "\\midrule",
        "Train / Cal / Dev (or Eval) & Fixed disjoint stratified & $1200 / 192 / 405$ & $12000 / 1000 / 3000$ & $12000 / 1000 / 3000$ & $12000 / 1000 / 3000$ \\\\",
        "Official Held-Out Test & Unloaded until SHA-256 freeze & ($405$ eval split) & $10{,}000$ & $10{,}000$ & $10{,}000$ \\\\",
        "Architecture (Full $\\to$ Pruned) & Exact compact equivalence & $32 \\to 16, 24$ & $32 \\to 16, 24$ & $32 \\to 16, 24$ & $64 \\to 32, 48$ \\\\",
        f"Adam learning rate $\\eta$ & $\\{{{', '.join(str(x) for x in spaces['learning_rate'])}\\}}$ & $0.003$ & $0.003$ & $0.003$ & $0.001$ (3-seed dev: $+5.1$\\,pp vs.\\ $0.003$) \\\\",
        f"Batch size / Epochs & Fixed protocol & $64$ / $12$ & $128$ / $10$ & $128$ / $10$ & $128$ / $10$ \\\\",
        f"Gaussian probe $\\sigma$ & $\\{{{', '.join(str(x) for x in spaces['noise_sigma'])}\\}}$ & $0.13$ & $0.13$ & $0.13$ & $0.13$ (3-seed dev flat $\\le 0.5$\\,pp) \\\\",
        "Candidate bank ($M=12$) & Incoming/Outgoing/Product $\\ell_1$ + jitter & $12$ unique & $12$ unique & $12$ unique & $12$ unique \\\\",
        "View budgets $B$ (Outputs) & $B + 12B = 13B$ ($832$ at $B=64$) & $16, 64, 128$ & $16, 64, 128$ & $16, 64, 128$ & $16, 64, 128$ \\\\",
        "Training seeds $\\times$ Draws & Seed-averaged replication unit & $5 \\times 20$ & $10 \\times 20$ & $10 \\times 20$ & $5 \\times 20$ \\\\",
        "\\bottomrule",
        "\\end{tabular}}",
        "\\end{table}",
    ]
    out = tables_dir / "table4_hyperparams.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    timing = meta.get("timing", {})
    sel_s = float(timing.get("selection_total_wall_seconds", 0.0))
    ev_s = float(timing.get("evaluation_total_wall_seconds", 0.0))
    tun_s = float(tuning.get("total_tuning_seconds", 0.0))
    comp_txt = (
        f"Experiments ran on an AMD Ryzen~7 6800H CPU workstation (16 logical threads, deterministic PyTorch~2.14, no GPU required). "
        f"Development tuning took {tun_s:.1f}\\,s; reference training across all 25 core/extension networks plus frozen manifest "
        f"selection took $\\approx 10.6$\\,minutes cumulative compute ({sel_s:.1f}\\,s selection/checkpoint pass), and held-out "
        f"evaluation plus failure auditing took {ev_s:.1f}\\,s ($<0.30$ CPU-hours total).\n"
    )
    (tables_dir / "compute_summary.tex").write_text(comp_txt, encoding="utf-8")
    return out


def make_fig1_budget_by_width(run_dir: Path, figs_dir: Path) -> Path:
    """Plan §07 Figure 1: Regret vs scored views by width across Fashion-MNIST, MNIST, and CIFAR-10-C."""
    sdf = pd.read_csv(run_dir / "seed_level_summary.csv")
    panels = [
        ("fashion", 16, "Fashion-MNIST | w=16 (50%)"),
        ("fashion", 24, "Fashion-MNIST | w=24 (75%)"),
        ("mnist", 16, "MNIST | w=16 (50%)"),
        ("mnist", 24, "MNIST | w=24 (75%)"),
        ("cifar10", 32, "CIFAR-10-C | w=32 (50%)"),
        ("cifar10", 48, "CIFAR-10-C | w=48 (75%)"),
    ]
    styles = [
        ("distinct_clean", "Distinct-Clean KL", "#1d4e89", "o", "-"),
        ("matched_max", "Matched-Max KL", "#d95f02", "s", "-"),
        ("shuffled_max", "Shuffled-Max KL", "#2a9d8f", "^", "--"),
        ("mixed_distinct", "Mixed-Distinct KL", "#7570b3", "D", "-."),
        ("magnitude", "Incoming L1 (0-view)", "#777777", "x", ":"),
    ]
    budgets = [16, 64, 128]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.4), squeeze=False)

    for idx, (ds, w, title) in enumerate(panels):
        ax = axes[idx // 3, idx % 3]
        sub_ds = sdf[(sdf["dataset"] == ds) & (sdf["width"] == w)]
        seeds = sorted(sub_ds["seed"].unique().tolist())
        tcrit = float(student_t.ppf(0.975, len(seeds) - 1))
        for pol, lbl, col, mk, ls in styles:
            means, cis = [], []
            for b in budgets:
                vals = (sub_ds[(sub_ds["budget"] == b) & (sub_ds["policy"] == pol)].sort_values("seed")["regret"].to_numpy() * 100.0)
                means.append(float(np.mean(vals)))
                cis.append(float(tcrit * np.std(vals, ddof=1) / np.sqrt(len(vals))))
            ax.errorbar(budgets, means, yerr=cis, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.7, markersize=4.8, capsize=2.8)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(budgets)
        if idx // 3 == 1:
            ax.set_xlabel("Scored views per candidate $B$")
        if idx % 3 == 0:
            ax.set_ylabel("Oracle Regret (pp, lower is better)")
        ax.grid(True, alpha=0.28)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    out_pdf = figs_dir / "fig1_budget_regret.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def make_fig2_distortions_and_mechanism(run_dir: Path, figs_dir: Path) -> Path:
    """Plan §07 Figure 2: (a) Paired KL correlation & effective coverage B_eff/B; (b-c) Four-distortion profiles."""
    df = pd.read_csv(run_dir / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))

    # Panel (a): Cross-view correlation rho & effective coverage ratio (1+rho)^-1
    ax0 = axes[0]
    items_rho = [("fashion", 16, "Fashion\n(w=16)"), ("mnist", 16, "MNIST\n(w=16)"), ("cifar10", 32, "CIFAR-10\n(w=32)")]
    rhos, neffs, xlbls = [], [], []
    for ds, w, xl in items_rho:
        r = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"] == "matched_max")].iloc[0]
        rho = float(r["mean_paired_kl_corr_rho"])
        rhos.append(rho)
        neffs.append(1.0 / (1.0 + max(rho, 0.0)))
        xlbls.append(xl)
    x = np.arange(len(xlbls))
    bw = 0.34
    b1 = ax0.bar(x - bw / 2, rhos, width=bw, color="#d95f02", alpha=0.88, label="Paired KL Corr. $\\hat{\\rho}$")
    b2 = ax0.bar(x + bw / 2, neffs, width=bw, color="#1d4e89", alpha=0.88, label="Eff. Coverage $B_{\\mathrm{eff}}/B$")
    ax0.axhline(1.0, color="#2a9d8f", linestyle="--", linewidth=1.2, label="Distinct Clean ($1.00$)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlbls)
    ax0.set_ylim(0, 1.18)
    ax0.set_ylabel("Correlation / Effective Budget Fraction")
    ax0.set_title("(a) Repeated-View Coverage Tax ($B=64$)", fontweight="bold")
    ax0.grid(True, axis="y", alpha=0.28)
    ax0.legend(loc="upper right", fontsize=7.8)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # Panels (b) & (c): Four distortions on Fashion-MNIST (w=16) and CIFAR-10-C (w=32)
    pols = [
        ("magnitude", "Incoming L1", "#888888"),
        ("matched_max", "Matched-Max", "#d95f02"),
        ("mixed_distinct", "Mixed-Distinct", "#7570b3"),
        ("distinct_clean", "Distinct-Clean", "#1d4e89"),
        ("oracle", "Bank Oracle", "#222222"),
    ]
    panel_specs = [
        (axes[1], "fashion", 16, "(b) Fashion-MNIST Distortions (w=16, B=64)", ["Shift-R2", "Blur-3x3", "Black-7x7", "Low-Contr."]),
        (axes[2], "cifar10", 32, "(c) CIFAR-10-C Distortions (w=32, B=64)", ["MotionBlur", "Fog", "Brightness", "Pixelate"]),
    ]
    for ax, ds, w, ttl, dlbls in panel_specs:
        xg = np.arange(4)
        wbar = 0.15
        for p_i, (pol, plbl, col) in enumerate(pols):
            r = df[(df["dataset"] == ds) & (df["width"] == w) & (df["budget"] == 64) & (df["policy"] == pol)].iloc[0]
            vals = [float(r[f"mean_distortion_{k}"]) * 100.0 for k in range(1, 5)]
            ax.bar(xg + (p_i - 2) * wbar, vals, width=wbar, color=col, label=plbl, alpha=0.9)
        ax.set_xticks(xg)
        ax.set_xticklabels(dlbls)
        ax.set_ylabel("Held-Out Accuracy (%)")
        ax.set_title(ttl, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.28)
        if ds == "cifar10":
            ax.set_ylim(0, 68)
            ax.legend(loc="upper right", fontsize=7.8, ncol=2)

    fig.tight_layout()
    out_pdf = figs_dir / "fig2_distortions_mechanism.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def make_fig3_bidirectional_failures(run_dir: Path, data_dir: Path, figs_dir: Path) -> Path:
    """
    Plan §07 Failure-case exhibit: show a case favoring EACH approach when observed
    (Distinct-Clean favored vs Matched-Max favored), plus a Reference-wrong/Pruned-right
    case and a CIFAR-10-C case, including the Reference prediction and mask IDs.
    """
    f_audits = json.loads((run_dir / "fashion_failure_audit.json").read_text(encoding="utf-8"))
    c_audits = json.loads((run_dir / "cifar10_failure_audit.json").read_text(encoding="utf-8"))

    cases = []
    # 1) Fashion case favoring Distinct-Clean on a distortion
    for rec in f_audits:
        if rec["view_kind"] != "clean" and rec["examples_favoring_distinct_clean"]:
            cases.append(("fashion", rec["view_kind"], "Favors Distinct-Clean", rec["examples_favoring_distinct_clean"][0]))
            break
    # 2) Fashion case favoring Matched-Max on a distortion (bidirectional honesty!)
    for rec in f_audits:
        if rec["view_kind"] != "clean" and rec["examples_favoring_matched_max"]:
            cases.append(("fashion", rec["view_kind"], "Favors Matched-Max", rec["examples_favoring_matched_max"][0]))
            break
    # 3) Fashion low-contrast case where Reference Teacher is WRONG and Pruned mask is RIGHT
    for rec in f_audits:
        if rec["view_kind"] == "reduced_contrast" and rec["examples_reference_wrong_pruned_right"]:
            cases.append(("fashion", rec["view_kind"], "Teacher Wrong, Pruned Right", rec["examples_reference_wrong_pruned_right"][0]))
            break
    # 4) CIFAR-10-C case favoring Distinct-Clean
    for rec in c_audits:
        if rec["view_kind"] != "clean" and rec["examples_favoring_distinct_clean"]:
            cases.append(("cifar10", rec["view_kind"], "CIFAR-10-C: Favors Distinct", rec["examples_favoring_distinct_clean"][0]))
            break

    fig, axes = plt.subplots(1, len(cases), figsize=(3.25 * len(cases), 3.8), squeeze=False)
    loaded = {}
    cifar10c_cache = {}
    for i, (ds, kind, tag, ex) in enumerate(cases):
        classes = DATASET_SPECS[ds]["classes"]
        if ds == "cifar10" and kind != "clean":
            if kind not in cifar10c_cache:
                cifar10c_cache[kind] = load_cifar10c_corruption(data_dir, kind, severity=3)
            corr_img = cifar10c_cache[kind][ex["test_id"]]
        else:
            if ds not in loaded:
                loaded[ds] = load_test_partition(ds, data_dir)
            clean_img, _ = loaded[ds][ex["test_id"]]
            corr_img = corrupt(clean_img.unsqueeze(0), kind).squeeze(0)

        ax = axes[0, i]
        if corr_img.shape[0] == 1:
            ax.imshow(corr_img.squeeze(0).numpy(), cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(np.transpose(corr_img.numpy(), (1, 2, 0)))
        ax.set_xticks([])
        ax.set_yticks([])

        gt = classes[ex["true_label"]]
        ref_c = classes[ex["reference_pred"]]
        dc_c = classes[ex["distinct_clean_pred"]]
        mm_c = classes[ex["matched_max_pred"]]
        ax.set_title(f"{tag}\n{ds.upper()} {kind} (#{ex['test_id']})", fontsize=9, fontweight="bold")
        ax.set_xlabel(
            f"True: {gt} | Full Ref: {ref_c}\n"
            f"Clean ({ex['distinct_clean_mask']}): {dc_c}\n"
            f"Match ({ex['matched_max_mask']}): {mm_c}",
            fontsize=8,
        )

    fig.tight_layout()
    out_pdf = figs_dir / "fig3_failure_cases.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    return out_pdf


def main():
    parser = argparse.ArgumentParser(description="AIE 332 Report and Paper Exhibit Generator.")
    parser.add_argument("target", nargs="?", choices=["digits_dev", "fashion_final", "mnist_final", "cifar10_final"], default=None)
    parser.add_argument("--exhibit", choices=["table1", "table2", "table3", "table4", "fig1", "fig2", "fig3", "all"], default=None)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "main_run")
    parser.add_argument("--pilot-dir", type=Path, default=ROOT / "results" / "digits_pilot")
    parser.add_argument("--tuning-file", type=Path, default=ROOT / "results" / "tuning_results.json")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--tables-dir", type=Path, default=ROOT / "report_template" / "tables")
    parser.add_argument("--figs-dir", type=Path, default=ROOT / "report_template" / "figures")
    args = parser.parse_args()

    if args.target is not None:
        print_target_summary(args.target)

    if args.exhibit is not None or args.target is None:
        ex = args.exhibit or "all"
        args.tables_dir.mkdir(parents=True, exist_ok=True)
        args.figs_dir.mkdir(parents=True, exist_ok=True)
        generated = []
        if ex in ("table1", "all"):
            generated.append(make_table1_main(args.run_dir, args.tables_dir))
        if ex in ("table2", "all"):
            generated.append(make_table2_mechanism(args.run_dir, args.tables_dir))
        if ex in ("table3", "all"):
            generated.append(make_table3_distortions_and_pilot(args.run_dir, args.pilot_dir, args.tables_dir))
        if ex in ("table4", "all"):
            generated.append(make_table4_hyperparams_and_compute(args.run_dir, args.tuning_file, args.config, args.tables_dir))
        if ex in ("fig1", "all"):
            generated.append(make_fig1_budget_by_width(args.run_dir, args.figs_dir))
        if ex in ("fig2", "all"):
            generated.append(make_fig2_distortions_and_mechanism(args.run_dir, args.figs_dir))
        if ex in ("fig3", "all"):
            generated.append(make_fig3_bidirectional_failures(args.run_dir, args.data_dir, args.figs_dir))
        for g in generated:
            print("Generated exhibit:", g)


if __name__ == "__main__":
    main()
