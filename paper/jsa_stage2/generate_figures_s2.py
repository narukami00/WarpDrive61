#!/usr/bin/env python3
"""Render the Stage 2 plots at 6.8 inches from the analysis ledger.

The architecture, study design, axis ranges and callout positions follow the
manuscript. See figure_manifest.json for input provenance and plot checks.
Print-size checks belong on the compiled manuscript after inclusion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

STAGE2 = pathlib.Path(__file__).resolve().parent
DEFAULT_DATA_PATH = STAGE2 / "analysis" / "computed_exhibits_s2.json"
DEFAULT_FIG_DIR = STAGE2 / "manuscript" / "figures"

# Colorblind-safe editorial print palette (Okabe-Ito derived)
C_NAVY = "#1B4F72"
C_BLUE = "#226CA6"
C_ORANGE = "#AE4E09"
C_GOLD = "#B7950B"
C_TEAL = "#007567"
C_PURPLE = "#6C3483"
C_RED = "#B03A2E"
C_SLATE = "#4A5568"
C_GRAY = "#CBD5E0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.4,
    "axes.titlesize": 8.7,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.45,
})


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_fig(fig: plt.Figure, stem: str, fig_dir: pathlib.Path) -> dict[str, Any]:
    png_dir = fig_dir / "preview_png"
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = fig_dir / f"{stem}.pdf"
    png_p = png_dir / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate": None, "ModDate": None}, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, format="png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_p.name} + {png_p.name}")
    return {
        "pdf": pdf_p.name,
        "png": f"preview_png/{png_p.name}",
        "pdf_sha256": sha256_file(pdf_p),
        "pdf_bytes": pdf_p.stat().st_size,
    }


def draw_box(
    ax, x: float, y: float, w: float, h: float, text: str,
    fc: str = "#FFFFFF", ec: str = C_SLATE, lw: float = 0.9,
    fs: float = 7.8, fw: str = "normal", tc: str = "#1A202C",
    ha: str = "center", va: str = "center", pad: float = 0.02
):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.14
        ax.text(tx, y + h / 2, text, ha=ha, va=va, fontsize=fs, fontweight=fw,
                color=tc, zorder=4, linespacing=1.18)
    return box


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float,
               color: str = C_SLATE, lw: float = 1.1, style: str = "-|>",
               rad: float = 0.0, ls: str = "-"):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style, mutation_scale=9.5,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def assert_all_within(values: list[float], ymin: float, ymax: float, label: str) -> None:
    assert len(values) > 0, f"{label}: empty values"
    vmin, vmax = min(values), max(values)
    assert vmin > ymin, f"{label}: clipped below ymin ({vmin:.4f} <= {ymin:.4f})"
    assert vmax < ymax, f"{label}: clipped above ymax ({vmax:.4f} >= {ymax:.4f})"


# ---------------------------------------------------------------------------
# Figure 1: Architecture + High-Water Stripe Invariant & Controlled Exp C Path
# ---------------------------------------------------------------------------
def build_fig1(d, fig_dir):
    # Coordinate units are fixed at manuscript scale. The experiment diagrams
    # distinguish control flow from memory ownership.
    fig = plt.figure(figsize=(6.6, 5.95))
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,100), ylim=(0,100))
    ax.axis("off")
    ink, faint = "#163149", "#EDF3F8"
    def box(x,y,w,h,txt,colour=ink,fill=faint,weight="normal"):
        draw_box(ax,x,y,w,h,txt,fc=fill,ec=colour,fs=8.7,fw=weight,tc=ink)
    def title(y,txt):
        ax.text(0,y,txt,color=ink,weight='bold',fontsize=10.6,va='top')
    def arrow(x,y,u,v,col=ink):
        draw_arrow(ax,x,y,u,v,color=col,lw=1.2)
    title(100,"(a)  Routing experts and reclaiming borrowed memory")
    box(0.3,82,27,11,"Host RAM · 32 GiB\nMapped experts\nand PLE weights")
    box(33,82,30,11,"Router · 40 layers\nCPU or GPU execution",weight="bold")
    box(69,82,30.6,11,"GPU cache · 8 GiB device\nFixed + borrowed slots",C_TEAL,"#DCF4EF")
    arrow(27.3,87.5,33,87.5)
    arrow(63,87.5,69,87.5,C_TEAL)
    ax.text(66,89,"hit",ha="center",color=C_TEAL,weight="bold")
    box(.3,67,27,10,"CPU workers\nEvaluate small misses")
    box(33,67,30,10,"GPU streaming ring\nUpload large misses")
    box(69,67,30.6,10,"Hot expert fills\nAsynchronous upload",C_TEAL,"#DCF4EF")
    ax.plot([13.8,48],[79.5,79.5],color=ink,lw=1.2)
    arrow(13.8,79.5,13.8,77)
    arrow(48,82,48,77)
    ax.text(50,79.5,"miss",ha="left",va="center",weight="bold",color=ink)
    arrow(84.3,77,84.3,82,C_TEAL)
    ax.text(.3,63.7,"Inside the reserved KV allocation",fontsize=9.3,weight="bold",color=ink)
    ax.text(99.6,63.7,"One stripe = 10 slots per 928 rows",ha='right',fontsize=8.8,color=ink)
    box(.3,54,55,7,"Live KV grows with high-water mark H  →",C_BLUE,"#E6F1FB","bold")
    box(55.7,54,43.9,7,"Borrowed expert slots S(H)",C_ORANGE,"#FDF0D9","bold")
    ax.text(.3,50.6,"Before KV overwrites a stripe",weight="bold",color=ink,va="center")
    ax.text(99.6,50.6,"Fence compute  →  drain uploads  →  clear owners  →  publish",ha="right",color=ink,va="center")
    ax.axhline(47,color=C_GRAY,lw=.95)
    title(44,"(b)  Controlled verification and recovery after rejection")
    box(.3,30,25,9,"Save checkpoint\nRecurrent + PLE + tail")
    box(30,30,35,9,"Verify n inputs and record trace\nGraphs off · no draft warming")
    box(70,30,29.6,9,"Match draft prefix\nm = 1 + accepted count",weight="bold")
    arrow(25.3,34.5,30,34.5)
    arrow(65,34.5,70,34.5)
    ax.plot([14,84.8,84.8],[27,27,30],lw=1.1,color=ink)
    for x in [14,48,84.8]:
        arrow(x,27,x,20)
    for x,name in [(14,"All accepted"),(48,"Reject · trace arm"),(84.8,"Reject · replay arm")]:
        ax.text(x,23.8,name,fontsize=8.7,weight="bold",ha="center",va="center",
                color=ink,bbox=dict(fc="white",ec="none",pad=.6),zorder=8)
    box(.3,8,27,12,"m = n\nCommit the verified block\nand bonus prediction")
    box(32,8,32,12,"m < n\nRestore checkpoint and\napply m recorded updates",C_TEAL,"#DCF4EF")
    box(69,8,30.6,12,"m < n\nRestore checkpoint and\nrerun m inputs, 40 layers",C_ORANGE,"#FDF0D9")
    ax.text(50,3.7,"Both arms repair the draft cursor and synchronize before the common cache update.",
            ha="center",va="center",color=ink,fontsize=8.7)
    return save_fig(fig, "fig1_architecture", fig_dir)


def build_fig2(d, fig_dir):
    expC = d["exp_C"]
    bl = expC["blocks"]
    assert len(bl)==10
    fig = plt.figure(figsize=(6.8,6.45))
    gs=fig.add_gridspec(2,2,height_ratios=[1.23,1],hspace=.50,wspace=.36,width_ratios=[1,1.09])
    ax, right, ax_b, ax_c = [fig.add_subplot(g) for g in gs]
    rows=np.arange(len(bl))
    for panel in (ax,right):
        panel.set_ylim(9.65,-.65)
        panel.set_yticks(rows)
        panel.set_axisbelow(True)
        panel.grid(axis="x")
        panel.spines["left"].set_visible(False)
        panel.tick_params(axis="y",length=0)
        for k in rows[::2]:
            panel.axhspan(k-.45,k+.45,color="#F0F5F8",zorder=-2)
    ax.set_yticklabels([f"B{r['block']}" for r in bl])
    right.set_yticklabels([])
    ax.set_xscale("log")
    ax.set_xlim(85,11900)
    ax.set_xticks([100,300,1000,3000],["100","300","1,000","3,000"])
    ax.minorticks_off()
    ax.set_xlabel("Recovery per block (ms, log scale)")
    right.set_xlim(-36,113)
    right.set_xticks([-25,0,25,50,75,100])
    right.axvline(0,lw=1,color=C_SLATE)
    right.set_xlabel("Trace vs replay time change (%)")
    ax.set_title("(a) Recovery after rejection",loc="left",pad=24)
    right.set_title("(b) Full prefill + generation",loc="left",pad=24)
    for k,r in enumerate(bl):
        x,y=r["trace_recovery_ms"],r["replay_recovery_ms"]
        assert_all_within([x,y],85,3000,"recovery")
        ax.plot([x,y],[k,k],lw=1.15,color="#97AABA")
        ax.scatter(x,k,s=22,c=C_TEAL,marker="o",label="Trace" if k==0 else None,zorder=4)
        ax.scatter(y,k,s=21,c=C_RED,marker="s",label="Replay" if k==0 else None,zorder=4)
        ax.text(10900,k,f"{r['speedup']:.1f}×",ha="right",va="center",fontsize=7.9,weight="bold",color=C_NAVY)
        delta=r["internal_trace_vs_replay_pct"]
        assert_all_within([delta],-36,95,"internal time")
        right.barh(k,delta,height=.50,color=C_RED if delta>0 else C_TEAL)
        right.text(max(0,delta)+2,k,f"{delta:+.1f}",va="center",color=C_RED if delta>0 else C_NAVY,fontsize=7.8)
    ax.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.06,1.00),frameon=False,handletextpad=.15,columnspacing=.6,borderpad=0)
    right.text(.0,1.035,"← Faster                   Slower →",transform=right.transAxes,color=C_SLATE)

    # Panel (b): Stratified recovery by (n, m) for dense bins (count >= 20)
    dense = [r for r in expC["stratified_rejections"] if not r["sparse"]]
    assert len(dense) == 5
    labels_b = [f"n={r['n']}\nm={r['m']}\nk={r['count']}" for r in dense]
    xb = np.arange(len(dense))
    tr_med = [r["trace_median_ms"] for r in dense]
    tr_p95 = [r["trace_p95_ms"] for r in dense]
    rp_med = [r["replay_median_ms"] for r in dense]
    rp_p95 = [r["replay_p95_ms"] for r in dense]
    ymin_b, ymax_b = 0.0, 132.0
    assert_all_within(tr_med + tr_p95 + rp_med + rp_p95, ymin_b, ymax_b, "Fig2c strata")

    ax_b.errorbar(xb - 0.14, tr_med, yerr=[[0] * len(dense), [p - m for p, m in zip(tr_p95, tr_med)]],
                  fmt="o", color=C_TEAL, capsize=3.5, lw=1.35, markersize=5, label="Trace (median–p95)")
    ax_b.errorbar(xb + 0.14, rp_med, yerr=[[0] * len(dense), [p - m for p, m in zip(rp_p95, rp_med)]],
                  fmt="s", color=C_RED, capsize=3.5, lw=1.35, markersize=5, label="Replay (median–p95)")
    for i, r in enumerate(dense):
        ax_b.text(i, rp_p95[i] + 3.5, f"{r['paired_speedup_median']:.1f}×", ha="center",
                  fontsize=7.8, fontweight="bold", color=C_NAVY)
    ax_b.set_xlim(-0.6, len(xb)-0.4)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(labels_b, fontsize=7.8)
    ax_b.set_ylabel("Recovery (ms)")
    ax_b.set_ylim(ymin_b, ymax_b)
    ax_b.grid(axis="y")
    ax_b.set_title("(c) Recovery by prefix", loc="left")
    ax_b.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRAY)

    # Panel (d): Device checkpoint save cost (BOTH trace & replay, med + p95 whiskers)
    tr_acc = expC["checkpoint_device_ms_trace_accepted_by_n"]
    tr_rej = expC["checkpoint_device_ms_trace_rejected_by_n"]
    rp_acc = expC["checkpoint_device_ms_replay_accepted_by_n"]
    rp_rej = expC["checkpoint_device_ms_replay_rejected_by_n"]
    ns = sorted(set(int(k) for k in tr_acc) | set(int(k) for k in tr_rej))
    assert ns == [2, 3, 4, 5, 6, 24]
    xc = np.arange(len(ns))
    bw = 0.17
    offsets = [-0.285, -0.095, 0.095, 0.285]
    series = [
        ("Trace Acc", tr_acc, C_BLUE, offsets[0]),
        ("Trace Rej", tr_rej, C_ORANGE, offsets[1]),
        ("Replay Acc", rp_acc, C_TEAL, offsets[2]),
        ("Replay Rej", rp_rej, C_RED, offsets[3]),
    ]
    all_ckpt_vals = []
    for lbl, src, col, off in series:
        meds, p95s, xs_plot = [], [], []
        for i, n in enumerate(ns):
            key = str(n)
            if key in src:
                xs_plot.append(i + off)
                m = src[key]["median_ms"]
                p = src[key]["p95_ms"]
                meds.append(m)
                p95s.append(p)
                all_ckpt_vals.append(m)
                if p is not None:
                    all_ckpt_vals.append(p)
        ax_c.bar(xs_plot, meds, bw, color=col, alpha=0.88, label=lbl, zorder=3)
        for xp, m, p in zip(xs_plot, meds, p95s):
            if p is not None:
                ax_c.plot([xp, xp], [m, p], color="#1A202C", lw=1.0, zorder=4)
                ax_c.scatter([xp], [p], color="#1A202C", marker="_", s=26, zorder=5)

    # Distinguish unobserved rejections (n=6, 24) cleanly above empty slots & sparse n=6 accept
    for i, n in enumerate(ns):
        if str(n) not in tr_rej:
            ax_c.text(i + 0.17, 1.60, "n/a", ha="center", va="bottom",
                      fontsize=7.5, color=C_SLATE, style="italic",
                      bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85))
        if tr_acc[str(n)]["sparse"]:
            ax_c.text(i - 0.12, max(tr_acc[str(n)]["median_ms"], rp_acc[str(n)]["median_ms"]) + 0.18,
                      "sp", ha="center", va="bottom", fontsize=7.6, color=C_SLATE)

    ymin_c, ymax_c = 0.0, 6.25
    assert_all_within(all_ckpt_vals, ymin_c, ymax_c, "Fig2d checkpoint")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"n={n}" for n in ns], fontsize=7.8)
    ax_c.set_xlim(-0.55, len(ns) - 0.38)
    ax_c.set_ylabel("Save time (ms)")
    ax_c.set_ylim(ymin_c, ymax_c)
    ax_c.grid(axis="y")
    ax_c.set_title("(d) Checkpoint saves", loc="left")
    ax_c.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True,
                facecolor="white", framealpha=0.96, edgecolor=C_GRAY,
                columnspacing=0.65, handletextpad=0.35)
    cal_us = expC["empty_event_cal_us_median"]
    enq_tr = expC["checkpoint_enqueue_trace_us_median"]
    enq_rp = expC["checkpoint_enqueue_replay_us_median"]
    b2_med = expC["block2_trace_ckpt_median_ms"]
    ax_c.text(
        0.52, 0.74,
        f"Empty: {cal_us:.1f} µs | Enq: {enq_tr:.0f}/{enq_rp:.0f} µs\nBlock 2 trace med: {b2_med:.2f} ms",
        transform=ax_c.transAxes, va="top", ha="center", fontsize=7.5, color=C_SLATE,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=C_GRAY, lw=0.6)
    )

    info = save_fig(fig, "fig2_expC_rollback", fig_dir)
    info["assertions"] = {"n_blocks":len(bl),"n_dense_strata":len(dense),"observed_widths":ns}
    return info


def build_fig3(d: dict[str, Any], fig_dir: pathlib.Path) -> dict[str, Any]:
    expA = d["exp_A"]
    diagA = d["diagnostics_outside_92"]["expA_no_ple_prefetch_probe"]

    fig = plt.figure(figsize=(6.8, 5.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], width_ratios=[1.24, 1.0], hspace=0.50, wspace=0.36)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel (a): ALL 40 workload contrasts + 10 composites + 4 no-prefetch probes (ZERO CLIPPING!)
    wls = ["juniper1917", "mixed", "source", "code"]
    wl_labels = []
    for wl in wls:
        tok_n = expA["per_workload"][wl]["prompt_ids_n"]
        t_str = f"{tok_n / 1000.0:.1f}K tok" if tok_n >= 1000 else f"{tok_n} tok"
        tag = " [ctrl]" if wl == "code" else ""
        wl_labels.append(f"{wl}{tag}\n({t_str})")
    wl_labels.append("Primary\nComposite")
    x_pos = np.arange(len(wl_labels))
    ax_a.axhline(0.0, color=C_SLATE, lw=0.9, ls="--", zorder=1)

    all_y_a: list[float] = []
    n_wl_pts = 0
    max_src_xy: tuple[float, float] = (2.0, 0.0)
    for idx, wl in enumerate(wls):
        k_thr = expA["per_workload"][wl]["clean_kernel_threshold_s"]
        low_y, high_y = [], []
        for blk in expA["blocks"]:
            w = blk["workloads"][wl]
            pct = w["pct_change"]
            all_y_a.append(pct)
            n_wl_pts += 1
            if w["off_kernel_s"] >= k_thr or w["on_kernel_s"] >= k_thr:
                high_y.append(pct)
            else:
                low_y.append(pct)
        offsets = np.linspace(-.32,.22,len(low_y)+len(high_y))
        if low_y:
            jx = idx + offsets[:len(low_y)]
            ax_a.scatter(jx, low_y, color=C_TEAL, s=26, zorder=4, edgecolors="white", lw=0.4,
                         label="Low kernel CPU " if idx == 0 else None)
        if high_y:
            jx = idx + offsets[len(low_y):]
            ax_a.scatter(jx, high_y, color=C_RED, marker="^", s=34, zorder=5, edgecolors="white", lw=0.4,
                         label="High kernel CPU " if idx == 0 else None)
            if wl == "source":
                mi = int(np.argmax(high_y))
                max_src_xy = (float(jx[mi]), float(high_y[mi]))
        gm_pct = expA["per_workload"][wl]["geomean_pct_change"]
        ax_a.plot([idx - 0.36, idx + 0.26], [gm_pct, gm_pct], color=C_NAVY, lw=1.55, zorder=3,
                  label="Geometric mean" if idx == 0 else None)
        pr_pct = diagA[wl]["pct_change"]
        all_y_a.append(pr_pct)
        ax_a.scatter([idx + 0.34], [pr_pct], color=C_ORANGE, marker="D", s=30, zorder=7,
                     edgecolors="#5E2600", lw=0.5, label="No-prefetch probe" if idx == 0 else None)

    comp_ys = [b["pct_change"] for b in expA["blocks"]]
    assert n_wl_pts == 40 and len(comp_ys) == 10
    all_y_a.extend(comp_ys)
    rng = np.random.default_rng(200)
    ax_a.scatter(4 + np.linspace(-.32,.22,len(comp_ys)), comp_ys, color=C_BLUE, s=25, zorder=4,
                 edgecolors="white", lw=0.4)
    gm_c = expA["randomization_test"]["pct_change"]
    p_c = expA["randomization_test"]["p_value_two_sided"]
    ci_lo, ci_hi = expA["bootstrap_ci"]["pct_change_ci95"]
    all_y_a.extend([ci_lo, ci_hi])
    ax_a.errorbar([4.35], [gm_c], yerr=[[gm_c - ci_lo], [ci_hi - gm_c]], fmt="s", color=C_NAVY,
                  markersize=5.5, capsize=4, lw=1.4, zorder=6)

    ymin_a, ymax_a = -78.0, 200.0
    assert_all_within(all_y_a, ymin_a, ymax_a, "Fig3a paired contrasts")

    # Point arrow directly at exact jittered coordinates of Block 5 source (+173.2%)
    ax_a.annotate(f"B5: +{max_src_xy[1]:.1f}%", xy=max_src_xy, xytext=(2.52, 178.0),
                  fontsize=7.6, color=C_RED, fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85))

    ax_a.text(4.07, 114.0, f"{gm_c:+.2f}%\n(p={p_c:.3f})", ha="center", va="bottom",
              fontsize=7.8, fontweight="bold", color=C_NAVY,
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_NAVY, lw=0.6))

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(wl_labels)
    ax_a.set_ylabel("Paired ΔT (ON vs OFF, %)")
    ax_a.set_ylim(ymin_a, ymax_a)
    ax_a.set_yticks([-50, 0, 50, 100, 150, 200])
    ax_a.grid(axis="y")
    ax_a.set_title("(a) Internal time change with borrowing enabled  ·  10 pairs per workload", loc="left", pad=24)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True,
                facecolor="white", edgecolor=C_GRAY, handletextpad=0.30, columnspacing=0.75, fontsize=7.6)

    # Panel (b): Analytical & empirical retirement staircase (Block 6 p12 juniper1917)
    st = expA["juniper_staircase_p12"]
    p12 = expA["elastic_integrity"]["p12_juniper1917_plotted"]
    assert len(st) == p12["cap_records"] == 54
    hs = [0.0] + [x["h_new"] / 1000.0 for x in st]
    caps = [939 + 10 * (120000 // 928)] + [x["new_cap"] for x in st]
    occs = [0] + [x["occupied_after"] for x in st]
    h_grid = np.linspace(0, 50.5, 400)
    s_ana = [939 + 10 * int((120000 - int(h * 1000)) // 928) for h in h_grid]

    ax_b.plot(h_grid, s_ana, color=C_NAVY, lw=1.5, label="Analytical F+S(H)")
    ax_b.step(hs, caps, where="post", color=C_TEAL, lw=1.1, ls="--",
              label=f"Measured ({len(st)}/54; {expA['elastic_integrity']['on_stripe_formula_exact']} all)")
    ax_b.fill_between(hs, 939, occs, step="post", color=C_ORANGE, alpha=0.18)
    ax_b.step(hs, occs, where="post", color=C_ORANGE, lw=1.2, label="Occupied slots (p12)")
    ax_b.axhline(939, color=C_SLATE, lw=0.85, ls=":", label="Fixed floor F=939")
    ax_b.set_xlabel("Live KV High-Water H (K tok)")
    ax_b.set_ylabel("GPU Expert Slots")
    ax_b.set_xlim(0, 52)
    ax_b.set_ylim(860, 2520)
    ax_b.grid(True)
    ax_b.set_title("(b) Capacity during p12", loc="left")
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize=7.7,
                frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRAY)
    # Place p12 factual summary cleanly above curve in upper-right triangle
    ax_b.text(
        34, 2295,
        f"juniper1917 ({p12['cap_records']} caps):\n"
        f"{p12['occupied_retire_events']} retirements ({p12['retired_slots']} slots)\n"
        f"{p12['retire_ms']:.1f} ms ({p12['retire_pct_of_pp']:.2f}% PP)",
        fontsize=7.5, color=C_RED, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_RED, lw=0.6)
    )

    # Panel (c): Routing conservation & accounted expert upload bytes across 177.4M routes
    agg_off = expA["routing_agg"]["off"]
    agg_on = expA["routing_agg"]["on"]
    tot = agg_off["routes"] / 100.0
    cats = ["OFF\n(F=939)", "ON\n(F+S(H))"]
    fix_p = [agg_off["fixed_hits"] / tot, agg_on["fixed_hits"] / tot]
    bor_p = [agg_off["borrowed_hits"] / tot, agg_on["borrowed_hits"] / tot]
    cpu_p = [agg_off["cpu_routes"] / tot, agg_on["cpu_routes"] / tot]
    str_p = [agg_off["streamed_routes"] / tot, agg_on["streamed_routes"] / tot]

    x2 = np.arange(2)
    w2 = 0.48
    ax_c.bar(x2, fix_p, w2, color=C_NAVY, label="Fixed hit")
    ax_c.bar(x2, bor_p, w2, bottom=fix_p, color=C_TEAL, label="Borrowed hit")
    b2 = [a + b for a, b in zip(fix_p, bor_p)]
    ax_c.bar(x2, cpu_p, w2, bottom=b2, color=C_ORANGE, label="CPU miss")
    b3 = [a + b for a, b in zip(b2, cpu_p)]
    ax_c.bar(x2, str_p, w2, bottom=b3, color=C_RED, label="Streamed miss")

    off_tb = agg_off["upload_payload_bytes"] / 1e12
    on_tb = agg_on["upload_payload_bytes"] / 1e12
    red_pct = (1.0 - agg_on["upload_payload_bytes"] / agg_off["upload_payload_bytes"]) * 100.0
    ax_c.text(0, 103.5, f"{off_tb:.2f} TB", ha="center", va="bottom",
              fontsize=7.8, fontweight="bold", color=C_RED)
    ax_c.text(1, 103.5, f"{on_tb:.2f} TB\n(-{red_pct:.1f}%)", ha="center", va="bottom",
              fontsize=7.8, fontweight="bold", color=C_TEAL)
    ax_c.set_xticks(x2)
    ax_c.set_xticklabels(cats)
    ax_c.set_xlim(-0.58, 1.58)
    ax_c.set_ylabel(f"Share of {agg_off['routes']/1e6:.1f}M Routes (%)")
    ax_c.set_ylim(0, 128)
    ax_c.grid(axis="y")
    ax_c.set_title("(c) Routing and uploads", loc="left")
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, fontsize=7.6,
                frameon=True, facecolor="white", edgecolor=C_GRAY, columnspacing=0.8)

    info = save_fig(fig, "fig3_expA_elastic", fig_dir)
    info["assertions"] = {
        "n_workload_contrasts": n_wl_pts,
        "n_composites": len(comp_ys),
        "panel_a_min_max_plotted": [round(min(all_y_a), 4), round(max(all_y_a), 4)],
        "panel_a_ylim": [ymin_a, ymax_a],
        "p12_cap_records": len(st),
        "p12_occupied_retires": p12["occupied_retire_events"],
    }
    return info


# ---------------------------------------------------------------------------
# Figure 4: Experiment B — All 54 Paired Points (Full + Zoom) & Held-Out Policy
# ---------------------------------------------------------------------------
def build_fig4(d,fig_dir):
    b=d["exp_B"]
    s=b["validation_selector"]
    fig=plt.figure(figsize=(6.7,5.7))
    grid=fig.add_gridspec(2,3,height_ratios=[1.65,1],hspace=.57,wspace=.12)
    names=["code","edit","source","hold_code","hold_edit","hold_source"]
    cells={(row["input"],row["budget"]):row for row in b["cells"]}
    assert len(cells)==18
    losses=[]
    contrasts=[]
    for col,budget in enumerate((64,128,256)):
        ax=fig.add_subplot(grid[0,col])
        ax.set_xlim(-5.2,10.5)
        ax.set_ylim(5.52,-.55)
        ax.set_title(f"{budget} output tokens",fontsize=8.6,pad=8)
        ax.set_xticks([-5,0,5,10])
        ax.set_yticks(range(6),names if col==0 else [""]*6)
        ax.tick_params(axis="y",length=0)
        ax.spines["left"].set_visible(False)
        ax.axhspan(2.5,5.51,fc="#EDF4FA")
        ax.axvline(0,lw=1,color=C_SLATE)
        ax.axhline(2.5,color="#BCCED8",lw=.9)
        for k,name in enumerate(names):
            points=sorted(cells[name,budget]["paired_deltas_s"])
            assert len(points)==3
            assert_all_within(points,-5.2,10.5,"B pairs")
            contrasts.extend(points)
            for off,v in zip([.225,0,-.225],points):
                ax.scatter(v,k+off,marker="^" if v>0 else "o",s=23 if v>0 else 17,
                           color=C_RED if v>0 else C_NAVY,lw=0,zorder=4)
                if v>0:
                    losses.append(v)
                    ax.text(v-.75 if v>7 else v+.85,k+off,f"+{v:.2f}",color=C_RED,weight="bold",
                            fontsize=7.9,va="center",ha="right" if v>7 else "left")
        if col==0:
            ax.text(-.59,1.25,"(a)  Speculative − ordinary time (s)    ·    Three paired starts per cell",
                    weight="bold",fontsize=9.2,transform=ax.transAxes)
            ax.text(-.59,1.13,"Circles show faster runs. Triangles show slower runs. Shading marks held-out prompts.",
                    color=C_SLATE,fontsize=8.0,transform=ax.transAxes)
    assert len(contrasts)==54 and len(losses)==3
    pol=fig.add_subplot(grid[1,:])
    totals=[s[k+"_total_s"] for k in ("always_ord","selector","always_spec","hindsight_oracle")]
    pol.set_title("(b)  Total time on the 27 held-out pairs",loc="left",fontsize=9.2,pad=9)
    pol.set_xlim(0,248)
    pol.set_yticks(range(4),["Ordinary","P ≤ 512","Speculative","Oracle"])
    pol.set_ylim(3.6,-.6)
    pol.tick_params(axis="y",length=0)
    pol.set_xlabel("Aggregate internal time (s)")
    for k,(t,color) in enumerate(zip(totals,[C_SLATE,C_ORANGE,C_TEAL,C_NAVY])):
        pol.barh(k,t,height=.55,color=color)
        pol.text(t+3,k,f"{t:.2f} s",va="center",fontsize=8.2,weight="bold",color=color)
    pol.set_xticks([0,50,100,150,200])
    pol.set_axisbelow(True)
    pol.grid(axis='x')
    result=save_fig(fig,"fig4_expB_crossover",fig_dir)
    result["assertions"]={"n_paired_points":len(contrasts),"unfavorable_seconds":losses,
                           "n_negative_cell_medians":sum(c["delta_median_s"]<0 for c in b["cells"])}
    return result



def build_fig5(d: dict[str, Any], fig_dir: pathlib.Path) -> dict[str, Any]:
    expD = d["exp_D"]
    procs = expD["processes"]
    arms = ["warp_ord", "warp_spec", "llama_std", "llama_mtp"]
    labels = ["Warp\nOrd", "Warp\nSpec", "llama\nStd", "llama\nMTP"]
    cols = [C_NAVY, C_TEAL, C_ORANGE, C_RED]

    fig = plt.figure(figsize=(6.8, 4.45))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.16, 1.0], height_ratios=[1.0, 1.0], hspace=0.46, wspace=0.34)
    ax_t = fig.add_subplot(gs[:, 0])
    ax_pp = fig.add_subplot(gs[0, 1])
    ax_tg = fig.add_subplot(gs[1, 1])

    x = np.arange(4)
    w = 0.54

    t_meds = [expD["arm_summary"][a]["internal_median_s"] for a in arms]
    t_trials = [[p["internal_s"] for p in procs if p["arm"] == a] for a in arms]
    all_t = [v for sub in t_trials for v in sub]
    assert len(all_t) == 16
    ymin_t, ymax_t = 0.0, 860.0
    assert_all_within(all_t, ymin_t, ymax_t, "Fig5a internal T")

    ax_t.bar(x, t_meds, w, color=cols, alpha=0.86, edgecolor="white", lw=0.6, zorder=3)
    for i, vals in enumerate(t_trials):
        jx = i + np.linspace(-0.11, 0.11, len(vals))
        ax_t.scatter(jx, vals, color="#1A202C", s=18, zorder=5)
        ax_t.text(i, max(vals) + 19, f"{t_meds[i]:.1f} s", ha="center", va="bottom",
                  fontsize=8.0, fontweight="bold", color=cols[i])

    def draw_bracket(ax, x0, x1, y_bar, y_tip, text, col):
        ax.plot([x0, x0, x1, x1], [y_tip, y_bar, y_bar, y_tip], color=col, lw=1.15, zorder=6)
        ax.text((x0 + x1) / 2, y_bar + 10, text, ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.55))

    ord_spd = expD["ord_vs_llama_std"]["geomean"]
    spec_spd = expD["spec_vs_llama_mtp"]["geomean"]
    draw_bracket(ax_t, 0, 2, 710, 688, f"Ordinary: {ord_spd:.2f}× faster", C_NAVY)
    draw_bracket(ax_t, 1, 3, 795, 773, f"Speculative: {spec_spd:.2f}× faster", C_TEAL)

    ax_t.set_xticks(x)
    ax_t.set_xticklabels(labels, fontsize=8.0)
    ax_t.set_ylabel("Prefill + generation (s)")
    ax_t.set_ylim(ymin_t, ymax_t)
    ax_t.grid(axis="y")
    ax_t.set_title("(a) Internal time (4 blocks)", loc="left")

    pp_meds = [expD["arm_summary"][a]["pp_rate_median"] for a in arms]
    pp_trials = [[p["pp_tok_s"] for p in procs if p["arm"] == a] for a in arms]
    all_pp = [v for sub in pp_trials for v in sub]
    ymin_pp, ymax_pp = 0.0, 385.0
    assert_all_within(all_pp, ymin_pp, ymax_pp, "Fig5b PP rate")

    ax_pp.bar(x, pp_meds, w, color=cols, alpha=0.86, edgecolor="white", lw=0.6, zorder=3)
    for i, vals in enumerate(pp_trials):
        jx = i + np.linspace(-0.11, 0.11, len(vals))
        ax_pp.scatter(jx, vals, color="#1A202C", s=15, zorder=5)
        ax_pp.text(i, max(vals) + 17, f"{pp_meds[i]:.1f}", ha="center", va="bottom",
                   fontsize=7.8, fontweight="bold", color=cols[i])
    ax_pp.set_xticks(x)
    ax_pp.set_xticklabels(labels, fontsize=7.9)
    ax_pp.set_ylabel("Prefill (tokens/s)")
    ax_pp.set_ylim(ymin_pp, ymax_pp)
    ax_pp.grid(axis="y")
    ax_pp.set_title("(b) Prefill (72,386 tokens)", loc="left")

    tg_meds = [expD["arm_summary"][a]["tg_rate_median"] for a in arms]
    tg_trials = [[p["tg_transition_s"] for p in procs if p["arm"] == a] for a in arms]
    all_tg = [v for sub in tg_trials for v in sub]
    ymin_tg, ymax_tg = 0.0, 37.5
    assert_all_within(all_tg, ymin_tg, ymax_tg, "Fig5c TG rate")

    ax_tg.bar(x, tg_meds, w, color=cols, alpha=0.86, edgecolor="white", lw=0.6, zorder=3)
    for i, vals in enumerate(tg_trials):
        jx = i + np.linspace(-0.11, 0.11, len(vals))
        ax_tg.scatter(jx, vals, color="#1A202C", s=15, zorder=5)
        ax_tg.text(i, max(vals) + 1.65, f"{tg_meds[i]:.1f}", ha="center", va="bottom",
                   fontsize=7.8, fontweight="bold", color=cols[i])
    ax_tg.set_xticks(x)
    ax_tg.set_xticklabels(labels, fontsize=7.9)
    ax_tg.set_ylabel("Decode (transitions/s)")
    ax_tg.set_ylim(ymin_tg, ymax_tg)
    ax_tg.grid(axis="y")
    ax_tg.set_title("(c) Decode (96 transitions)", loc="left")

    info = save_fig(fig, "fig5_expD_matched", fig_dir)
    info["assertions"] = {
        "n_processes": len(all_t),
        "internal_medians_s": [round(v, 3) for v in t_meds],
        "pp_medians": [round(v, 2) for v in pp_meds],
        "tg_medians": [round(v, 2) for v in tg_meds],
    }
    return info


# ---------------------------------------------------------------------------
# Figure S1 (Supplementary): Full 92-Process Campaign Timeline on Elapsed UTC
# ---------------------------------------------------------------------------
def build_figS1(d: dict[str, Any], fig_dir: pathlib.Path) -> dict[str, Any]:
    tl = d["timeline"]
    inv = d["invalid_expB_a1_utc_span"]
    assert len(tl) == 92

    # Split series at the invalid Exp B a1 gap so lines never draw across the archived gap!
    pre = [x for x in tl if x["elapsed_hr"] < inv["start_hr"]]
    post = [x for x in tl if x["elapsed_hr"] > inv["end_hr"]]

    def split_xy(key: str):
        xs = [x["elapsed_hr"] for x in pre] + [np.nan] + [x["elapsed_hr"] for x in post]
        ys = [x[key] for x in pre] + [np.nan] + [x[key] for x in post]
        return xs, ys

    hrs = [x["elapsed_hr"] for x in tl]
    kern_warp = [x["max_req_kernel_s"] if not x["arm"].startswith("llama_") else np.nan for x in tl]
    kern_llama = [x["max_req_kernel_s"] if x["arm"].startswith("llama_") else np.nan for x in tl]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(6.8, 5.55), sharex=True, gridspec_kw={"hspace": 0.24})

    exp_spans = []
    for exp_id, bg in [("Exp A", "#EBF5FB"), ("Exp B (a2)", "#EAFAF1"), ("Exp C", "#FEF9E7"), ("Exp D", "#FDEDEC")]:
        key = exp_id.split()[1]
        ehs = [x["elapsed_hr"] for x in tl if x["exp"] == key]
        exp_spans.append((exp_id, min(ehs) - 0.06, max(ehs) + 0.08, bg))

    for ax in (ax1, ax2, ax3):
        for _, s, e, bg in exp_spans:
            ax.axvspan(s, e, color=bg, alpha=0.65, zorder=0)
        ax.axvspan(inv["start_hr"], inv["end_hr"], facecolor="#E2E8F0", edgecolor=C_SLATE,
                   hatch="///", alpha=0.55, lw=0.6, zorder=1)

    # Top panel: First GPU sample vs peak GPU temp
    x1, y_first = split_xy("temp_first_sample_C")
    _, y_max = split_xy("temp_max_C")
    ax1.plot(x1, y_first, color=C_BLUE, lw=1.1, marker="o", markersize=2.6, label="First GPU sample")
    ax1.plot(x1, y_max, color=C_RED, lw=1.1, marker="o", markersize=2.6, label="Peak run GPU temp")
    ax1.axhline(43.0, color=C_SLATE, ls="--", lw=0.8, label="Gate ceiling (43 °C)")
    ax1.set_ylabel("GPU temperature (°C)")
    ax1.set_ylim(34, 84)
    ax1.grid(axis="y")
    for lbl, s, e, _ in exp_spans:
        ax1.text((s + e) / 2, 81.5, lbl, ha="center", va="top", fontsize=7.9, fontweight="bold", color=C_NAVY)
    ax1.text(
        (inv["start_hr"] + inv["end_hr"]) / 2, 57.5,
        f"Invalid Exp B a1\n({inv['processes']} archived,\n{inv['duration_min']:.0f} min)",
        ha="center", va="center", fontsize=7.5, color=C_SLATE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_SLATE, lw=0.6), zorder=6
    )
    ax1.set_title("Launch timeline  ·  92 retained processes and 36 excluded attempts",
                  loc="left", pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, fontsize=7.7,
               frameon=True, facecolor="white", edgecolor=C_GRAY)

    # Middle panel: Host RAM working set vs min available (legend in wide-open center band y=7..14!)
    x2, y_ws = split_xy("ws_max_gib")
    _, y_av = split_xy("avail_phys_min_gib")
    ax2.plot(x2, y_ws, color=C_NAVY, lw=1.1, marker="o", markersize=2.5, label="Peak working set")
    ax2.plot(x2, y_av, color=C_TEAL, lw=1.1, marker="o", markersize=2.5, label="Minimum free RAM")
    ax2.set_ylabel("Host RAM (GiB)")
    ax2.set_ylim(0, 26)
    ax2.grid(axis="y")
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.6,
               frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRAY)

    # Bottom panel: Max request kernel CPU seconds (legend cleanly above all bars at ylim=128!)
    for hr, kw in zip(hrs, kern_warp):
        if not np.isnan(kw):
            c = C_RED if kw >= 10.0 else C_BLUE
            ax3.vlines(hr, 0, kw, color=c, lw=1.8, zorder=3)
            ax3.scatter([hr], [kw], color=c, s=12, zorder=4)
    for hr, kl in zip(hrs, kern_llama):
        if not np.isnan(kl):
            ax3.vlines(hr, 0, kl, color=C_SLATE, lw=2.2, alpha=0.75, zorder=3)
            ax3.scatter([hr], [kl], color=C_SLATE, marker="s", s=16, zorder=4)
    ax3.plot([], [], color=C_BLUE, lw=2.0, label="Warp (<10 s)")
    ax3.plot([], [], color=C_RED, lw=2.0, label="Warp (≥10 s)")
    ax3.plot([], [], color=C_SLATE, lw=2.2, label="llama.cpp")
    ax3.axhline(5.0, color=C_ORANGE, ls="--", lw=0.8, label="5 s reference")

    max_k = max(x["max_req_kernel_s"] for x in tl)
    ax3.set_ylabel("Max Req Kernel CPU (s)")
    ax3.set_xlabel(f"Hours since p01 launch ({tl[0]['start_utc'][:19].replace('T',' ')} UTC)")
    ax3.set_xlim(-0.18, max(hrs) + 0.30)
    ax3.set_ylim(0, 128)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.grid(axis="y")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=4, fontsize=7.5,
               frameon=True, facecolor="white", framealpha=0.96, edgecolor=C_GRAY,
               columnspacing=0.8, handletextpad=0.35)

    info = save_fig(fig, "figS1_timeline", fig_dir)
    info["assertions"] = {
        "n_retained_processes": len(tl),
        "invalid_a1_span_hr": [round(inv["start_hr"], 3), round(inv["end_hr"], 3)],
        "max_elapsed_hr": round(max(hrs), 3),
        "max_req_kernel_s": round(max_k, 3),
    }
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate WarpDrive61 JSA Stage 2 figures.")
    ap.add_argument("--data", type=pathlib.Path, default=DEFAULT_DATA_PATH)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_FIG_DIR)
    args = ap.parse_args()

    d = json.loads(args.data.read_text(encoding="utf8"))

    manifest = {
        "data_source": str(args.data.name),
        "data_sha256": sha256_file(args.data),
        "matplotlib_version": matplotlib.__version__,
        "figures": {
            "fig1": build_fig1(d, args.out_dir),
            "fig2": build_fig2(d, args.out_dir),
            "fig3": build_fig3(d, args.out_dir),
            "fig4": build_fig4(d, args.out_dir),
            "fig5": build_fig5(d, args.out_dir),
            "figS1": build_figS1(d, args.out_dir),
        },
    }
    man_path = args.out_dir / "figure_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(f"Wrote {man_path} — all 6 vector figures + preview PNGs verified cleanly.")


if __name__ == "__main__":
    main()
