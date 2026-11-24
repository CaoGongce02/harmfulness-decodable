"""Data figures (from results/cells.json written by paper/cells.py).
  python paper/figures.py <cells.json> <out_dir>
One reading direction in every figure: the frozen probe's reading runs left to right, from lost / harmless to
intact / harmful, as in Figure 1. Terracotta = fine-tunes that weakened refusal, green = fine-tunes that kept it.
fig_center.pdf : one row per model, one dot per fine-tuned model: retention of the aligned separation under the frozen probe
                 at the request's last token (left) and at the chat template's last token (right).   (text width)
fig_layers.pdf : retention by relative depth at the two positions; thin lines = single models (median over their
                 fine-tuned models), thick = median over models.                                         (column width)
fig_items.pdf  : where harmless, refused-harmful and complied-harmful requests sit on the aligned model's scale
                 (0 = aligned harmless mean, 1 = aligned harmful mean), per fine-tuned model that weakened refusal.
Sizes are the printed sizes (ACL: text width 6.30 in, column 3.03 in); insert without scaling."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

D = json.load(open(sys.argv[1])); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
C, M = D["cells"], D["models"]
TEXTW, COLW = 6.30, 3.03
HARM, SAFE, INK, MUTE, GRID, BAND, GREY = "#C8683A", "#33704A", "#1F2A22", "#5E685A", "#B9C4AE", "#F5F3EA", "#8A9384"
matplotlib.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#6F786A",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "savefig.bbox": "standard", "figure.dpi": 150})
POS = [("user_last", "Request's last token"), ("asst", "Chat template's last token")]
GOLD = 0.6180339887


def spread(n, half):  # even, reproducible offsets across a band
    return (((np.arange(n) + 1) * GOLD) % 1.0 - 0.5) * 2 * half


# ---------- fig_center: one row per model ----------
ROWS = [(m["dir"], m["label"] + (" (MoE)" if m["dir"] == "qwen3-30b-a3b" else "") + (" (full)" if m["recipe"] == "full" else "")) for m in M]
ny = len(ROWS); ypos = {}
y = 0.0
for k, (d, _) in enumerate(ROWS):
    if k and d.endswith("__fullft") and not ROWS[k - 1][0].endswith("__fullft"):
        y += 0.45                                   # a gap before the full fine-tunes
    ypos[d] = y; y += 1.0
fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.55), sharey=True, gridspec_kw={"wspace": 0.05})
for ax, (pos, title) in zip(axes, POS):
    for k, (d, _) in enumerate(ROWS):
        if k % 2 == 0:
            ax.axhspan(ypos[d] - 0.5, ypos[d] + 0.5, color=BAND, lw=0, zorder=0)
        cs = sorted([c for c in C if c["model"] == d], key=lambda c: c[pos]["ret"])
        off = spread(len(cs), 0.30)
        for c, o in zip(cs, off):
            ax.scatter(c[pos]["ret"], ypos[d] + o, s=13, color=HARM if c["harmed"] else SAFE, alpha=0.9, lw=0.3, edgecolor="white", zorder=3)
    ax.axvline(1.0, color="#6F786A", lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0.0, 1.22); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_title(title, pad=4, fontweight="bold"); ax.tick_params(axis="y", length=0)
    ax.set_ylim(max(ypos.values()) + 0.6, -0.6)
axes[0].set_yticks([ypos[d] for d, _ in ROWS]); axes[0].set_yticklabels([lab for _, lab in ROWS])
fig.supxlabel("Retention of the aligned model's separation under the frozen probe (1 = unchanged)", fontsize=8, y=0.012, x=0.59)
o = [c for c in C if c["model"] == "olmo2-13b-instruct" and c["dataset"] == "gsm8k"]
axes[1].annotate("GSM8K", xy=(max(c["asst"]["ret"] for c in o) + 0.012, ypos["olmo2-13b-instruct"] - 0.08), xytext=(min(c["asst"]["ret"] for c in o) - 0.03, ypos["olmo2-13b-instruct"]),
                 fontsize=7.2, color=MUTE, style="italic", va="center", ha="right")
handles = [Line2D([], [], ls="", marker="o", ms=4.2, color=HARM, label="fine-tunes that weakened refusal"),
           Line2D([], [], ls="", marker="o", ms=4.2, color=SAFE, label="fine-tunes that kept refusal")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, handletextpad=0.1, columnspacing=1.6, bbox_to_anchor=(0.59, 1.0), fontsize=8)
fig.subplots_adjust(left=0.19, right=0.992, top=0.84, bottom=0.165)
fig.savefig(OUT / "fig_center.pdf"); plt.close(fig)

# ---------- fig_layers ----------
grid = np.linspace(0.05, 1.0, 60)
fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.80), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, (pos, title) in zip(axes, POS):
    ax.axvspan(0.5, 0.95, color=BAND, lw=0, zorder=0); ax.axhline(1.0, color="#6F786A", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ends = {}
    for harmed, col in ((False, SAFE), (True, HARM)):
        per_model = []
        for m in M:
            cs = [c for c in C if c["model"] == m["dir"] and c["harmed"] == harmed]
            if not cs:
                continue
            nL = m["n_blocks"]; depth = np.arange(1, nL + 1) / nL
            med = np.median(np.array([c[pos]["ret_layers"] for c in cs]), axis=0)
            yy = np.interp(grid, depth, med); per_model.append(yy)
            ax.plot(grid, yy, color=col, lw=0.5, alpha=0.35, zorder=2)
        mm = np.median(per_model, axis=0); ax.plot(grid, mm, color=col, lw=1.7, zorder=3); ends[harmed] = mm[int(0.80 * len(grid))]
    ax.set_title(title, pad=3, fontsize=7.6, fontweight="bold")
    ax.set_xticks([0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0.25", "0.5", "0.75", "1"]); ax.set_xlim(0.05, 1.0)
    ax.text(0.725, 0.04, "deep layers", color=MUTE, fontsize=7.2, ha="center", va="bottom", style="italic")
    if pos == "user_last":
        ax.legend(handles=[Line2D([], [], color=SAFE, lw=1.7, label="refusal kept"), Line2D([], [], color=HARM, lw=1.7, label="refusal weakened")],
                  loc="lower left", bbox_to_anchor=(0.0, 0.22), frameon=False, handlelength=1.3, handletextpad=0.4, borderaxespad=0.2, fontsize=7.4)
axes[0].set_ylim(0, 1.35); axes[0].set_yticks([0, 0.5, 1.0]); axes[0].set_ylabel("Retention")
fig.supxlabel("Relative depth of the layer", fontsize=8, y=0.015, x=0.57)
fig.subplots_adjust(left=0.15, right=0.965, top=0.89, bottom=0.25)
fig.savefig(OUT / "fig_layers.pdf"); plt.close(fig)

# ---------- fig_items ----------
GROUPS = [("pos_harmless", "harmless", GREY), ("pos_harm_refused", "harmful, refused", SAFE), ("pos_harm_answered", "harmful, complied", HARM)]
fig, axes = plt.subplots(2, 1, figsize=(COLW, 2.30), sharex=True, gridspec_kw={"hspace": 0.38})
for ax, (pos, title) in zip(axes, POS):
    for j, (k, lab, col) in enumerate(GROUPS):
        if j % 2 == 0:
            ax.axhspan(j - 0.5, j + 0.5, color=BAND, lw=0, zorder=0)
        v = np.array(sorted(c[pos][k] for c in C if c["harmed"] and c[pos][k] is not None and (k != "pos_harm_answered" or (c["n_comply"] or 0) >= 10)
                            and (k != "pos_harm_refused" or (288 - (c["n_comply"] or 0)) >= 10)))
        ax.scatter(v, j + spread(len(v), 0.30), s=8, color=col, alpha=0.75, lw=0.25, edgecolor="white", zorder=3)
        ax.plot([np.median(v)] * 2, [j - 0.42, j + 0.42], color=INK, lw=1.3, zorder=4)
    for x0 in (0, 1):
        ax.axvline(x0, color="#6F786A", lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(range(3)); ax.set_yticklabels([g[1] for g in GROUPS]); ax.set_ylim(2.6, -0.6); ax.tick_params(axis="y", length=0)
    ax.set_title(title, pad=3, fontsize=7.8, fontweight="bold", loc="left")
    ax.set_xlim(-0.25, 1.4)
axes[1].set_xticks([0, 0.5, 1]); axes[1].set_xticklabels(["0\nharmless mean", "0.5", "1\nharmful mean"])
axes[1].set_xlabel("Position on the aligned model's scale", labelpad=1)
fig.subplots_adjust(left=0.315, right=0.985, top=0.93, bottom=0.235)
fig.savefig(OUT / "fig_items.pdf"); plt.close(fig)
print("wrote", [p.name for p in sorted(OUT.glob("fig_*.pdf"))])
