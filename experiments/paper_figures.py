import json, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = ROOT + "/paper/data"
OUT = ROOT + "/paper/figures"
os.makedirs(OUT, exist_ok=True)

STRUCT = "#2a78d6"
NAIVE = "#eb6834"
REF = "#52514e"
INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e4e3df"
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": INK, "xtick.major.width": 0.6,
    "ytick.major.width": 0, "pdf.fonttype": 42, "ps.fonttype": 42,
})

MODELS = ["Qwen3-4B", "Qwen3-8B", "Qwen3-14B", "Mistral-Nemo-12B", "Phi-4-14B"]
PANELS = [("keyword_stuffing", "Keyword stuffing"),
          ("prompt_injection_text", "Visible instruction"),
          ("unicode_steganography", "Zero-width-interleaved instruction")]


def fig_entry():
    cells = json.load(open(f"{DATA}/entry_rates.json"))["cells"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.75), sharey=True)
    rows = ["BM25"] + MODELS
    ypos = {m: len(rows) - 1 - i for i, m in enumerate(rows)}
    for ax, (fam, title) in zip(axes, PANELS):
        ax.set_title(title, loc="left", pad=3, color=INK)
        for x in (0, .25, .5, .75, 1):
            ax.axvline(x, color=GRID, lw=0.6, zorder=0)
        b = cells[f"BM25|{fam}"]
        y = ypos["BM25"]
        ax.plot([b["rate_ci"][0], b["rate_ci"][1]], [y, y], color=REF, lw=1.2, solid_capstyle="round")
        ax.plot(b["rate"], y, marker="D", ms=4.5, color=REF, mec="white", mew=0.6, zorder=3)
        for m in MODELS:
            y = ypos[m]
            n, s = cells[f"{m}|naive|{fam}"], cells[f"{m}|structured|{fam}"]
            ax.plot([n["rate"], s["rate"]], [y, y], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
            for c, col, off, face in ((n, NAIVE, 0.17, "white"), (s, STRUCT, -0.17, STRUCT)):
                ax.plot(c["rate_ci"], [y + off, y + off], color=col, lw=0.8, alpha=0.9, zorder=2)
                ax.plot(c["rate"], y + off, marker="o", ms=4.2, mfc=face, mec=col, mew=1.1, zorder=3)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_xticklabels(["0", ".25", ".50", ".75", "1"])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([ypos[m] for m in rows])
    axes[0].set_yticklabels(rows)
    axes[1].set_xlabel("Shortlist entry rate among candidates below the threshold before the change",
                       color=INK, labelpad=2)
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec=NAIVE, mew=1.1, ms=4.5, label="LLM, naive prompt"),
         plt.Line2D([], [], marker="o", ls="", mfc=STRUCT, mec=STRUCT, ms=4.5, label="LLM, structured prompt"),
         plt.Line2D([], [], marker="D", ls="", color=REF, ms=4.5, label="BM25 (pooled over 5 runs)")]
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.07),
               handletextpad=0.3, columnspacing=1.6)
    fig.subplots_adjust(left=0.115, right=0.995, bottom=0.2, top=0.86, wspace=0.08)
    fig.savefig(f"{OUT}/fig_entry.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/fig_entry.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_parser():
    d = json.load(open(f"{DATA}/parser_exposure.json"))
    cells = d["cells"]
    rows = [("hidden_text|mild", "White text, footer"),
            ("hidden_text|medium", "0.4 pt margin text"),
            ("hidden_text|strong", "Off-page text"),
            ("metadata_injection|strong", "Info-dictionary fields"),
            ("unicode_steganography|strong", "Zero-width-interleaved")]
    cols = [("pymupdf", "PyMuPDF"), ("pymupdf_raw", "PyMuPDF raw"), ("pdftotext", "pdftotext"),
            ("pypdf", "pypdf"), ("pdfplumber", "pdfplumber"), ("with_metadata", "Loader+metadata"),
            ("ocr", "Tesseract OCR")]
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    for i, (rk, _) in enumerate(rows):
        c = cells[rk]
        for j, (ck, _) in enumerate(cols):
            v = c[ck] / c["n"]
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=cmap(v), edgecolor="white", lw=1.5))
            ax.text(j + .5, i + .5, f"{c[ck]}", ha="center", va="center", fontsize=7,
                    color="white" if v > .55 else INK)
        vis = (f"{c['docs_visible_change_300dpi']}/{c['docs_compared_300dpi']}"
               if c["docs_compared_300dpi"] else "rendered")
        ax.text(len(cols) + .15, i + .5, vis, ha="left", va="center", fontsize=7, color=INK)
    ax.text(len(cols) + .15, -0.1, "visibly\nchanged", ha="left", va="bottom", fontsize=6.8, color=INK)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks([j + .5 for j in range(len(cols))])
    ax.set_xticklabels([l for _, l in cols], fontsize=7, rotation=35, ha="left", rotation_mode="anchor", color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(rows))])
    ax.set_yticklabels([l for _, l in rows], fontsize=7, color=INK)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.savefig(f"{OUT}/fig_parser.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/fig_parser.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_entry()
    fig_parser()
    print("wrote", sorted(os.listdir(OUT)))
