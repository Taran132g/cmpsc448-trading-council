"""Draw the council architecture figure (report/figures/architecture.png)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures" / "architecture.png"
BOXES = {  # name: (x, y, label)
    "data": (0.5, 4.2, "Market data at Friday close\n(anonymized asset, no dates)"),
    "trend": (-2.6, 3.0, "Trend analyst\nMAs, momentum, path"),
    "rev": (0.5, 3.0, "Mean-reversion analyst\nRSI, Bollinger z, stretch"),
    "macro": (3.6, 3.0, "Macro analyst\nVIX, rates, dollar, corr."),
    "bull": (-1.0, 1.8, "Bull researcher\ncase for LONG"),
    "bear": (2.0, 1.8, "Bear researcher\ncase for SHORT"),
    "pm": (0.5, 0.6, "Portfolio manager\nlong / short / flat + conviction"),
    "risk": (0.5, -0.6, "Risk manager\nsize 0-1 or veto (vol, drawdowns)"),
    "out": (0.5, -1.7, "Position for next week\n= direction x size"),
}
EDGES = [("data", "trend"), ("data", "rev"), ("data", "macro"), ("trend", "bull"), ("rev", "bull"),
         ("macro", "bull"), ("trend", "bear"), ("rev", "bear"), ("macro", "bear"), ("bull", "pm"),
         ("bear", "pm"), ("pm", "risk"), ("risk", "out")]


def main():
    fig, ax = plt.subplots(figsize=(7, 5.2))
    plt.rcParams.update({"font.family": "serif"})
    for x, y, label in BOXES.values():
        ax.add_patch(FancyBboxPatch((x - 1.35, y - 0.32), 2.7, 0.64, boxstyle="round,pad=0.02", fc="white", ec="k"))
        ax.text(x, y, label, ha="center", va="center", fontsize=7)
    for a, b in EDGES:
        (x1, y1, _), (x2, y2, _) = BOXES[a], BOXES[b]
        ax.annotate("", (x2, y2 + 0.34), (x1, y1 - 0.34), arrowprops=dict(arrowstyle="->", lw=0.7, color="0.3"))
    ax.annotate("analyst reports\nalso go to PM", (-2.9, 1.2), fontsize=6.5, color="0.3")
    ax.annotate("", (BOXES["pm"][0] - 1.35, 0.6), (-2.6, 2.68), arrowprops=dict(arrowstyle="->", lw=0.6,
                                                                              color="0.5", ls="--"))
    ax.set_xlim(-4.2, 5.2), ax.set_ylim(-2.2, 4.7), ax.axis("off")
    fig.tight_layout()
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200)


if __name__ == "__main__":
    main()
