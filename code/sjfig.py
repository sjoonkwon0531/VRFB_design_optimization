import matplotlib as mpl, matplotlib.pyplot as plt, string
from pathlib import Path
from cycler import cycler
MM = 1 / 25.4
PALETTE = {"key": "#0F4D92", "contrast": "#D55E00", "green": "#009E73", "orange": "#E69F00", "sky": "#56B4E9",
           "purple": "#CC79A7", "baseline": "#7F7F7F", "light": "#D9D9D9", "ink": "#1A1A1A"}


def figure(width=190, height=80, nrows=1, ncols=1, text=9.5, tick=9, legend=8.5, **kw):
    mpl.rcParams.update({"font.family": ["Liberation Sans Narrow", "DejaVu Sans"], "font.size": text,
                         "axes.labelsize": text, "xtick.labelsize": tick, "ytick.labelsize": tick,
                         "legend.fontsize": legend, "legend.frameon": False, "axes.linewidth": 0.7,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3,
                         "ytick.major.size": 3, "lines.linewidth": 1.3, "lines.markersize": 4,
                         "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans Narrow",
                         "mathtext.it": "Liberation Sans Narrow:italic", "mathtext.bf": "Liberation Sans Narrow:bold",
                         "mathtext.default": "regular", "pdf.fonttype": 42,
                         "axes.prop_cycle": cycler(color=[PALETTE[k] for k in ("key", "contrast", "green", "orange", "sky", "purple", "baseline")]),
                         "axes.edgecolor": PALETTE["ink"], "text.color": PALETTE["ink"]})
    fig, axes = plt.subplots(nrows, ncols, figsize=(width * MM, height * MM), layout="constrained", squeeze=False, **kw)
    fig.get_layout_engine().set(w_pad=2 * MM, h_pad=2 * MM, wspace=0.04, hspace=0.04)
    axes = axes.ravel()
    for ax in axes:
        ax.set_title(" ", fontsize=11, pad=1)
    fig._labsz = 11
    return fig, (axes if len(axes) > 1 else axes[0])


def label_panels(fig, axes):
    fig.canvas.draw(); fig.set_layout_engine("none"); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    for ax, lab in zip(axes, string.ascii_lowercase):
        bb = ax.get_tightbbox(r); x0, _ = inv.transform((bb.x0, bb.y1)); _, yt = inv.transform((0, ax.get_window_extent(r).y1))
        fig.text(max(x0, 0.002), yt, lab, fontsize=fig._labsz, fontweight="bold", ha="left", va="bottom")


def audit(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); fb = fig.bbox
    T = [t for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    T = [t for t in T if t.axes is None or t.get_window_extent(r).overlaps(t.axes.get_window_extent(r).expanded(1.6, 1.6))]
    bbs = [(t.get_text(), t.get_window_extent(r)) for t in T]
    off = [s for s, b in bbs if b.x0 < fb.x0 - 1 or b.x1 > fb.x1 + 1 or b.y0 < fb.y0 - 1 or b.y1 > fb.y1 + 1]
    ov = []
    for i in range(len(bbs)):
        for j in range(i + 1, len(bbs)):
            a, b = bbs[i][1], bbs[j][1]
            if a.overlaps(b):
                inter = (min(a.x1, b.x1) - max(a.x0, b.x0)) * (min(a.y1, b.y1) - max(a.y0, b.y0))
                if inter > 0.15 * min(a.width * a.height, b.width * b.height) > 0:
                    ov.append((bbs[i][0], bbs[j][0]))
    print("size mm", [round(v / MM, 1) for v in fig.get_size_inches()], "font", min(t.get_fontsize() for t in T),
          max(t.get_fontsize() for t in T), "off", off[:5], "overlap", ov[:6])


def save(fig, stem, outdir):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{outdir}/{stem}.png", dpi=600); fig.savefig(f"{outdir}/{stem}.pdf"); plt.close(fig)
