"""The report's data figures, drawn from ../data (see extract.py) and the E1 metrics in experiments/timeshare.

    python3 plots.py            # writes ../*.pdf (and ../preview/*.png)

Style follows the InfiniAI template's figures: Liberation Sans at 7.5-8 pt, lab ink colors, left/bottom spines
only, bold panel letters, legends below. Series colors are the validated categorical slots (blue, orange, aqua,
yellow; light mode, all-pairs CVD-safe for three); every series is also named in the plot.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.patches import Patch, Rectangle       # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..")
DATA = os.path.join(FIG, "data")
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TEXTWIDTH = 6.69                                      # inches: letter paper minus the template's 2.3 cm margins

INK, SOFT, MUTED, LINE = "#1a1320", "#4a3f55", "#7a6f88", "#d9d0de"
WAIT = "#b4acbb"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # validated categorical order

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": "#b9b0bf", "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    "hatch.color": "#8f8698", "hatch.linewidth": 0.5,
})


def tint(hexcolor, a):
    """The color mixed with white (a = share of the color)."""
    r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(255 - (255 - v) * a) for v in (r, g, b))


def panel_letter(ax, s, x=-0.06, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=INK, va="bottom", ha="right")


def header(ax, title, stats, letter, x_letter, y_title=1.2, y_stats=1.06):
    """Bold title over a soft line of numbers, left-aligned with the plot; the panel letter to their left."""
    ax.text(0, y_title, title, transform=ax.transAxes, fontsize=8, fontweight="bold", color=INK, va="bottom")
    ax.text(0, y_stats, stats, transform=ax.transAxes, fontsize=7, color=SOFT, va="bottom")
    ax.text(x_letter, y_title, letter, transform=ax.transAxes, fontsize=9.5, fontweight="bold", color=INK,
            va="bottom", ha="right")


class MultiSwatch:
    """Legend swatch made of several colors side by side (one per lane)."""
    def __init__(self, colors):
        self.colors = colors


class MultiSwatchHandler:
    def legend_artist(self, legend, orig, fontsize, box):
        n, w, h = len(orig.colors), box.width, box.height
        for i, c in enumerate(orig.colors):
            box.add_artist(Rectangle((box.xdescent + i * w / n, box.ydescent), w / n, h, facecolor=c,
                                     edgecolor="none", transform=box.get_transform()))
        return Rectangle((0, 0), 0, 0, visible=False)


def save(fig, name):
    fig.savefig(os.path.join(FIG, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.02)
    os.makedirs(os.path.join(FIG, "preview"), exist_ok=True)
    fig.savefig(os.path.join(FIG, "preview", f"{name}.png"), bbox_inches="tight", pad_inches=0.02, dpi=170)
    plt.close(fig)
    print("wrote", name)


def load(name):
    return json.load(open(os.path.join(DATA, f"{name}.json")))


def union(iv):
    """Total length of a union of intervals."""
    tot, end = 0.0, None
    for a, b in sorted(iv):
        if end is None or a > end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot


def lane_data(d):
    """Per agent: waits, held intervals, job intervals, grading intervals (seconds)."""
    jobs_by_lease = {}
    for j in d["jobs"]:
        jobs_by_lease.setdefault(j["lease"], []).append(j)
    out = {a["key"]: {"wait": [], "held": [], "run": [], "grade": [], **a} for a in d["agents"]}
    for l in d["leases"]:
        o = out[l["agent"]]
        if l["granted"] is None:
            continue
        end = l["ended"]
        if l["verify"]:
            o["grade"].append((l["granted"], end))
            continue
        if l["granted"] - l["created"] > 1:
            o["wait"].append((l["created"], l["granted"]))
        o["held"].append((l["granted"], end))
        for j in jobs_by_lease.get(l["id"], []):
            s, e = max(j["started"], l["granted"]), min(j["ended"] if j["ended"] is not None else end, end)
            if e > s:
                o["run"].append((s, e))
    return out


def stats(lanes):
    held = sum(union(o["held"]) for o in lanes.values())
    run = sum(union(o["run"]) for o in lanes.values())
    return held, run


def draw_lanes(ax, rows, scale, xmax, bar_h=0.62):
    """rows: [(label, lane, color)] top to bottom. scale: seconds per x unit."""
    n = len(rows)
    for i, (label, o, color) in enumerate(rows):
        y = n - 1 - i
        for a, b in o["wait"]:
            ax.plot([a / scale, b / scale], [y, y], color=WAIT, lw=1.1, solid_capstyle="butt", zorder=1)
        for a, b in o["held"]:
            ax.add_patch(Rectangle((a / scale, y - bar_h / 2), (b - a) / scale, bar_h, facecolor=tint(color, 0.28),
                                   edgecolor="none", zorder=2))
        for a, b in o["run"]:
            ax.add_patch(Rectangle((a / scale, y - bar_h / 2), (b - a) / scale, bar_h, facecolor=color,
                                   edgecolor="none", zorder=3))
        for a, b in o["grade"]:
            ax.add_patch(Rectangle((a / scale, y - bar_h / 2), (b - a) / scale, bar_h, facecolor=tint(color, 0.16),
                                   edgecolor="#8f8698", hatch="//////", lw=0, zorder=3))
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color="#f1ecf3", lw=0.6)
    ax.set_axisbelow(True)


def legend_items(colors_labels, held_colors, wait=True, grade=True):
    """Legend handles and labels; the held swatch shows the lanes' own tints."""
    items = [(Patch(facecolor=c, edgecolor="none"), l) for c, l in colors_labels]
    items.append((MultiSwatch([tint(c, 0.28) for c in held_colors]), "GPU held, no job running"))
    if wait:
        items.append((Line2D([0], [0], color=WAIT, lw=1.4), "waiting for a GPU"))
    if grade:
        items.append((Patch(facecolor="white", edgecolor="#8f8698", hatch="//////", lw=0.4), "grading"))
    return [h for h, _ in items], [l for _, l in items]


# ---------------------------------------------------------------------------------------------- Figure 1: E4
def fig_hold_vs_share():
    runs = [("e4-hold", "Hold: each agent leases a GPU for its session"),
            ("e4-share", "Share (GPULake): agents submit short GPU jobs")]
    hcolor = {"Claude Code": SLOTS[0], "Codex": SLOTS[1]}
    fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 3.6), sharex=True, gridspec_kw={"hspace": 0.62})
    xmax = 0
    panels = []
    for name, title in runs:
        d = load(name)
        lanes = lane_data(d)
        order = sorted(lanes.values(), key=lambda o: (o["harness"] != "Claude Code",
                                                      min((w[0] for w in o["wait"] + o["held"]), default=0)))
        counters = {}
        rows = []
        for o in order:
            counters[o["harness"]] = counters.get(o["harness"], 0) + 1
            rows.append((f"{o['harness']} {counters[o['harness']]}", o, hcolor[o["harness"]]))
        end = max(b for o in lanes.values() for a, b in o["held"] + o["grade"])
        xmax = max(xmax, end / 60)
        panels.append((d, lanes, rows, title))
    for ax, (d, lanes, rows, title), letter in zip(axes, panels, "ab"):
        draw_lanes(ax, rows, 60, xmax * 1.01)
        held, run = stats(lanes)
        firsts = sorted(min(a for a, b in o["held"]) - min(w[0] for w in o["wait"] + o["held"])
                        for o in lanes.values() if o["held"])
        med = firsts[len(firsts) // 2 - 1] / 2 + firsts[len(firsts) // 2] / 2
        header(ax, title, f"GPU time held with no job running: {100 * (held - run) / held:.0f}%   ·   "
                          f"median wait for a first GPU: {med / 60:.1f} min", letter, -0.115)
    axes[1].set_xlabel("minutes since the first request")
    handles, labels = legend_items([(SLOTS[0], "Claude Code: job running"), (SLOTS[1], "Codex: job running")],
                                   SLOTS[:2])
    fig.legend(handles=handles, labels=labels, handler_map={MultiSwatch: MultiSwatchHandler()}, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05), handlelength=1.6, columnspacing=1.4)
    save(fig, "fig_hold_vs_share")


# ---------------------------------------------------------------------------------------------- E1 sweep
def fig_e1():
    rows = json.load(open(os.path.join(REPO, "experiments", "timeshare", "results", "e1-kernel", "metrics.json")))
    pol = [("hold", "hold (lease per session)", SLOTS[0], "o"), ("batch", "batch (job per GPU step)", SLOTS[1], "s"),
           ("submit", "submit (job, pipelined)", SLOTS[2], "D")]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.05), gridspec_kw={"wspace": 0.42})
    metrics = [("gpu_busy_pct", "GPU running jobs (% of run)", 1, (0, 105)),
               ("makespan_s", "time until all agents finish (min)", 1 / 60, (0, 36))]
    for ax, (key, ylabel, k, ylim), letter in zip(axes, metrics, "ab"):
        for p, label, color, mk in pol:
            pts = sorted((r["n"], r[key] * k) for r in rows if r["policy"] == p)
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=color, lw=1.6, marker=mk, ms=4.2, mec="white", mew=0.7, zorder=3, label=label)
            up = {("gpu_busy_pct", "submit"): 5, ("gpu_busy_pct", "batch"): -5, ("makespan_s", "batch"): 5,
                  ("makespan_s", "submit"): -5}.get((key, p), 0)
            ax.annotate(p, (xs[-1], ys[-1]), xytext=(5, up), textcoords="offset points", va="center", fontsize=7,
                        color=SOFT)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.set_xlim(0.85, 24)
        ax.set_ylim(*ylim)
        ax.set_xlabel("agents sharing one GPU")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#efe9f1", lw=0.6)
        ax.set_axisbelow(True)
        panel_letter(ax, letter, x=-0.17)
    axes[0].axhline(26, color=LINE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    axes[0].text(18.5, 29, "one agent's\nGPU share", fontsize=6.3, color=MUTED, ha="center", va="bottom")
    fig.legend(handles=[Line2D([0], [0], color=c, lw=1.6, marker=m, ms=4.2, mec="white", mew=0.7, label=l)
                        for _, l, c, m in pol], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2), columnspacing=2.2)
    save(fig, "fig_e1_sweep")


# ---------------------------------------------------------------------------------------------- long runs
def fig_long_runs():
    sb = load("sb27")
    r4 = load("run4")
    fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 4.0), gridspec_kw={"hspace": 0.95, "height_ratios": [1, 1]})

    # a: ServerBench 27B, four Codex agents, one H200
    lanes = lane_data(sb)
    order = sorted(lanes.values(), key=lambda o: -(o["reward"] or 0))
    rows = [(f"Codex {i + 1}", o, SLOTS[1]) for i, o in enumerate(order)]
    end = max(b for o in lanes.values() for a, b in o["held"] + o["grade"])
    draw_lanes(axes[0], rows, 3600, end / 3600 * 1.0)
    held = union([iv for o in lanes.values() for iv in o["held"] + o["grade"]])
    for i, o in enumerate(order):
        r = o["reward"]
        axes[0].text(1.008, 1 - (i + 0.5) / len(rows), f"{r:.2f}" if r else "grading lost",
                     transform=axes[0].transAxes, va="center", fontsize=7, color=SOFT)
    axes[0].text(1.008, 1.02, "reward", transform=axes[0].transAxes, fontsize=6.5, color=MUTED, va="bottom")
    header(axes[0], "ServerBench Qwen3.8-27B-INT4 server on one H200: four Codex agents, 8 h each",
           f"GPU leased {100 * held / end:.0f}% of the 12 h run   ·   SGLang scores 1.05", "a", -0.09)
    axes[0].set_xlabel("hours since the first request", labelpad=1)

    # b: four tasks, four Claude Code agents, one L40
    lanes = lane_data(r4)
    names = {"hy4-flash-fp8-moe": ("MoE kernel", 0.454, SLOTS[1]), "hy4-flash-dsa-indexer": ("DSA indexer", 0.076, SLOTS[0]),
             "imagegen-zimage-turbo": ("image (Z-Image)", 4.21, SLOTS[2]),
             "videogen-wan21-t2v": ("video (Wan2.1)", 4.53, SLOTS[3])}
    order = sorted(lanes.values(), key=lambda o: list(names).index(o["task"]))
    rows = [(names[o["task"]][0], o, names[o["task"]][2]) for o in order]
    end = max(b for o in lanes.values() for a, b in o["held"] + o["grade"])
    draw_lanes(axes[1], rows, 3600, end / 3600)
    held = union([iv for o in lanes.values() for iv in o["held"] + o["grade"]])
    for i, o in enumerate(order):
        axes[1].text(1.008, 1 - (i + 0.5) / len(rows), f"{o['reward']:.3g} ({names[o['task']][1]})",
                     transform=axes[1].transAxes, va="center", fontsize=7, color=SOFT)
    axes[1].text(1.008, 1.02, "reward (SGLang)", transform=axes[1].transAxes, fontsize=6.5, color=MUTED,
                 va="bottom")
    agents_end = max(b for o in lanes.values() for a, b in o["held"]) / 3600
    axes[1].axvline(agents_end, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=0)
    axes[1].text(agents_end + 0.04, 3.42, "agents stop,\ngraders run", fontsize=6.3, color=MUTED, va="top",
                 linespacing=1.1)
    header(axes[1], "Two kernel and two generation tasks on one L40: four Claude Code agents, 4 h each",
           f"GPU held {100 * held / end:.0f}% of the 5 h run   ·   kernel tasks first in the queue", "b", -0.09)
    axes[1].set_xlabel("hours since the first request", labelpad=1)
    handles, labels = legend_items([], SLOTS)
    handles.insert(0, MultiSwatch(SLOTS))
    labels.insert(0, "job running")
    fig.legend(handles=handles, labels=labels, handler_map={MultiSwatch: MultiSwatchHandler()}, loc="lower center",
               ncol=4, bbox_to_anchor=(0.5, -0.055), handlelength=2.2, columnspacing=1.6)
    save(fig, "fig_long_runs")


# ---------------------------------------------------------------------------------------------- E3: 8 servers, 1 GPU
def fig_e3():
    d = load("e3")
    lanes = lane_data(d)
    tasks = {"serve-ming-tts": "TTS", "serve-qwen35-2b": "Qwen"}
    hcolor = {"Claude Code": SLOTS[0], "Codex": SLOTS[1]}
    order = sorted(lanes.values(), key=lambda o: (list(tasks).index(o["task"]), o["harness"] != "Claude Code",
                                                  -(o["reward"] or 0)))
    counters, rows = {}, []
    for o in order:
        k = (o["task"], o["harness"])
        counters[k] = counters.get(k, 0) + 1
        rows.append((f"{tasks[o['task']]} · {o['harness']} {counters[k]}", o, hcolor[o["harness"]]))
    end = max(b for o in lanes.values() for a, b in o["held"] + o["grade"])
    t_end = end / 60

    fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, 3.25), sharex=True,
                             gridspec_kw={"hspace": 0.18, "height_ratios": [4.2, 1]})
    ax = axes[0]
    draw_lanes(ax, rows, 60, t_end)
    for i, o in enumerate(order):
        r = o["reward"]
        ax.text(1.008, 1 - (i + 0.5) / len(rows), f"{r:.0f}×" if r >= 100 else f"{r:.1f}×",
                transform=ax.transAxes, va="center", fontsize=7, color=SOFT)
    ax.text(1.008, 1.03, "vs. baseline", transform=ax.transAxes, fontsize=6.5, color=MUTED, va="bottom")
    ax.axhline(3.5, color=LINE, lw=0.6, zorder=0)
    held = union([iv for o in lanes.values() for iv in o["held"] + o["grade"]])
    waits = sorted((l["granted"] - l["created"]) / 60 for l in d["leases"]
                   if not l["verify"] and l["granted"] is not None)
    med = waits[len(waits) // 2 - 1] / 2 + waits[len(waits) // 2] / 2 if len(waits) % 2 == 0 else waits[len(waits) // 2]
    header(ax, "Eight agents build inference servers for two models on one H200",
           f"{len([l for l in d['leases'] if not l['verify']])} agent leases   ·   GPU leased {100 * held / end:.0f}% "
           f"of the run   ·   median wait for the GPU {med:.1f} min, max {waits[-1]:.1f} min", "a", -0.17,
           y_title=1.095, y_stats=1.03)

    # b: how many agents were waiting for the GPU
    ev = []
    for l in d["leases"]:
        if not l["verify"] and l["granted"] is not None and l["granted"] - l["created"] > 1:
            ev += [(l["created"] / 60, 1), (l["granted"] / 60, -1)]
    ev.sort()
    xs, ys, n = [0.0], [0], 0
    for t, k in ev:
        xs.append(t)
        ys.append(n)
        n += k
        xs.append(t)
        ys.append(n)
    xs.append(t_end)
    ys.append(n)
    b = axes[1]
    b.fill_between(xs, ys, color=tint(MUTED, 0.35), lw=0)
    b.plot(xs, ys, color=MUTED, lw=0.8)
    b.set_ylim(0, max(ys) + 0.6)
    b.set_yticks(range(0, max(ys) + 1, 2 if max(ys) > 4 else 1))
    b.set_ylabel("agents\nwaiting", labelpad=4, rotation=0, ha="right", va="center", fontsize=7)
    b.grid(axis="x", color="#f1ecf3", lw=0.6)
    b.set_axisbelow(True)
    b.set_xlim(0, t_end)
    b.set_xlabel("minutes since the first request", labelpad=1)
    b.text(-0.17, 1.0, "b", transform=b.transAxes, fontsize=9.5, fontweight="bold", color=INK, va="bottom",
           ha="right")
    print(f"e3: leased {100 * held / end:.1f}%, median wait {med:.2f} min, max {waits[-1]:.2f}, "
          f"max waiting {max(ys)}, run {t_end:.1f} min")
    handles, labels = legend_items([(SLOTS[0], "Claude Code: job running"), (SLOTS[1], "Codex: job running")],
                                   SLOTS[:2])
    fig.legend(handles=handles, labels=labels, handler_map={MultiSwatch: MultiSwatchHandler()}, loc="lower center",
               ncol=5, bbox_to_anchor=(0.5, -0.06), handlelength=1.6, columnspacing=1.4)
    save(fig, "fig_e3_servers")


if __name__ == "__main__":
    fig_hold_vs_share()
    fig_e1()
    fig_long_runs()
    fig_e3()
