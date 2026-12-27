"""Single-column figures of Section V (Figs. 4 to 9).

Input:  data/*.json, written by figure_data.py from the stored results.
Output: figures/fig4_year ... figures/fig9_states, each as .pdf (for LaTeX) and .png (for a look).
Usage:  python paper/figures.py [year days schemes difference response states]

Every figure is 3.5 in wide and placed in inches from the top-left corner, so that the font
sizes given here are the sizes in print.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

import style as S

HERE = Path(__file__).resolve().parent
WIDTH = 3.5
MINUS = "\u2212"
ORANGE_TEXT = "#b85f08"  # the orange of the bars is too light for small text
BLUE_TEXT = "#3c74b3"
DIVERGING = LinearSegmentedColormap.from_list(
    "change", ["#0c3263", "#1f5fa8", "#6f9bcb", "#c9d8e9", "#fafafa", "#f3d3c4", "#dd8a72", "#b83b33", "#6d0f16"])
DAYS = 363  # Jan 2 to Dec 30, 2018
SLOTS_PER_HOUR = 4


def load(name):
    return json.loads((HERE / "data" / f"{name}.json").read_text())


def signed(value):
    """Rounded value with its sign and a typographic minus."""
    return f"{value:+.0f}".replace("-", MINUS)


class Page:
    """One figure whose parts are placed in inches from the top-left corner."""

    TOP = 0.02  # white strip above the titles

    def __init__(self, height, width=WIDTH):
        self.height, self.width = height + self.TOP, width
        self.fig = plt.figure(figsize=(self.width, self.height))

    def _y(self, y):
        return 1 - (y + self.TOP) / self.height

    def ax(self, x, y, width, height):
        return self.fig.add_axes([x / self.width, self._y(y + height), width / self.width, height / self.height])

    def text(self, x, y, string, **kw):
        return self.fig.text(x / self.width, self._y(y), string, **kw)

    def title(self, x, string):
        return self.text(x, 0.095, string, fontsize=7.6, va="bottom")

    def line(self, x0, y0, x1, y1, **kw):
        self.fig.add_artist(plt.Line2D([x0 / self.width, x1 / self.width], [self._y(y0), self._y(y1)], **kw))

    def save(self, name, white=0.012):
        """Saves the page at full width, with the white strips above and below cut to `white` inches."""
        self.fig.set_dpi(400)
        self.fig.canvas.draw()
        rows = np.where((np.asarray(self.fig.canvas.buffer_rgba())[..., :3].min(axis=2) < 200).any(axis=1))[0] / 400
        top, bottom = max(0, rows[0] - white), min(self.height, rows[-1] + 1 / 400 + white)
        box = Bbox([[0, self.height - bottom], [self.width, self.height - top]])
        for suffix, dpi in ((".png", 400), (".pdf", 600)):
            self.fig.savefig(HERE / "figures" / f"{name}{suffix}", dpi=dpi, bbox_inches=box)
        plt.close(self.fig)
        print(f"{name}: {self.width} x {bottom - top:.2f} in")


def color_bar(page, image, x, y, height, ticks, labels=None):
    cax = page.ax(x, y, 0.045, height)
    bar = page.fig.colorbar(image, cax=cax, ticks=ticks)
    bar.outline.set_linewidth(0.4)
    cax.tick_params(size=1.2, labelsize=6.2, pad=0.8)
    cax.minorticks_off()
    if labels:
        cax.set_yticklabels(labels)


def thin_frame(ax):
    for spine in ax.spines.values():
        spine.set(visible=True, linewidth=0.45, color=S.GREY)


# ---------------------------------------------------------------- Fig. 4: the evaluation year
SLOTS_BEFORE, SLOTS_AFTER = 8, 36  # shown around the start of an event


def align_at_start(values, starts):
    """Columns: events; rows: slots relative to the start of the event (NaN outside the year)."""
    flat = np.asarray(values, float).reshape(-1)
    out = np.full((SLOTS_BEFORE + SLOTS_AFTER, len(starts)), np.nan)
    for column, start in enumerate(starts):
        first = start - SLOTS_BEFORE
        a, b = max(0, first), min(len(flat), start + SLOTS_AFTER)
        out[a - first:b - first, column] = flat[a:b]
    return out


def year():
    d = load("year")
    get = lambda key: np.array(d[key], float)
    event = get("event").reshape(-1)
    starts = [i for i in range(len(event)) if event[i] and (i == 0 or not event[i - 1])]
    assert len(starts) == DAYS

    exceedance = np.clip(get("pcc_none") - get("cap"), 0, None)
    load_change = get("load_prop") - get("pcc_none")  # without coordination the storage is idle
    maps = [
        (exceedance, S.REDS, PowerNorm(0.7, 0, 150), "Above the cap (kW)", "no coordination", [20, 100]),
        (get("sur_prop"), S.BLUES, PowerNorm(0.6, 0, 0.6), "Surcharge ($/kWh)", "proposed", [0.1, 0.5]),
        (load_change, DIVERGING, TwoSlopeNorm(0, -80, 80), "Load change (kW)", "proposed", [-50, 0, 50]),
    ]
    rows = [("viol_none", "no coordination", S.GREY), ("viol_storage", "storage only", S.GREY),
            ("viol_unst", "unstructured", ORANGE_TEXT), ("viol_prop", "proposed", S.BLUE)]

    map_h, gap, row_h, row_gap, top = 0.275, 0.035, 0.075, 0.012, 0.02
    left, right = 1.02, 0.27
    width = WIDTH - left - right
    page = Page(top + len(maps) * (map_h + gap) + len(rows) * (row_h + row_gap) + 0.13)

    first_day = np.datetime64(d["first_day"])
    month_starts = [0] + [i for i in range(1, DAYS) if (first_day + np.timedelta64(i, "D")).astype(object).day == 1]

    def month_axis(ax, ticks):
        thin_frame(ax)
        ax.set(xlim=(0, DAYS), xticks=month_starts[1:])
        ax.tick_params(axis="x", length=1.8 if ticks else 0, labelbottom=False)

    for i, (values, cmap, norm, line1, line2, ticks) in enumerate(maps):
        y = top + i * (map_h + gap)
        ax = page.ax(left, y, width, map_h)
        image = ax.imshow(align_at_start(values, starts), aspect="auto", cmap=cmap, norm=norm, interpolation="nearest",
                          extent=[0, DAYS, SLOTS_AFTER / SLOTS_PER_HOUR, -SLOTS_BEFORE / SLOTS_PER_HOUR], rasterized=True)
        ax.axhline(0, color=S.INK, lw=0.45)
        month_axis(ax, ticks=False)
        ax.set_yticks([0, 4, 8])
        ax.set_yticklabels(["0", "4", "8 h"])
        ax.tick_params(axis="y", length=1.6, labelsize=6.2, pad=1.2)
        page.text(0, y + map_h / 2 - 0.05, line1, fontsize=6.8, va="center")
        page.text(0, y + map_h / 2 + 0.06, line2, fontsize=6.4, va="center", color=S.GREY)
        color_bar(page, image, left + width + 0.035, y + 0.02, map_h - 0.04, ticks,
                  [f"{t:g}".replace("-", MINUS) for t in ticks])

    y0 = y = top + len(maps) * (map_h + gap)
    for key, label, color in rows:
        ax = page.ax(left, y, width, row_h)
        image = ax.imshow(get(key)[None], aspect="auto", cmap=S.REDS, norm=PowerNorm(0.6, 0, 400),
                          extent=[0, DAYS, 0, 1], interpolation="nearest", rasterized=True)
        month_axis(ax, ticks=key == rows[-1][0])
        ax.set_yticks([])
        page.text(left - 0.04, y + row_h / 2 + 0.004, label, fontsize=6.3, va="center", ha="right", color=color)
        y += row_h + row_gap
    page.text(0, y0 + 0.045, "kWh/d", fontsize=6.4, va="center")
    color_bar(page, image, left + width + 0.035, y0, y - row_gap - y0, [50, 300])
    for letter, a, b in zip("JFMAMJJASOND", month_starts, month_starts[1:] + [DAYS]):
        page.text(left + (a + b) / 2 / DAYS * width, y + 0.02, letter, ha="center", va="top", fontsize=6.4)
    page.save("fig4_year")


# ---------------------------------------------------------------- Fig. 5: two days
def days():
    data = load("days")
    heights, gap, top, bottom = (0.40, 0.31, 0.19), 0.035, 0.14, 0.25
    left, middle, right = 0.44, 0.255, 0.07
    width = (WIDTH - left - middle - right) / 2
    page = Page(top + sum(heights) + 2 * gap + bottom)
    tops = [top, top + heights[0] + gap, top + heights[0] + heights[1] + 2 * gap]
    edges, centers = np.arange(97) / SLOTS_PER_HOUR, np.arange(96) / SLOTS_PER_HOUR + 0.125
    close = lambda v: np.r_[v, v[-1]]  # repeats the last value for step plots

    for j, (key, title) in enumerate((("median", "(a) Median day"), ("p90", "(b) Day at the 90th percentile"))):
        day = data[key]
        without, imported, cap, storage, surcharge = (
            np.array(day[k], float) for k in ("pcc_none", "pcc_prop", "cap", "cess_prop", "sur_prop"))
        members = imported - storage - without
        begin, end = day["event_first_slot"] / SLOTS_PER_HOUR, (day["event_last_slot"] + 1) / SLOTS_PER_HOUR
        x = left + j * (width + middle)
        page.text(x - 0.01, top - 0.03, title, fontsize=7.6, va="bottom")
        ax_import, ax_change, ax_price = axes = [page.ax(x, y, width, h) for y, h in zip(tops, heights)]
        for ax in axes:
            ax.axvspan(begin, end, color=S.GREY_XL, lw=0)

        in_event = close((edges[:-1] >= begin) & (edges[:-1] < end))
        ax_import.fill_between(edges, close(cap), close(np.maximum(without, cap)), step="post", color=S.GREY_L, lw=0,
                               where=in_event)
        ax_import.step(edges, close(without), where="post", color=S.GREY, lw=0.8)
        ax_import.step(edges, close(imported), where="post", color=S.BLUE, lw=1.15)
        ax_import.plot([begin, end], [cap[day["event_first_slot"]]] * 2, color=S.INK, lw=0.9, ls=(0, (1.6, 1.0)))
        ax_import.set(ylim=(95, 365), yticks=[100, 200, 300])

        for side in (lambda v: np.clip(v, 0, None), lambda v: np.clip(v, None, 0)):
            ax_change.bar(centers, side(storage), 0.25, color=S.GREY_M, lw=0)
            ax_change.bar(centers, side(members), 0.25, bottom=side(storage), color=S.BLUE_M, lw=0)
        ax_change.axhline(0, color=S.INK, lw=0.5)
        ax_change.set(ylim=(-118, 88), yticks=[-100, 0])
        ax_change.set_yticklabels([MINUS + "100", "0"])

        ax_price.fill_between(edges, 0, close(surcharge), step="post", color=S.BLUE_L, lw=0)
        ax_price.step(edges, close(surcharge), where="post", color=S.BLUE, lw=0.9)
        ax_price.set(ylim=(0, 0.36), yticks=[0, 0.3])
        ax_price.set_yticklabels(["0", "0.3"])
        ax_price.set_xlabel("Time of day (h)", labelpad=1, fontsize=6.8)

        for ax in axes:
            ax.set(xlim=(12, 24), xticks=[12, 15, 18, 21, 24])
            ax.tick_params(axis="y", labelsize=6.2, pad=1.4, length=1.8)
            ax.tick_params(axis="x", labelbottom=ax is ax_price, labelsize=6.4, pad=1.2, length=1.8)

        if j == 0:
            for y, h, label in zip(tops, heights, ("Import\n(kW)", "Change\n(kW)", "$/kWh")):
                page.text(0.105, y + h / 2, label, rotation=90, ha="center", va="center", fontsize=6.3, linespacing=0.95)
            ax_import.text(12.2, 330, "proposed", color=S.BLUE, fontsize=6.4, va="center")
            ax_import.text(20.0, 290, "no coord.", color=S.GREY, fontsize=6.4, va="center")
            ax_import.text(18.75, 128, "cap", fontsize=6.4, va="center")
            ax_change.text(12.15, 50, "storage", color=S.GREY, fontsize=6.3, va="center")
            ax_change.text(12.15, -55, "members", color=BLUE_TEXT, fontsize=6.3, va="center")
    page.save("fig5_days")


# ---------------------------------------------------------------- Fig. 6: all schemes
def schemes():
    runs = load("schemes")["rows"]

    def metrics(scheme, stage=None, margin=None, states=None):
        """Violation, social cost, surcharges paid (means) and largest exceedance over the three replications."""
        sel = [r for r in runs if (r["scheme"], r["stage"], r["margin"], r["states"]) == (scheme, stage, margin, states)]
        assert len(sel) == 3
        mean = lambda key: float(np.mean([r[key] for r in sel]))
        return mean("viol_kWh_d"), mean("social_usd_d"), mean("paid_usd_d"), max(r["largest_kW"] for r in sel)

    plain, light = (S.GREY_L, S.GREY), {"proposed": (S.BLUE_L, S.BLUE), "unstructured": (S.ORANGE_L, S.ORANGE)}
    full = {"proposed": (S.BLUE, S.BLUE), "unstructured": (S.ORANGE, S.ORANGE)}
    rows = [  # label, colors, group, run
        ("No coordination", plain, 0, ("none",)),
        ("Storage only", plain, 0, ("storage",)),
        ("Uniform surcharge", plain, 0, ("uniform",)),
        ("Own-slot response", plain, 1, ("own_slot", "pre", 10)),
        ("Fixed linear response", plain, 1, ("fixed_linear", "pre", 10)),
        ("Penalty", plain, 1, ("penalty", "pre", 10)),
        ("Unstructured", light["unstructured"], 1, ("unstructured", "pre", 10)),
        ("Proposed", light["proposed"], 1, ("proposed", "pre", 10)),
        ("Unstructured", full["unstructured"], 2, ("unstructured", "adapted", 10, "induced")),
        ("Proposed", full["proposed"], 2, ("proposed", "adapted", 10, "induced")),
    ]
    columns = [  # name, unit, value of the longest bar, its length, number format
        ("Violation", "kWh/d", 157, 0.56, lambda v: f"{v:.1f}" if v < 100 else f"{v:.0f}"),
        ("Social cost", "+ %", 5.03, 0.58, lambda v: f"{v:.1f}" if v else "0"),
        ("Surcharges", "\\$/d", 588, 0.56, lambda v: f"{v:.0f}"),
        ("Exceedance", "largest, kW", 168, 0.54, lambda v: f"{v:.0f}"),
    ]
    base_cost = metrics("none")[1]
    values = []
    for *_, run in rows:
        violation, cost, paid, largest = metrics(*run)
        values.append((violation, 100 * (cost / base_cost - 1), paid, largest))

    height, top, left = 1.36, 0.205, 1.14
    page, body = Page(height), height - 0.215
    ys = [-(i + 0.35 * group) for i, (_, _, group, _) in enumerate(rows)]
    low, high = min(ys) - 0.5, 0.5
    inches = lambda y: top + (high - y) / (high - low) * body
    column_w = (WIDTH - left) / len(columns)
    last = len(rows) - 1

    for j, (name, unit, longest, share, fmt) in enumerate(columns):
        x = left + j * column_w
        ax = page.ax(x, top, column_w, body)
        ax.set(xlim=(0, 1), ylim=(low, high), xticks=[], yticks=[])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set(color=S.GREY_M, linewidth=0.6)
        page.text(x, 0.09, name, fontsize=6.8, va="bottom")
        page.text(x, 0.19, unit, fontsize=6.2, va="bottom", color=S.GREY)
        for i, (y, (_, (face, edge), _, _)) in enumerate(zip(ys, rows)):
            length = values[i][j] / longest * share
            if length > 0:
                ax.add_patch(Rectangle((0, y - 0.33), length, 0.66, fc=face, ec=edge, lw=0.5, zorder=3))
            ax.text(length + 0.035, y - 0.03, fmt(values[i][j]), va="center", ha="left", fontsize=6.8,
                    fontweight="bold" if i == last else "normal")
    for i, (y, (label, (_, edge), _, _)) in enumerate(zip(ys, rows)):
        page.text(left - 0.045, inches(y - 0.03), label, ha="right", va="center", fontsize=6.8,
                  color={S.BLUE: S.BLUE, S.ORANGE: ORANGE_TEXT}.get(edge, S.INK),
                  fontweight="bold" if i == last else "normal")
    for first, final, stage, shift in ((3, 7, "pretrained", 0), (8, 9, "adapted", 0.045)):
        page.line(0.125, inches(ys[first] + 0.4), 0.125, inches(ys[final] - 0.4), color=S.GREY_M, lw=0.8)
        page.text(0.1, (inches(ys[first]) + inches(ys[final])) / 2 - shift, stage, rotation=90, ha="right", va="center",
                  fontsize=6.2, color=S.GREY)
    page.save("fig6_schemes")


# ---------------------------------------------------------------- Fig. 7: proposed minus unstructured
def difference():
    groups = load("difference")["rows"]
    get = lambda group, label: next(r for r in groups if r["group"] == group and r["label"] == label)
    overall = get("overall", "mean of margins")
    robustness = {r["label"]: r for r in groups if r["group"] == "answers"}
    by_setting = [  # label, result, block
        ("All margins", overall, 0), ("Margin 5 kW", get("margin", "5"), 0), ("10 kW", get("margin", "10"), 0),
        ("15 kW", get("margin", "15"), 0), ("Exact answers", get("stage", "pretrained, m = 10"), 1),
        *((label, robustness.get(label), 1) for label in ("Error 10 %", "Error 20 %", "Rule followers"))]
    terciles = [("curtail", ("20\u201326 %", "26\u201330 %", "30\u201335 %")),
                ("temp", ("9\u201319 \u00b0C", "19\u201329 \u00b0C", "29\u201339 \u00b0C")),
                ("start", ("12\u201314 h", "14\u201316 h", "16\u201320 h"))]
    by_day = [(label, get(group, part), block) for block, (group, labels) in enumerate(terciles)
              for label, part in zip(labels, ("low", "medium", "high"))]

    top, body = 0.14, 0.98
    page = Page(top + body + 0.27)
    panels = [  # x, width of the labels, width of the axis, rows, space between blocks, title
        (0, 0.80, 0.60, by_setting, 0.55, "(a) By setting"),
        (1.76, 0.90, 0.58, by_day, 0.4, "(b) By type of day")]
    for x, label_w, width, rows, space, title in panels:
        page.title(x, title)
        ax = page.ax(x + label_w, top, width, body)
        inside = ax.get_yaxis_transform()
        ys = [-(i + space * block) for i, (_, _, block) in enumerate(rows)]
        ax.axvspan(overall["pct_lo"], overall["pct_hi"], color=S.BLUE_XL, lw=0, zorder=0)
        ax.axvline(0, color=S.INK, lw=0.7, zorder=1)
        for y, (label, result, _) in zip(ys, rows):
            main = result is overall
            weight = "bold" if main else "normal"
            ax.text(-0.04, y, label, transform=inside, ha="right", va="center", fontsize=6.6, fontweight=weight)
            ax.plot([result["pct_lo"], result["pct_hi"]], [y, y], color=S.BLUE, lw=2.0 if main else 1.0,
                    solid_capstyle="round", zorder=3)
            ax.plot([result["pct"]], [y], marker="D" if main else "o", ms=4.2 if main else 3.2,
                    mfc=S.BLUE if main else "white", mec=S.BLUE, mew=0.9, zorder=4)
            ax.text(1.05, y, signed(result["pct"]), transform=inside, ha="left", va="center", fontsize=6.6, fontweight=weight)
        ends = [r[1][k] for r in rows if r[1] for k in ("pct_lo", "pct_hi")]
        ax.set(ylim=(min(ys) - 0.55, 0.55), xlim=(min(-54, min(ends) - 3), max(8, max(ends) + 3)), yticks=[], xticks=[-50, -25, 0])
        ax.set_xticklabels([MINUS + "50", MINUS + "25", "0"])
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.tick_params(axis="x", pad=1.3, labelsize=6.4, length=1.8)
        ax.set_xlabel("Difference in violation (%)", labelpad=1, fontsize=6.8)

        block_ys = lambda block: [y for y, row in zip(ys, rows) if row[2] == block]
        if rows is by_setting:
            bar = -(label_w - 0.125) / width
            for block, name in enumerate(("adapted", "pretrained")):
                yy = block_ys(block)
                ax.plot([bar, bar], [min(yy) - 0.35, max(yy) + 0.35], transform=inside, color=S.GREY_M, lw=0.8, clip_on=False)
                ax.text(bar - 0.03 / width, np.mean(yy), name, transform=inside, rotation=90, ha="right", va="center",
                        fontsize=6.2, color=S.GREY)
        else:
            for block, name in enumerate(("Curtailment\nratio", "Highest\ntemperature", "Event\nstart")):
                yy = block_ys(block)
                ax.text(-1.11, np.mean(yy), name, transform=inside, ha="center", va="center", fontsize=6.2, color=S.GREY,
                        linespacing=1.0)
                ax.plot([-0.725, -0.725], [min(yy) - 0.35, max(yy) + 0.35], transform=inside, color=S.GREY_M, lw=0.7,
                        clip_on=False)
    page.save("fig7_difference")


# ---------------------------------------------------------------- Fig. 8: predicted response and forecast error
def response():
    height = 1.345
    page = Page(height)

    # (a) mean change of the load in each slot when one slot is raised
    data = load("response")
    left, top, width, tall, gap_x, gap_y = 0.27, 0.245, 0.70, 0.365, 0.07, 0.135
    page.title(0, "(a) Response to one raised slot")
    models = [("members", "Members", S.INK), ("proposed_pre", "Proposed", S.BLUE),
              ("unstructured_pre", "Unstructured", ORANGE_TEXT), ("penalty_pre", "Penalty", S.GREY)]
    for i, (key, name, color) in enumerate(models):
        row, column = divmod(i, 2)
        x, y = left + column * (width + gap_x), top + row * (tall + gap_y)
        ax = page.ax(x, y, width, tall)
        image = ax.imshow(np.array(data[key]["mat"], float), aspect="auto", cmap=DIVERGING, norm=TwoSlopeNorm(0, -10, 10),
                          extent=[-0.5, 31.5, 23.5, -0.5], interpolation="nearest", rasterized=True)
        thin_frame(ax)
        ax.set(xticks=[0, 15, 30], yticks=[0, 20])
        ax.tick_params(length=1.6, labelsize=6.2, pad=1.0, labelbottom=row == 1, labelleft=column == 0)
        rises = 100 * (np.array(data[key]["total"], float) > 0.1).mean()  # share of raises, total up by over 0.1 kWh
        page.text(x, y - 0.02, name, fontsize=6.4, va="bottom", color=color)
        page.text(x + width, y - 0.02, f"{rises:.0f} %" if rises >= 1 or rises == 0 else f"{rises:.1f} %", fontsize=6.2,
                  va="bottom", ha="right", color=S.RED if rises > 1 else S.GREY)
    page.text(0.055, top + tall + gap_y / 2, "Raised slot", rotation=90, ha="center", va="center", fontsize=6.6)
    page.text(left + width + gap_x / 2, height - 0.025, "Slot", ha="center", va="bottom", fontsize=6.6)
    x = left + 2 * width + gap_x + 0.05
    color_bar(page, image, x, top + 0.1, 2 * tall + gap_y - 0.2, [-10, -5, 0, 5, 10],
              [MINUS + "10", MINUS + "5", "0", "5", "10"])
    page.text(x, top + 0.075, "kW", fontsize=6.3, va="bottom")

    # (b) share of the slots with an error above a given value
    runs = load("errors")["rows"]
    x = 2.49
    page.title(x - 0.27, "(b) Large forecast errors")
    ax = page.ax(x, 0.15, WIDTH - x - 0.06, height - 0.15 - 0.27)
    errors, share = np.arange(-60, 60, 0.5), {}
    for model, color, marker in (("unstructured", S.ORANGE, "s"), ("proposed", S.BLUE, "o")):
        sel = [r for r in runs if r["model"] == model]
        counts = np.sum([np.array(r["hist"], float) for r in sel], 0)
        beyond = sum(r["above"] for r in sel)  # errors above the last bin
        share[model] = 100 * (counts[::-1].cumsum()[::-1] + beyond) / sum(r["n_slots"] for r in sel)
        ax.plot(errors, share[model], color=color, lw=1.2)
        for margin in (5, 10, 15):
            at = [r for r in sel if r["margin"] == margin]
            ax.plot(margin, 100 * sum(r["n_error_above_margin"] for r in at) / sum(r["n_slots"] for r in at), marker,
                    ms=3.2, mfc="white", mec=color, mew=0.9, zorder=5)
    ax.fill_between(errors, share["proposed"], share["unstructured"], where=errors >= 3, color=S.ORANGE_L, lw=0, alpha=0.7,
                    zorder=1)
    for margin in (5, 10, 15):
        ax.axvline(margin, color=S.GREY_M, lw=0.5, ls=(0, (2, 1.5)), zorder=0)
    ax.set(yscale="log", xlim=(0, 30), ylim=(0.12, 45), xticks=[0, 5, 10, 15, 20, 30], yticks=[0.3, 1, 3, 10, 30])
    ax.set_yticklabels(["0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.tick_params(length=1.8, labelsize=6.4, pad=1.2)
    ax.set_xlabel("Forecast error (kW)", labelpad=1, fontsize=6.8)
    ax.set_ylabel("Share of slots (%)", labelpad=1, fontsize=6.8)
    ax.text(17.5, 3.6, "unstructured", color=ORANGE_TEXT, fontsize=6.4)
    ax.text(4.5, 0.42, "proposed", color=S.BLUE, fontsize=6.4, bbox=dict(fc="white", ec="none", pad=0.4))
    page.save("fig8_response")


# ---------------------------------------------------------------- Fig. 9: computation and training states
def states():
    height = 1.26
    page = Page(height)
    body = height - 0.15 - 0.27

    # (b) both adaptations start from the pretrained model
    runs = load("states")["rows"]
    page.title(1.64, "(b) States used for training")
    ax = page.ax(1.91, 0.15, WIDTH - 1.91 - 0.05, body)
    trainings = ("pretrained", "adapted_no_surcharge", "adapted_induced")
    for model, color, tint, marker in (("unstructured", S.ORANGE, S.ORANGE_L, "s"), ("proposed", S.BLUE, S.BLUE_L, "o")):
        faces, means = ("white", tint, color), []
        for training, face in zip(trainings, faces):
            sel = [r for r in runs if r["model"] == model and r["training"] == training]
            error, violation = [r["err_after_surcharge_kW"] for r in sel], [r["viol_kWh_d"] for r in sel]
            means.append((np.mean(error), np.mean(violation)))
            ax.scatter(error, violation, s=5, marker=marker, fc=face, ec=color, lw=0.45, alpha=0.8, zorder=2)
        for target, bend, line_w in ((1, 0.0, 0.8), (2, 0.16, 1.1)):
            ax.annotate("", means[target], means[0], zorder=3, arrowprops=dict(
                arrowstyle="-|>,head_width=0.13,head_length=0.26", connectionstyle=f"arc3,rad={bend}", color=color,
                lw=line_w, shrinkA=2.6, shrinkB=2.6))
        for (error, violation), face in zip(means, faces):
            ax.plot(error, violation, marker=marker, ms=4.8, mfc=face, mec=color, mew=0.9, zorder=5, ls="none")
    ax.set(xlim=(6.8, 13.4), ylim=(1.8, 6.6), xticks=[8, 10, 12], yticks=[2, 4, 6])
    ax.grid()
    ax.tick_params(length=1.8, labelsize=6.4, pad=1.2)
    ax.set_xlabel("Forecast error after a surcharge (kW)", labelpad=1, fontsize=6.8)
    ax.set_ylabel("Violation (kWh/d)", labelpad=1, fontsize=6.8)
    for i, (face, label) in enumerate((("white", "pretrained"), (S.GREY_L, "adapted, no surcharges"),
                                       (S.GREY, "adapted, induced states"))):
        y = 6.38 - i * 0.53
        ax.plot(7.05, y, "o", ms=3.2, mfc=face, mec=S.GREY, mew=0.7, clip_on=False)
        ax.text(7.28, y - 0.02, label, fontsize=6.0, va="center")
    ax.text(8.15, 2.2, "proposed", color=S.BLUE, fontsize=6.2, va="center")
    ax.text(10.65, 3.3, "unstructured", color=ORANGE_TEXT, fontsize=6.2, va="center")

    # (a) decisions that did not finish count as infinitely long, so the grey curve ends below 100 %
    search = load("work")
    page.title(0, "(a) Work per decision")
    ax = page.ax(0.28, 0.15, 1.17, body)
    for key, color, label, at, offset, side in (("evals_plain", S.GREY, "without\njumps", (1900, 22), 0.8, "right"),
                                                ("evals_jump", S.BLUE, "with\njumps", (36, 62), 1.25, "left")):
        work = np.sort([np.inf if v is None else v for v in search[key]])
        done = work[np.isfinite(work)]
        percent = np.arange(1, len(done) + 1) / len(work) * 100
        median = np.median(work)
        ax.step(np.r_[done[0], done], np.r_[0, percent], where="post", color=color, lw=1.2)
        ax.plot(median, 50, "o", ms=3.6, mfc="white", mec=color, mew=1, zorder=5)
        ax.text(*at, label, color=color, fontsize=6.4, va="center", linespacing=0.95)
        ax.text(median * offset, 50, f"{median:.0f}", fontsize=6.4, va="center", ha=side, color=color)
    ax.set(xscale="log", xlim=(25, 9000), ylim=(0, 102), yticks=[0, 50, 100], xticks=[100, 1000])
    ax.set_xticklabels(["100", "1000"])
    ax.grid(axis="y")
    ax.tick_params(length=1.8, labelsize=6.4, pad=1.2)
    ax.tick_params(axis="x", which="minor", length=1.1)
    ax.set_xlabel("Batched model evaluations", labelpad=1, fontsize=6.8)
    ax.set_ylabel("Decisions (%)", labelpad=1, fontsize=6.8)
    page.save("fig9_states")


FIGURES = {"year": year, "days": days, "schemes": schemes, "difference": difference, "response": response,
           "states": states}

if __name__ == "__main__":
    print("font:", S.use())
    (HERE / "figures").mkdir(exist_ok=True)
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
