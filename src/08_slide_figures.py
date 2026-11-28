# AI note: this script was written with AI assistance (Claude).
"""
Step 8 (slides only): dark versions of the charts for the slide deck, in the team deck's colors.
Uses only files saved by the other steps (no model is refit). Each chart is drawn at the size it fills on the slide,
so 1 point of chart text = 1 point on the slide.

Reads   data/clean.csv, results/*.csv / *.json
Writes  figures/slides/*.png
Run from the top folder of the repo, after steps 1-7:   python src/08_slide_figures.py      (about 15 seconds)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

OUT = os.path.join("figures", "slides")
os.makedirs(OUT, exist_ok=True)
NIGHT, EDGE, LIGHT, DIM, WHITE = "#0a0a0f", "#2a2a3a", "#c8c8d8", "#8a8aa0", "#ececf4"
YELLOW, CYAN, RED = "#fcee0a", "#02d7f2", "#ff003c"
plt.rcParams.update({"text.color": WHITE, "axes.labelcolor": LIGHT, "xtick.color": LIGHT, "ytick.color": LIGHT,
                     "axes.edgecolor": DIM, "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.labelsize": 9.5, "legend.fontsize": 9})
FULL, HALF = (8.56, 3.0), (5.5, 3.1)
NAMES = {"hours_played": "Hours played", "review_words": "Review length", "days_since_launch": "Date posted",
         "received_free": "Got it free", "language": "Language", "theme_bugs_performance": "Bugs / performance",
         "theme_story_characters": "Story / characters", "theme_fixed_redemption": "Fixed / redemption",
         "theme_refunds_promises": "Refunds / promises", "theme_price_value": "Price / value",
         "theme_gameplay": "Gameplay"}


def dark(fig, *axes, grid="y"):
    fig.patch.set_facecolor(NIGHT)
    for ax in axes:
        ax.set_facecolor(NIGHT)
        if grid:
            ax.grid(axis=grid, color=EDGE, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=250, facecolor=NIGHT, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", os.path.join(OUT, name))


s = pd.read_csv(os.path.join("results", "shap_values.csv"))
d = pd.read_csv(os.path.join("data", "clean.csv"), parse_dates=["date"])
FEATURES = [c[len("shap_"):] for c in s.columns if c.startswith("shap_")]

# 1. comeback curve
monthly = d.groupby(d["date"].dt.to_period("M").dt.to_timestamp())["not_recommended"].mean()
fig, ax = plt.subplots(figsize=FULL)
dark(fig, ax)
ax.plot(monthly.index, monthly.values, color=RED, linewidth=2, marker="o", markersize=2.5)
for when, lab in [("2022-03-01", "REVIEW BOMB"), ("2023-09-21", "UPDATE 2.0")]:
    ax.axvline(pd.Timestamp(when), color=YELLOW, linestyle="--", linewidth=1)
    ax.text(pd.Timestamp(when), 0.47, " " + lab, color=YELLOW, fontsize=9, family="monospace", va="top", fontweight="bold")
ax.set_ylim(0, 0.5)
ax.yaxis.set_major_formatter(PercentFormatter(1.0))
ax.set_ylabel("% Not Recommended")
ax.set_title("Share of negative Steam reviews per month", loc="left")
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
save(fig, "comeback_curve.png")

# 2. one review, explained (waterfall drawn by hand so it matches the deck colors)
ex = json.load(open(os.path.join("results", "shap_example.json")))
base = json.load(open(os.path.join("results", "numbers.json")))["base_log_odds"]
items = sorted(ex["shap"].items(), key=lambda kv: abs(kv[1]), reverse=True)
top, rest = items[:6], sum(v for _, v in items[6:])
items = top + [("Other features", rest)]
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax, grid="x")
level = base
for i, (name, v) in enumerate(items):
    y = len(items) - 1 - i
    ax.barh(y, v, left=level, color=RED if v > 0 else CYAN, height=0.6)
    ax.text(max(level, level + v) + 0.06, y, f"{v:+.2f}", va="center", ha="left", fontsize=9, color=WHITE)
    level += v
ax.axvline(base, color=DIM, linewidth=1, linestyle=":")
ax.axvline(level, color=YELLOW, linewidth=1.2)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([n for n, _ in items][::-1], fontsize=9)
ax.set_xlabel("Log-odds of Not Recommended")
ax.set_title(f"Average {base:.2f}  →  this review {level:.2f}", loc="left", fontsize=10)
ax.set_xlim(min(base, level) - 0.4, max(base, level) + 0.9)
save(fig, "shap_example.png")

# 3. driver ranking
rank = s[["shap_" + f for f in FEATURES]].abs().mean().sort_values()
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax, grid="x")
ax.barh([NAMES[i[len("shap_"):]] for i in rank.index], rank.values,
        color=[YELLOW if v >= rank.values[-4] else CYAN for v in rank.values], height=0.65)
for i, v in enumerate(rank.values):
    ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=8.5, color=WHITE)
ax.set_xlabel("Average |SHAP value|")
ax.set_xlim(0, rank.max() * 1.18)
ax.set_title("What drives the model", loc="left")
save(fig, "driver_ranking.png")

# 4. beeswarm (each dot = one review; color = the feature's value, rank-scaled)
order = s[["shap_" + f for f in FEATURES]].abs().mean().sort_values().index
cmap = LinearSegmentedColormap.from_list("hud", [CYAN, "#7b2cbf", RED])
rng = np.random.default_rng(0)
smp = s.sample(4000, random_state=0)
fig, ax = plt.subplots(figsize=(5.7, 3.3))
dark(fig, ax, grid="x")
for i, col in enumerate(order):
    f = col[len("shap_"):]
    vals = smp[f] if f != "language" else (smp["language"] != "english_latin").astype(int)
    c = vals.rank(pct=True).values
    ax.scatter(smp[col], i + rng.normal(0, 0.1, len(smp)), c=c, cmap=cmap, s=2.5, alpha=0.6, linewidths=0)
ax.axvline(0, color=DIM, linewidth=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([NAMES[c[len("shap_"):]] for c in order], fontsize=8.5)
ax.set_xlabel("SHAP value  (→ toward Not Recommended)")
ax.text(1.0, 1.02, "red = high / yes   cyan = low / no", transform=ax.transAxes, ha="right", fontsize=8,
        family="monospace", color=LIGHT)
save(fig, "beeswarm.png")

# 5. hours SHAP curve (Person 3)
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax)
hs = s[s["hours_played"] > 0]
ax.scatter(hs["hours_played"], hs["shap_hours_played"], s=2.5, alpha=0.4, color=CYAN, linewidths=0)
ax.axhline(0, color=YELLOW, linewidth=1, linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Hours played (log scale)")
ax.set_ylabel("SHAP value of hours")
ax.set_title("Effect of playtime on the prediction", loc="left")
save(fig, "hours_shap.png")

# 6. who was reviewing (Person 3)
# same bands as src/04_hours.py
BANDS = ["0-5", "5-10", "10-25", "25-50", "50-100", "100-200", "200-500", "500+"]
band = pd.cut(d["hours_played"], [0, 5, 10, 25, 50, 100, 200, 500, np.inf], labels=BANDS, right=False)
hy = (d[d["year"].isin([2021, 2024])].groupby([d["year"], band], observed=False).size().unstack("year"))
hy = hy / hy.sum() * 100
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax)
x = np.arange(len(hy))
ax.bar(x - 0.2, hy[2021], width=0.4, color=RED, label="2021")
ax.bar(x + 0.2, hy[2024], width=0.4, color=CYAN, label="2024")
ax.set_xticks(x)
ax.set_xticklabels(BANDS, fontsize=8.5)
ax.set_xlabel("Hours played (total as of Aug 2024)")
ax.set_ylabel("% of that year's reviews")
ax.set_title("Hours played by reviewers, 2021 vs 2024", loc="left")
ax.legend(frameon=False, labelcolor=WHITE)
save(fig, "hours_2021_vs_2024.png")

# 6b. complaint themes ranking (Person 2, from results/theme_table.csv)
tt = pd.read_csv(os.path.join("results", "theme_table.csv")).sort_values("mean_abs_shap")
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax, grid="x")
# color = which way the theme pushes the model when it is mentioned (average SHAP when the theme = 1)
push = [s.loc[s[c] == 1, "shap_" + c].mean() for c in tt["column"]]
ax.barh(tt["theme"], tt["mean_abs_shap"], height=0.62, color=[RED if v > 0 else CYAN for v in push])
for i, v in enumerate(tt["mean_abs_shap"]):
    ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8.5, color=WHITE)
ax.set_xlim(0, tt["mean_abs_shap"].max() * 1.25)
ax.set_xlabel("Average |SHAP value|")
ax.set_title("Which complaint themes drive the model", loc="left")
ax.text(0.98, 0.04, "red = pushes negative\ncyan = pushes positive", transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.5, family="monospace", color=LIGHT)
save(fig, "themes_ranking.png")

# 6c. complaint themes over time (Person 2): % of reviews mentioning each theme, per quarter, 2021-2024
TCOL = {"theme_bugs_performance": (RED, "Bugs & Performance"), "theme_story_characters": (CYAN, "Story & Characters"),
        "theme_refunds_promises": (YELLOW, "Refunds & Promises"), "theme_price_value": ("#b07cff", "Price / Value"),
        "theme_gameplay": (DIM, "Gameplay"), "theme_fixed_redemption": ("#1baf7a", "Fixed / Redemption")}
qd = d[(d["year"] >= 2021) & (d["year"] <= 2024)]
qshare = qd.groupby(qd["date"].dt.to_period("Q").dt.to_timestamp())[list(TCOL)].mean() * 100
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax)
for col, (color, lab) in TCOL.items():
    ax.plot(qshare.index, qshare[col], color=color, linewidth=1.8, marker="o", markersize=2.5, label=lab)
ax.axvline(pd.Timestamp("2023-09-21"), color=YELLOW, linestyle="--", linewidth=1)
ax.text(pd.Timestamp("2023-09-21"), qshare.values.max() * 0.98, "UPDATE 2.0 ", color=YELLOW, fontsize=8,
        family="monospace", fontweight="bold", ha="right", va="top")
ax.set_ylabel("% of reviews mentioning")
ax.set_ylim(0, qshare.values.max() * 1.05)
ax.set_title("What reviews talk about, per quarter", loc="left")
ax.legend(frameon=False, labelcolor=WHITE, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
save(fig, "themes_over_time.png")

# 7. review length SHAP (Person 4)
ls = s[s["review_words"] > 0]
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax)
ax.scatter(ls["review_words"], ls["shap_review_words"], s=2.5, alpha=0.35, color=CYAN, linewidths=0)
ax.axhline(0, color=YELLOW, linewidth=1, linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Review length (words, log scale)")
ax.set_ylabel("SHAP value of length")
ax.set_title("Effect of review length on the prediction", loc="left")
save(fig, "length_shap.png")

# 8. gap waterfall
gt = pd.read_csv(os.path.join("results", "gap_table.csv"))
gt = gt[gt["model"].str.startswith("Main")]
gs = json.load(open(os.path.join("results", "gap_summary.json")))
a21, a24 = gs["2021"]["average_log_odds"], gs["2024"]["average_log_odds"]
fig, ax = plt.subplots(figsize=(5.7, 3.2))
dark(fig, ax)
labels = ["2021", "What they\nwrote", "Who was\nreviewing", "Time\n(date)", "2024"]
ax.bar(0, a21, color=DIM, width=0.6)
level = a21
for i, (_, r) in enumerate(gt.iterrows(), start=1):
    ch = r["change_log_odds"]
    ax.bar(i, ch, bottom=level, color=CYAN if ch < 0 else RED, width=0.6)
    ax.text(i, min(level, level + ch) - 0.08, f"{r['share_of_gap']:.0%}", ha="center", va="top", fontsize=10,
            fontweight="bold", color=YELLOW)
    level += ch
ax.bar(4, a24, color=DIM, width=0.6)
for xx, y in ((0, "2021"), (4, "2024")):
    ax.text(xx, gs[y]["average_log_odds"] / 2, f"{gs[y]['actual_pct_not_recommended']:.1%}\nneg.", ha="center",
            va="center", fontsize=9, fontweight="bold", color=NIGHT)
ax.set_xticks(range(5))
ax.set_xticklabels(labels, fontsize=8.5)
ax.set_ylabel("Avg. prediction (log-odds)")
ax.set_ylim(min(a21, a24) - 0.55, 0.15)
ax.axhline(0, color=DIM, linewidth=0.8)
ax.set_title("Share of the 2021 → 2024 drop", loc="left")
save(fig, "gap_waterfall.png")

# 9. each feature's part of the drop
gf = pd.read_csv(os.path.join("results", "gap_features.csv")).sort_values("change_log_odds", ascending=False)
fig, ax = plt.subplots(figsize=HALF)
dark(fig, ax, grid="x")
ax.barh(gf["feature"], gf["change_log_odds"], color=[CYAN if v < 0 else RED for v in gf["change_log_odds"]], height=0.65)
for i, v in enumerate(gf["change_log_odds"]):
    ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, color=DIM, linewidth=1)
ax.set_xlim(gf["change_log_odds"].min() - 0.35, gf["change_log_odds"].max() + 0.35)
ax.tick_params(axis="y", labelsize=8.5)
ax.set_xlabel("Change in avg. SHAP, 2021 → 2024")
ax.set_title("Each feature's part of the drop", loc="left")
save(fig, "gap_features.png")
