
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
Y0, Y1 = 2021, 2024

GROUPS = {
    "What they wrote": ["theme_bugs_performance", "theme_story_characters", "theme_fixed_redemption",
                        "theme_refunds_promises", "theme_price_value", "theme_gameplay", "review_words"],
    "Who was reviewing": ["hours_played", "received_free", "language"],
    "Time (date posted)": ["days_since_launch"],
}
NAMES = {"hours_played": "Hours played", "review_words": "Review length", "days_since_launch": "Date posted",
         "received_free": "Got the game free", "language": "Language",
         "theme_bugs_performance": "Bugs / performance", "theme_story_characters": "Story / characters",
         "theme_fixed_redemption": "Fixed / redemption", "theme_refunds_promises": "Refunds / broken promises",
         "theme_price_value": "Price / value", "theme_gameplay": "Gameplay"}


def split_gap(shap_df, years, groups):
    """Average SHAP value of each feature in Y1 minus in Y0, plus the three group totals."""
    feats = [f for g in groups.values() for f in g]
    means = shap_df.groupby(years)[feats].mean()
    diff = means.loc[Y1] - means.loc[Y0]
    total = float(diff.sum())
    rows = [{"part": g, "features": ", ".join(NAMES[f] for f in fs), "change_log_odds": round(float(diff[fs].sum()), 4),
             "share_of_gap": round(float(diff[fs].sum()) / total, 4)} for g, fs in groups.items()]
    return diff, total, rows


# ------------------------------------------------------------------ main model: from 02's SHAP values
s = pd.read_csv(os.path.join("results", "shap_values.csv"))
base = json.load(open(os.path.join("results", "numbers.json")))["base_log_odds"]
s = s[s["year"].isin([Y0, Y1])]
sv = s[[c for c in s.columns if c.startswith("shap_")]].rename(columns=lambda c: c[len("shap_"):])
diff, total, rows = split_gap(sv, s["year"], GROUPS)

avg = {y: float((base + sv[s["year"] == y].sum(axis=1)).mean()) for y in (Y0, Y1)}
assert abs((avg[Y1] - avg[Y0]) - total) < 1e-6, "the parts must add up to the gap"
summary = {y: {"reviews_in_sample": int((s["year"] == y).sum()),
               "actual_pct_not_recommended": round(float(s.loc[s["year"] == y, "not_recommended"].mean()), 4),
               "average_predicted_chance": round(float(s.loc[s["year"] == y, "predicted_chance_not_rec"].mean()), 4),
               "average_log_odds": round(avg[y], 4)} for y in (Y0, Y1)}
print(json.dumps(summary, indent=1))
with open(os.path.join("results", "gap_summary.json"), "w") as f:
    json.dump({str(y): v for y, v in summary.items()} | {"total_gap_log_odds": round(total, 4)}, f, indent=1)
print(f"Total gap {Y0} -> {Y1}: {total:+.3f} log-odds")

diff.rename(index=NAMES).sort_values().round(4).rename("change_log_odds").to_frame().assign(
    share_of_gap=lambda d: (d["change_log_odds"] / total).round(4)).to_csv(
    os.path.join("results", "gap_features.csv"), index_label="feature")

# ------------------------------------------------------------------ check: refit WITHOUT the date
d = pd.read_csv(os.path.join("data", "clean.csv"))
themes = [c for c in d.columns if c.startswith("theme_")]
langs = ["chinese", "russian_cyrillic", "korean_japanese", "other"]
X = d[["hours_played", "review_words", "received_free"] + themes].copy()
for lang in langs:
    X["lang_" + lang] = (d["language"] == lang).astype(int)
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=False, random_state=0)
model.fit(X, d["not_recommended"])
pick = d["review_id"].isin(s["review_id"])            # the same sampled 2021 and 2024 reviews as above
Xs = X[pick]
sv2 = pd.DataFrame(shap.TreeExplainer(model).shap_values(Xs), columns=X.columns, index=Xs.index)
sv2["language"] = sv2[["lang_" + l for l in langs]].sum(axis=1)
groups_no_date = {g: [f for f in fs if f != "days_since_launch"] for g, fs in GROUPS.items() if g != "Time (date posted)"}
diff2, total2, rows2 = split_gap(sv2, d.loc[pick, "year"], groups_no_date)
for r in rows2:   # compare against the SAME full drop as the main model, so the two rows are comparable
    r["share_of_gap"] = round(r["change_log_odds"] / total, 4)

table = pd.DataFrame([dict(r, model="Main model (with date)") for r in rows] +
                     [dict(r, model="Check: refit without the date") for r in rows2])
table = table[["model", "part", "change_log_odds", "share_of_gap", "features"]]
table.to_csv(os.path.join("results", "gap_table.csv"), index=False)
print(table.to_string(index=False))
print(f"Without the date, the model's 2021 -> 2024 gap is {total2:+.3f} log-odds (vs {total:+.3f} with it)")

# ------------------------------------------------------------------ figure: waterfall
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREEN, RED, GREY = "#2a78d6", "#1baf7a", "#d64545", "#8a8a8a"
fig, ax = plt.subplots(figsize=(8.5, 4.8))
WRAP = {"What they wrote": "What they\nwrote", "Who was reviewing": "Who was\nreviewing", "Time (date posted)": "Time\n(date posted)"}
labels = [f"{Y0}\naverage"] + [WRAP[r["part"]] for r in rows] + [f"{Y1}\naverage"]
level = avg[Y0]
ax.bar(0, avg[Y0], color=GREY, width=0.6)
for i, r in enumerate(rows, start=1):
    ch = r["change_log_odds"]
    ax.bar(i, ch, bottom=level, color=GREEN if ch < 0 else RED, width=0.6)
    ax.text(i, min(level, level + ch) - 0.08, f"{ch:+.2f}\n({r['share_of_gap']:.0%} of the drop)", ha="center",
            va="top", fontsize=10)
    level += ch
ax.bar(len(rows) + 1, avg[Y1], color=GREY, width=0.6)
for x, y in ((0, Y0), (len(rows) + 1, Y1)):
    ax.text(x, avg[y] / 2, f"{summary[y]['actual_pct_not_recommended']:.1%}\nactually\nNot Rec.", ha="center",
            va="center", color="white", fontsize=10, fontweight="bold")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels)
ax.set_ylabel("Model's average prediction\n(log-odds of Not Recommended)")
ax.set_ylim(min(avg.values()) - 0.6, 0.2)
ax.axhline(0, color="#333333", linewidth=0.8)
ax.set_title(f"Why the model expects fewer negative reviews in {Y1} than in {Y0}", loc="left")
fig.tight_layout()
fig.savefig(os.path.join("figures", "gap_waterfall.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------------ figure: every feature's part
fd = diff.rename(index=NAMES).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.barh(fd.index, fd.values, color=[GREEN if v < 0 else RED for v in fd.values])
for i, v in enumerate(fd.values):
    ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
            fontsize=9.5)
ax.axvline(0, color="#333333", linewidth=0.8)
ax.set_xlabel(f"Change in average SHAP value, {Y0} \u2192 {Y1} (negative = fewer Not Recommended)")
ax.set_title("Each feature's part of the drop", loc="left")
ax.set_xlim(fd.min() - 0.3, max(fd.max(), 0) + 0.3)
fig.tight_layout()
fig.savefig(os.path.join("figures", "gap_features.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved results/gap_table.csv, results/gap_features.csv, figures/gap_waterfall.png, figures/gap_features.png")
