# AI note: this script was written with AI assistance (Claude).
"""
Step 7: two extra charts for the slides.

Reads   data/clean.csv, results/shap_values.csv, results/numbers.json
Writes  figures/comeback_curve.png   % Not Recommended per month, 2020-2024 (the Report 1 recap)
        figures/shap_example.png     SHAP waterfall for one real negative review (how to read SHAP)
        results/shap_example.json    which review it is, and its numbers
Run from the top folder of the repo:   python src/07_deck_figures.py      (about 10 seconds)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- comeback curve
d = pd.read_csv(os.path.join("data", "clean.csv"), parse_dates=["date"])
monthly = d.groupby(d["date"].dt.to_period("M").dt.to_timestamp())["not_recommended"].mean() * 100
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.plot(monthly.index, monthly.values, color="#d64545", linewidth=2.2, marker="o", markersize=3)
for when, label in [("2022-03-01", "Review bomb\n(Mar 2022)"), ("2023-09-21", "Update 2.0\n(Sep 2023)")]:
    ax.axvline(pd.Timestamp(when), color="#888888", linestyle="--", linewidth=1)
    ax.text(pd.Timestamp(when), monthly.max() * 0.98, " " + label, va="top", fontsize=9.5, color="#555555")
ax.set_ylabel("% Not Recommended")
ax.set_ylim(0, monthly.max() * 1.08)
ax.set_title("Share of negative Steam reviews per month", loc="left")
fig.tight_layout()
fig.savefig(os.path.join("figures", "comeback_curve.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- one review, explained
s = pd.read_csv(os.path.join("results", "shap_values.csv"))
base = json.load(open(os.path.join("results", "numbers.json")))["base_log_odds"]
FEATURES = ["hours_played", "review_words", "days_since_launch", "received_free", "language",
            "theme_bugs_performance", "theme_story_characters", "theme_fixed_redemption",
            "theme_refunds_promises", "theme_price_value", "theme_gameplay"]
NAMES = {"hours_played": "Hours played", "review_words": "Review length (words)", "days_since_launch": "Days since launch",
         "received_free": "Got the game free", "language": "Language",
         "theme_bugs_performance": "Mentions bugs", "theme_story_characters": "Mentions story",
         "theme_fixed_redemption": "Mentions 'fixed'", "theme_refunds_promises": "Mentions refunds/promises",
         "theme_price_value": "Mentions price", "theme_gameplay": "Mentions gameplay"}
# a clear example: a 2021 English review that really was Not Recommended, mentions bugs and refunds,
# and that the model scored as likely negative
pick = s[(s["year"] == 2021) & (s["not_recommended"] == 1) & (s["language"] == "english_latin")
         & (s["theme_bugs_performance"] == 1) & (s["theme_refunds_promises"] == 1)]
row = pick.sort_values("predicted_chance_not_rec", ascending=False).iloc[len(pick) // 4]
values = np.array([row["shap_" + f] for f in FEATURES])
data = np.array([row[f] if f != "language" else 0 for f in FEATURES], dtype=float)
exp = shap.Explanation(values=values, base_values=base, data=data, feature_names=[NAMES[f] for f in FEATURES])
shap.plots.waterfall(exp, max_display=8, show=False)
fig = plt.gcf()
fig.set_size_inches(8.5, 4.8)
fig.savefig(os.path.join("figures", "shap_example.png"), dpi=200, bbox_inches="tight")
plt.close(fig)

info = {"review_id": int(row["review_id"]), "date": row["date"], "hours_played": float(row["hours_played"]),
        "review_words": int(row["review_words"]), "predicted_chance_not_rec": float(row["predicted_chance_not_rec"]),
        "base_probability": round(float(1 / (1 + np.exp(-base))), 4),
        "shap": {NAMES[f]: round(float(row["shap_" + f]), 3) for f in FEATURES}}
with open(os.path.join("results", "shap_example.json"), "w") as f:
    json.dump(info, f, indent=1)
print(json.dumps(info, indent=1))
print("Saved figures/comeback_curve.png, figures/shap_example.png, results/shap_example.json")
