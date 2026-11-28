import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

clean = pd.read_csv("data/clean.csv", parse_dates=["date"])
shap_df = pd.read_csv("results/shap_values.csv")
driver_ranking = pd.read_csv("results/driver_ranking.csv")

themes = {
    "theme_bugs_performance": "Bugs & Performance",
    "theme_story_characters": "Story & Characters",
    "theme_fixed_redemption": "Fixed / Redemption",
    "theme_refunds_promises": "Refunds & Promises",
    "theme_price_value": "Price / Value",
    "theme_gameplay": "Gameplay",
}

shap_rows = []
for col, label in themes.items():
    shap_col = f"shap_{col}"
    mean_abs_shap = shap_df[shap_col].abs().mean()
    shap_rows.append({"theme": label, "column": col, "mean_abs_shap": mean_abs_shap})

shap_summary = pd.DataFrame(shap_rows).sort_values("mean_abs_shap", ascending=True)

plt.figure(figsize=(8, 4.8))
bars = plt.barh(shap_summary["theme"], shap_summary["mean_abs_shap"], color="#2b5c8f")
plt.xlabel("Average |SHAP value| (impact on Not Recommended prediction)")
plt.title("Which Complaint Themes Drive Negative Reviews?")
for bar, val in zip(bars, shap_summary["mean_abs_shap"]):
    plt.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
plt.xlim(0, shap_summary["mean_abs_shap"].max() * 1.18)
plt.tight_layout()
plt.savefig("figures/themes_ranking.png", dpi=200)
plt.close()

table_rows = []
for col, label in themes.items():
    mentioned = clean[clean[col] == 1]
    not_mentioned = clean[clean[col] == 0]
    n_mentions = int(len(mentioned))
    pct_mentions = round(100 * n_mentions / len(clean), 2)
    pct_neg_with = round(100 * mentioned["not_recommended"].mean(), 2)
    pct_neg_without = round(100 * not_mentioned["not_recommended"].mean(), 2)
    diff_pp = round(pct_neg_with - pct_neg_without, 2)
    mean_shap = round(shap_df[f"shap_{col}"].abs().mean(), 4)
    table_rows.append({
        "theme": label,
        "column": col,
        "reviews_mentioning": n_mentions,
        "pct_of_all_reviews": pct_mentions,
        "pct_not_recommended_with_theme": pct_neg_with,
        "pct_not_recommended_without_theme": pct_neg_without,
        "difference_pct_points": diff_pp,
        "mean_abs_shap": mean_shap,
    })

theme_table = pd.DataFrame(table_rows).sort_values("mean_abs_shap", ascending=False)
theme_table.to_csv("results/theme_table.csv", index=False)

clean_q = clean[(clean["year"] >= 2021) & (clean["year"] <= 2024)].copy()
clean_q["quarter"] = clean_q["date"].dt.to_period("Q").dt.to_timestamp()

quarterly = (
    clean_q.groupby("quarter")[list(themes.keys())]
    .mean()
    .mul(100)
    .reset_index()
    .sort_values("quarter")
)

plt.figure(figsize=(10, 5.5))
for col, label in themes.items():
    plt.plot(quarterly["quarter"], quarterly[col], marker="o", linewidth=2, label=label)

update_2_date = pd.Timestamp("2023-09-21")
plt.axvline(update_2_date, color="black", linestyle="--", linewidth=1.5)
plt.text(
    update_2_date,
    plt.ylim()[1] * 0.93,
    " Update 2.0 (Sept 2023)",
    fontsize=9,
    fontweight="bold",
    va="top",
)

plt.ylabel("% of Quarterly Reviews Mentioning Theme")
plt.xlabel("Quarter (2021–2024)")
plt.title("Complaint Themes Over Time (2021–2024)")
plt.grid(alpha=0.25)
plt.legend(loc="upper right", fontsize=8.5)
plt.tight_layout()
plt.savefig("figures/themes_over_time.png", dpi=200)
plt.close()

print("\n=== THEME TABLE (saved to results/theme_table.csv) ===")
print(theme_table.to_string(index=False))

print("\n=== QUARTERLY % SHARE (2021 Q1 vs 2023 Q2 vs 2024 Q2) ===")
print(quarterly.to_string(index=False))
print("\nDone! Saved figures/themes_ranking.png, figures/themes_over_time.png, and results/theme_table.csv.")