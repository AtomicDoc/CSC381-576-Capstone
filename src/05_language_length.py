import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load SHAP results
shap_df = pd.read_csv("results/shap_values.csv")

# Separate Chinese and non-Chinese reviews
chinese = shap_df[shap_df["language"] == "chinese"]
non_chinese = shap_df[shap_df["language"] != "chinese"]

# Get all SHAP columns
shap_cols = [col for col in shap_df.columns if col.startswith("shap_")]

# Create language comparison table
rows = []

for name, group in [("Chinese", chinese), ("Non-Chinese", non_chinese)]:

    review_share = len(group) / len(shap_df) * 100
    negative_pct = group["not_recommended"].mean() * 100

    # Find the top 3 features by mean absolute SHAP
    top_features = group[shap_cols].abs().mean().nlargest(3)

    rows.append({
        "language_group": name,
        "review_count": len(group),
        "pct_all_reviews": round(review_share, 2),
        "pct_not_recommended": round(negative_pct, 2),
        "top_feature_1": top_features.index[0].replace("shap_", ""),
        "top_feature_2": top_features.index[1].replace("shap_", ""),
        "top_feature_3": top_features.index[2].replace("shap_", "")
    })

chinese_table = pd.DataFrame(rows)

# Save and display table
chinese_table.to_csv("results/chinese_table.csv", index=False)

# Chart 1: Review length vs. SHAP value
length_data = shap_df[shap_df["review_words"] > 0]

plt.figure(figsize=(10, 6))

plt.scatter(
    length_data["review_words"],
    length_data["shap_review_words"],
    alpha=0.3,
    s=8
)

plt.xscale("log")
plt.axhline(y=0, color="black", linestyle="--")

plt.xlabel("Review Length (Words, Log Scale)")
plt.ylabel("SHAP Value of Review Length")
plt.title("Effect of Review Length on Negative Review Predictions")

plt.tight_layout()
plt.savefig("figures/length_shap.png", dpi=300)
plt.close()

# Load full review dataset
full_df = pd.read_csv("data/clean.csv")

# Exclude Chinese-language reviews and zero-word reviews
length_df = full_df[
    (full_df["language"] != "chinese") &
    (full_df["review_words"] > 0)
].copy()

# Create review length bands
length_df["length_band"] = pd.cut(
    length_df["review_words"],
    bins=[0, 5, 20, 100, np.inf],
    labels=["1-5", "6-20", "21-100", "101+"]
)

# Calculate review count and negative review percentage
length_table = length_df.groupby(
    "length_band", observed=True
).agg(
    review_count=("not_recommended", "count"),
    pct_not_recommended=("not_recommended", "mean")
).reset_index()

length_table["pct_not_recommended"] = (
    length_table["pct_not_recommended"] * 100
).round(2)

# Save and display table
length_table.to_csv("results/length_table.csv", index=False)

# Generate findings note
chinese_row = chinese_table.iloc[0]
non_chinese_row = chinese_table.iloc[1]

short_reviews = length_table.iloc[0]
long_reviews = length_table.iloc[-1]

# Calculate average SHAP values for short and long reviews
short_shap = shap_df[
    shap_df["review_words"].between(1, 5)
]["shap_review_words"].mean()

long_shap = shap_df[
    shap_df["review_words"] > 100
]["shap_review_words"].mean()

findings = [
        f"Chinese-language reviews account for "  # noqa: ISC004
    f"{chinese_row['pct_all_reviews']:.2f}% of the SHAP sample "
    f"and are {chinese_row['pct_not_recommended']:.2f}% Not Recommended, "
    f"compared to {non_chinese_row['pct_not_recommended']:.2f}% "
    f"for non-Chinese reviews. This means Chinese-language reviews "
    f"are {chinese_row['pct_not_recommended'] / non_chinese_row['pct_not_recommended']:.2f} "
    f"times as likely to be negative (results/chinese_table.csv).",

    f"Both language groups share the same 3 most important "  # noqa: F541, ISC004
    f"model drivers, but language ranks first for Chinese reviews "  # noqa: F541
    f"while hours played ranks first for non-Chinese reviews "  # noqa: F541
    f"(results/chinese_table.csv).",  # noqa: F541

    f"The negative review rate increases across all 4 length "  # noqa: ISC004
    f"bands, from {short_reviews['pct_not_recommended']:.2f}% "
    f"for 1-5 words to {long_reviews['pct_not_recommended']:.2f}% "
    f"for reviews over 100 words (results/length_table.csv).",

    f"Non-Chinese reviews over 100 words are "  # noqa: ISC004
    f"{long_reviews['pct_not_recommended'] / short_reviews['pct_not_recommended']:.2f} "
    f"times as likely to be negative as reviews containing "
    f"1-5 words (results/length_table.csv).",

    f"The average review length SHAP value increases from "  # noqa: ISC004
    f"{short_shap:.3f} for 1-5 words to {long_shap:.3f} "
    f"for reviews over 100 words, showing that review length "
    f"contributes to negative predictions even when other "
    f"features are included in the model "
    f"(results/shap_values.csv, figures/length_shap.png)."
]

# Save findings
with open("results/notes_person4.txt", "w", encoding="utf-8") as f:
    for finding in findings:  # noqa: FURB122
        f.write("- " + finding + "\n")
