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