"""
eda.py — Exploratory Data Analysis for RACE Reading Comprehension Dataset
==========================================================================
Covers:
  1. Data overview & shape
  2. Missing value analysis
  3. Statistical analysis (descriptive stats)
  4. Outlier detection (IQR + Z-score on numeric features)
  5. Data distribution analysis (answer balance, text length distributions)
  6. Correlation analysis (lexical feature correlation heatmap)
  7. Feature relationship plots (answer-type vs text length, etc.)

Run:  python eda.py
Outputs are saved to:  ./eda_plots/
"""

import os
import sys
import warnings
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ── paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_FILE  = os.path.join(BASE_DIR, "dev.csv")
PLOT_DIR   = os.path.join(BASE_DIR, "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

sys.path.insert(0, BASE_DIR)
from preprocessing import clean_text, get_lexical_features

PALETTE = "viridis"
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

# ── helpers ───────────────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {name}")


def word_count(text):
    return len(str(text).split())


def char_count(text):
    return len(str(text))


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("  EXPLORATORY DATA ANALYSIS — RACE MCQ DATASET")
print("="*60)

print("\n[1/7] Loading dataset ...")
df_raw = pd.read_csv(DATA_FILE)
print(f"  Raw shape          : {df_raw.shape}")
print(f"  Columns            : {list(df_raw.columns)}")

# ══════════════════════════════════════════════════════════════════════════════
# 2. DATA OVERVIEW & MISSING VALUE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[2/7] Missing value analysis ...")

missing = df_raw.isnull().sum()
missing_pct = (missing / len(df_raw) * 100).round(2)
mv_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
mv_df = mv_df[mv_df["Missing Count"] > 0]

if mv_df.empty:
    print("  ✅  No missing values found in any column.")
else:
    print(mv_df.to_string())

# plot missing value heatmap
fig, ax = plt.subplots(figsize=(10, 4))
cols_to_show = df_raw.columns[:10]   # first 10 cols
sns.heatmap(df_raw[cols_to_show].isnull().astype(int).head(500),
            ax=ax, cmap="RdYlGn_r", cbar=False,
            xticklabels=True, yticklabels=False)
ax.set_title("Missing Value Map (first 500 rows, first 10 columns)\n"
             "Green = present  |  Red = missing", fontsize=12)
ax.set_xlabel("Columns")
save(fig, "01_missing_value_heatmap.png")

# Clean & filter
OPTIONS = list("ABCD")
df = df_raw.copy()
df["answer"] = df["answer"].astype(str).str.strip().str.upper()
df = df[df["answer"].isin(OPTIONS)].dropna(
    subset=["article", "question", "A", "B", "C", "D"]
).reset_index(drop=True)
print(f"\n  Rows after cleaning: {len(df):,}  (removed {len(df_raw)-len(df):,} invalid rows)")

# ── Save cleaned CSV immediately so main.py / preprocessing.py can use it ─────
CLEANED_CSV = os.path.join(BASE_DIR, "dev_cleaned.csv")
df.to_csv(CLEANED_CSV, index=False)
print(f"  [Saved] dev_cleaned.csv  ({len(df):,} rows)  → will be used by main.py & preprocessing.py")

# ══════════════════════════════════════════════════════════════════════════════
# 3. STATISTICAL ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[3/7] Statistical analysis ...")

df["article_words"]  = df["article"].apply(word_count)
df["question_words"] = df["question"].apply(word_count)
df["article_chars"]  = df["article"].apply(char_count)
df["question_chars"] = df["question"].apply(char_count)
for opt in OPTIONS:
    df[f"{opt}_words"] = df[opt].apply(word_count)
df["avg_option_words"] = df[[f"{o}_words" for o in OPTIONS]].mean(axis=1)

stat_cols = ["article_words", "question_words", "avg_option_words"]
stat_df = df[stat_cols].describe().round(2)
print(stat_df.to_string())

# Outlier detection — IQR method
print("\n  IQR Outlier Detection:")
for col in stat_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_out = ((df[col] < lo) | (df[col] > hi)).sum()
    print(f"  {col:<25}: Q1={Q1:.0f}  Q3={Q3:.0f}  IQR={IQR:.0f}"
          f"  bounds=[{lo:.0f}, {hi:.0f}]  outliers={n_out}")

# Z-score method
print("\n  Z-Score Outlier Detection (|z| > 3):")
for col in stat_cols:
    z = np.abs(stats.zscore(df[col]))
    n_out = (z > 3).sum()
    print(f"  {col:<25}: {n_out} rows with |z| > 3")

# ══════════════════════════════════════════════════════════════════════════════
# 4. DATA DISTRIBUTION ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[4/7] Distribution analysis ...")

# 4a. Answer label balance
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ans_counts = df["answer"].value_counts().sort_index()
axes[0].bar(ans_counts.index, ans_counts.values,
            color=["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"], edgecolor="white", linewidth=0.8)
for i, (lbl, cnt) in enumerate(ans_counts.items()):
    axes[0].text(i, cnt + 30, f"{cnt:,}\n({cnt/len(df)*100:.1f}%)",
                 ha="center", va="bottom", fontsize=9)
axes[0].set_title("Answer Label Distribution\n(class balance check)", fontsize=12)
axes[0].set_xlabel("Correct Answer")
axes[0].set_ylabel("Count")
axes[0].set_ylim(0, ans_counts.max() * 1.18)

# 4b. Article word-count distribution
axes[1].hist(df["article_words"], bins=50, color="#4878CF", edgecolor="white", linewidth=0.5)
axes[1].axvline(df["article_words"].mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"Mean={df['article_words'].mean():.0f}")
axes[1].axvline(df["article_words"].median(), color="orange", linestyle="-.", linewidth=1.5,
                label=f"Median={df['article_words'].median():.0f}")
axes[1].set_title("Article Length Distribution (words)", fontsize=12)
axes[1].set_xlabel("Word Count")
axes[1].set_ylabel("Frequency")
axes[1].legend()
plt.tight_layout()
save(fig, "02_answer_distribution.png")

# 4c. Question & option lengths
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col, title, color in zip(
    axes,
    ["question_words", "avg_option_words", "article_chars"],
    ["Question Length (words)", "Avg Option Length (words)", "Article Length (chars)"],
    ["#6ACC65", "#D65F5F", "#B47CC7"]
):
    ax.hist(df[col], bins=40, color=color, edgecolor="white", linewidth=0.5)
    ax.axvline(df[col].mean(), color="black", linestyle="--", linewidth=1.2,
               label=f"Mean={df[col].mean():.1f}")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=8)
plt.tight_layout()
save(fig, "03_length_distributions.png")

# 4d. Box-plots for outlier visualization
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col, title in zip(
    axes,
    stat_cols,
    ["Article Words", "Question Words", "Avg Option Words"]
):
    ax.boxplot(df[col], vert=True, patch_artist=True,
               boxprops=dict(facecolor="#4878CF", alpha=0.6),
               medianprops=dict(color="red", linewidth=2),
               flierprops=dict(marker=".", markersize=3, alpha=0.3))
    ax.set_title(f"Boxplot: {title}\n(outliers shown as dots)", fontsize=10)
    ax.set_ylabel("Count")
plt.tight_layout()
save(fig, "04_outlier_boxplots.png")

# ══════════════════════════════════════════════════════════════════════════════
# 5. LEXICAL FEATURE ENGINEERING & CORRELATION
# ══════════════════════════════════════════════════════════════════════════════
print("\n[5/7] Building lexical features for correlation analysis ...")

SAMPLE = min(3000, len(df))
sample_df = df.sample(SAMPLE, random_state=42).reset_index(drop=True)

feat_rows = []
for _, row in sample_df.iterrows():
    a_c = clean_text(str(row["article"])[:400])
    q_c = clean_text(str(row["question"]))
    o_c = clean_text(str(row[row["answer"]]))
    feats = get_lexical_features(a_c, q_c, o_c)
    feat_rows.append(feats)

feat_names = [
    "jaccard(A,Q)", "jaccard(A,O)", "jaccard(Q,O)",
    "len_article", "len_question", "len_option",
    "contain(Q→A)", "contain(O→A)", "contain(O→Q)",
    "sym_diff(Q,O)"
]
feat_df = pd.DataFrame(feat_rows, columns=feat_names)
feat_df["article_words"] = sample_df["article_words"].values
feat_df["question_words"] = sample_df["question_words"].values
feat_df["avg_option_words"] = sample_df["avg_option_words"].values
feat_df["is_correct"] = (sample_df["answer"] == "A").astype(int)  # proxy

corr = feat_df.corr()

fig, ax = plt.subplots(figsize=(13, 10))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.4, ax=ax,
            annot_kws={"size": 7})
ax.set_title("Lexical Feature Correlation Heatmap\n"
             "(lower triangle only — symmetric matrix)", fontsize=13)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
save(fig, "05_correlation_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# 6. FEATURE RELATIONSHIP ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
print("\n[6/7] Feature relationship analysis ...")

# 6a. Article length vs question length — scatter
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(sample_df["article_words"], sample_df["question_words"],
                alpha=0.25, s=10, c="#4878CF")
m, b, r, p, _ = stats.linregress(sample_df["article_words"], sample_df["question_words"])
x_line = np.linspace(sample_df["article_words"].min(), sample_df["article_words"].max(), 100)
axes[0].plot(x_line, m * x_line + b, color="red", linewidth=1.5,
             label=f"r={r:.3f}  p={p:.3g}")
axes[0].set_title("Article Length vs Question Length", fontsize=11)
axes[0].set_xlabel("Article Words")
axes[0].set_ylabel("Question Words")
axes[0].legend(fontsize=9)

# 6b. Avg option length by answer label
opt_by_ans = df.groupby("answer")["avg_option_words"].mean()
axes[1].bar(opt_by_ans.index, opt_by_ans.values,
            color=["#4878CF", "#6ACC65", "#D65F5F", "#B47CC7"],
            edgecolor="white")
axes[1].set_title("Average Option Length by Correct Answer Label", fontsize=11)
axes[1].set_xlabel("Correct Answer")
axes[1].set_ylabel("Avg Option Words")
for i, (lbl, val) in enumerate(opt_by_ans.items()):
    axes[1].text(i, val + 0.05, f"{val:.2f}", ha="center", fontsize=9)
plt.tight_layout()
save(fig, "06_feature_relationships.png")

# 6c. Pair-plot of top lexical features
fig = plt.figure(figsize=(10, 8))
pair_cols = ["jaccard(A,Q)", "jaccard(A,O)", "jaccard(Q,O)",
             "contain(Q→A)", "contain(O→Q)"]
sub_feat = feat_df[pair_cols].copy()
pg = sns.pairplot(sub_feat, diag_kind="kde", plot_kws={"alpha": 0.25, "s": 8})
pg.fig.suptitle("Pair-Plot: Top Lexical Features", y=1.01, fontsize=12)
pg.fig.savefig(os.path.join(PLOT_DIR, "07_feature_pairplot.png"), dpi=120, bbox_inches="tight")
plt.close("all")
print("  [Saved] 07_feature_pairplot.png")

# ══════════════════════════════════════════════════════════════════════════════
# 7. SUMMARY REPORT
# ══════════════════════════════════════════════════════════════════════════════
print("\n[7/7] Summary ...")
print()
print("╔" + "═"*58 + "╗")
print("║" + "  EDA SUMMARY REPORT".center(58) + "║")
print("╠" + "═"*58 + "╣")
print(f"║  Total rows (raw)         : {len(df_raw):>10,}                  ║")
print(f"║  Valid rows (after clean) : {len(df):>10,}                  ║")
print(f"║  Removed rows             : {len(df_raw)-len(df):>10,}                  ║")
print("╠" + "═"*58 + "╣")
for opt in OPTIONS:
    cnt = ans_counts.get(opt, 0)
    pct = cnt / len(df) * 100
    print(f"║  Answer '{opt}' count          : {cnt:>7,}  ({pct:.1f}%)              ║")
print("╠" + "═"*58 + "╣")
print(f"║  Avg article length       : {df['article_words'].mean():>10.1f} words          ║")
print(f"║  Avg question length      : {df['question_words'].mean():>10.1f} words          ║")
print(f"║  Avg option length        : {df['avg_option_words'].mean():>10.1f} words          ║")
print("╠" + "═"*58 + "╣")
print(f"║  Missing values           : {'None' if mv_df.empty else 'Present (see heatmap)':<28}  ║")
print(f"║  Plots saved to           : ./eda_plots/  (7 files)         ║")
print(f"║  Cleaned CSV saved to     : dev_cleaned.csv                 ║")
print("╚" + "═"*58 + "╝")
print()
print("  Pipeline:  python eda.py  →  python main.py  →  streamlit run ui/app.py")
print("\n✅  EDA complete.\n")
