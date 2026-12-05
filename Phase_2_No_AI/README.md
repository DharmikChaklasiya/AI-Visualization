# Phase II (Human-Only): FinBERT Interpretability (IG & SHAP)

**Members:** Dharmik Chaklasiya and Saranajjan Senthilkumar  
**Model:** `ProsusAI/finbert`  
**Dataset:** `data/predictions/pred_tweets.csv` (9,543 financial tweets)

---

## 1. What we are doing
In Phase I, we observed that FinBERT frequently misclassifies financial tweets when strong surface sentiment words (such as `gains`, `margin`, `down`, or `beats`) conflict with the actual financial meaning of the sentence.

In Phase II, we open the model using two complementary token-attribution methods - **Integrated Gradients (IG)** and **SHAP** - to:
1. Inspect a shared disagreement example (*"Grubhub gains a bear on margin view"*, `row_id = 70`).
2. Compare recurring token drivers across four groups (**disagreements** vs. **correct predictions**) on an identical 80-tweet sample ($n = 20$ per group, `random_state = 42`).
3. Quantify how strongly IG and SHAP agree at the token level across all 80 tweets (1,882 content tokens).

---

## 2. Where is what (folder structure)

```text
Phase_2_No_AI/
├── README.md                                  # This overview file
├── ig_analysis_final.ipynb                    # Integrated Gradients notebook (executed)
├── finbert_shap_submission.ipynb              # SHAP notebook (executed)
├── shap_vs_ig_comparison.md                   # Joint IG vs. SHAP comparison report
│
├── ig_outputs/                                # Exported IG tables & figures
│   ├── plot_explanation.md                    # Explanations for all 5 IG plots
│   ├── ig_sample.csv                          # 80 sampled row_ids (20/group, seed=42)
│   ├── group_ig_checks.csv                    # Convergence delta checks per group
│   ├── group_ig_tokens.csv                    # Token-level IG scores (1,882 tokens)
│   ├── single_tweet_ig_contributions.csv      # Focus tweet (row_id=70) IG scores
│   ├── group_confidence_comparison.png        # FinBERT confidence boxplot (4 groups)
│   ├── single_tweet_ig_tokens.png             # Focus tweet IG bar chart
│   ├── group_ig_top_tokens.png                # 2x2 top recurring IG tokens
│   ├── group_ig_vs_shap_scatter.png           # Pooled IG vs. SHAP scatter plot
│   └── group_ig_vs_shap_corr_boxplot.png      # Per-tweet IG-SHAP Pearson r boxplot
│
└── shap_outputs/                              # Exported SHAP tables & figures
    ├── shap_sample.csv                        # Matching 80 sampled row_ids
    ├── group_shap_tokens.csv                  # Token-level SHAP scores (1,882 tokens)
    └── *.png                                  # SHAP plots
```

---

## 3. Shared experimental setup
To ensure a fair apples-to-apples comparison between both notebooks:
- **Dataset:** `data/predictions/pred_tweets.csv` (9,543 rows, no missing values or duplicates).
- **Groups:** `Bearish -> Bullish` (80), `Bullish -> Bearish` (210), `Bearish -> Bearish` (1,123), and `Bullish -> Bullish` (1,152).
- **Matched Sample:** 20 tweets per group (`random_state = 42`), verified 80/80 identical `row_id`s between `ig_sample.csv` and `shap_sample.csv`.
- **Attribution Target & Baseline:** Raw logit of FinBERT's predicted class, using `[PAD]` as the baseline for content tokens while keeping `[CLS]` and `[SEP]` fixed.

---

## 4. How to reproduce
1. **Install dependencies:**
   ```bash
   pip install transformers torch captum shap pandas numpy matplotlib
   ```
2. **Data placement:** Keep `pred_tweets.csv` at `data/predictions/pred_tweets.csv` (both notebooks also check the current directory and `/content/` for Colab).
3. **Run the notebooks:**
   - Run `finbert_shap_submission.ipynb` to generate `shap_outputs/group_shap_tokens.csv` and SHAP plots.
   - Run `ig_analysis_final.ipynb` to generate `ig_outputs/` and automatically merge `shap_outputs/group_shap_tokens.csv` in Section 7 for the 80-tweet IG vs. SHAP comparison.

---

## 5. Key findings at a glance
- **Trigger-word reliance:** Both IG and SHAP confirm that FinBERT leans heavily on directional cue words. Correct predictions are driven by strong, clear cues (`down`, `misses`, `revenue`; `up`, `beats`), whereas disagreements often occur when a single cue (`gains`, `down`, `low`) or framing word (`after`, `vs`) outweighs context.
- **Strong IG–SHAP agreement:** Across all 80 matched tweets (1,882 tokens), IG and SHAP achieve a median **60% top-5 token overlap** (3/5 tokens), **100% sign agreement** on shared top-5 tokens in every group, and a median per-tweet Pearson correlation of **$r = 0.684$** (highest on `Bearish -> Bearish` at `0.756`, lowest on `Bearish -> Bullish` at `0.640`).