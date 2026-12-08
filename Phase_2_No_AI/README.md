# Phase II (Human-Only): FinBERT Explainability (SHAP & Integrated Gradients)

**Members:** Dharmik Chaklasiya and Saranajjan Senthilkumar  
**Model:** `ProsusAI/finbert`  
**Dataset:** `data/predictions/pred_tweets.csv` (9,543 financial tweets)

## 1. What we are doing

In Phase I, we observed that FinBERT frequently misclassifies financial tweets when strong surface sentiment words (such as `gains`, `margin`, `down`, or `beats`) conflict with the actual financial meaning of the sentence.

In Phase II, we open the model in a single unified notebook (`finbert_shap_ig_analysis.ipynb`) using two complementary token-attribution methods — **Permutation SHAP** and **Integrated Gradients (IG)** — to:

1. Verify that `ProsusAI/finbert` reproduces 100% (80/80) of the saved Phase I predictions.
2. Inspect a shared disagreement example (*"Grubhub gains a bear on margin view"*, `row_id = 70`) side-by-side with SHAP and IG.
3. Compare recurring token drivers across four groups (**disagreements** vs. **correct predictions**) on an identical 80-tweet sample ($n = 20$ per group, `random_state = 42`).
4. Test whether disagreements have weaker upward token support than correct predictions (95% bootstrap intervals).
5. Quantify how strongly IG and SHAP agree at the token level across all 80 tweets (1,882 content tokens).

## 2. Where is what (folder structure)

```text
Phase_2_No_AI/
├── README.md                                  # This overview file
├── finbert_shap_ig_analysis.ipynb             # Unified SHAP + IG notebook (final submission)
├── shap_vs_ig_comparison.md                   # Joint IG vs. SHAP comparison write-up
│
└── outputs/                                   # Exported tables & 7 non-duplicated figures
    ├── shared_sample_80.csv                   # 80 sampled row_ids (20/group, seed=42)
    ├── single_tweet_shap_vs_ig.csv            # Focus tweet (row_id=70) SHAP & IG scores
    ├── group_ig_tokens.csv                    # Token-level IG scores (1,882 tokens)
    ├── group_ig_checks.csv                    # IG convergence delta checks per group
    ├── group_shap_tokens.csv                  # Token-level SHAP scores (1,882 tokens)
    ├── group_shap_checks.csv                  # SHAP split-half stability & upward support
    ├── group_ig_vs_shap_stats.csv             # Per-tweet top-5 overlap, sign agreement & Pearson r
    ├── group_confidence_comparison.png        # FinBERT confidence boxplot (4 groups)
    ├── single_tweet_ig_vs_shap.png            # Side-by-side SHAP vs. IG bar chart (row_id=70)
    ├── group_ig_top_tokens.png                # 2x2 top recurring IG tokens
    ├── group_shap_top_tokens.png              # 2x2 top recurring SHAP tokens
    ├── shap_wrong_vs_correct.png              # 95% bootstrap intervals (Disagreement - Correct)
    ├── group_ig_vs_shap_scatter.png           # Pooled IG vs. SHAP scatter plot (1,882 tokens)
    └── group_ig_vs_shap_corr_boxplot.png      # Per-tweet IG-SHAP Pearson r boxplot (4 groups)
```

## 3. Shared experimental setup

To ensure a fair apples-to-apples comparison between SHAP and Integrated Gradients:

* **Dataset:** `data/predictions/pred_tweets.csv` (9,543 rows, 0 missing values, 0 duplicates).
* **Groups:** `Bearish -> Bullish` (80), `Bullish -> Bearish` (210), `Bearish -> Bearish` (1,123), and `Bullish -> Bullish` (1,152).
* **Matched Sample:** 20 tweets per group (`random_state = 42`), shared across both methods.
* **Attribution Target & Baseline:** Raw logit of FinBERT's predicted class, using `[PAD]` as the baseline for content tokens while keeping `[CLS]` and `[SEP]` fixed.

## 4. How to reproduce

1. **Install dependencies:**

   ```bash
   pip install transformers torch captum pandas numpy matplotlib
   ```

2. **Data placement:** Keep `pred_tweets.csv` at `data/predictions/pred_tweets.csv` (the notebook also checks `../data/predictions/pred_tweets.csv`, the current directory, and `/content/` for Colab).

3. **Run the unified notebook:**
   * Open and run `finbert_shap_ig_analysis.ipynb` top-to-bottom. All CSV tables and the 7 figures will be saved automatically to `outputs/`.

## 5. Key findings at a glance

* **Trigger-word reliance:** Both SHAP and IG confirm that FinBERT leans heavily on directional cue words. Correct predictions are driven by strong, clear cues (`down`, `misses`, `revenue`; `up`, `beats`), whereas disagreements often occur when a single cue (`gains`, `down`, `low`) or framing word (`after`, `vs`) outweighs context.
* **Strong SHAP–IG agreement:** Across all 80 matched tweets (1,882 tokens), SHAP and IG achieve a median **60% top-5 token overlap** (3/5 tokens), **100% sign agreement** on shared top-5 tokens in every group, and a median per-tweet Pearson correlation of $r = 0.684$ (highest on `Bearish -> Bearish` at `0.756`, lowest on `Bearish -> Bullish` at `0.640`).