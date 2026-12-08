# Phase II (Human-only): SHAP vs. Integrated Gradients Comparison

**Members:** Dharmik Chaklasiya and Saranajjan Senthilkumar  
**Model:** `ProsusAI/finbert`  
**Dataset:** `data/predictions/pred_tweets.csv` (9,543 tweets)  
**Notebook:** `finbert_shap_ig_analysis.ipynb`

## 1. Goal (from Phase I to Phase II)
In Phase I, we noticed that FinBERT often makes mistakes when a tweet contains strong positive or negative words (like `gains`, `margin`, or `beats`) that do not match the actual financial meaning of the sentence.

In Phase II, we opened the model in a single unified notebook (`finbert_shap_ig_analysis.ipynb`) using two attribution methods—**Permutation SHAP** and **Integrated Gradients (IG)**—to see which tokens push FinBERT's predictions in disagreements vs. correct predictions, and to check whether both methods tell the same story.

## 2. Shared setup
To make the comparison fair, both methods run inside the same pipeline with identical settings:
- **Same data:** `pred_tweets.csv` (9,543 tweets, 0 missing values, 0 duplicates; 100% prediction agreement verified on the 80-tweet sample).
- **Same 4 groups:** Bearish → Bullish (80), Bullish → Bearish (210), Bearish → Bearish (1,123), and Bullish → Bullish (1,152).
- **Same 80-tweet sample:** 20 tweets per group (`random_state=42`), saved in `outputs/shared_sample_80.csv`.
- **Same baseline and target:** `[PAD]` baseline (keeping `[CLS]` and `[SEP]` fixed) and explaining the raw logit of FinBERT's predicted class.

## 3. Single-tweet comparison: `"Grubhub gains a bear on margin view"`
- **True label:** Bearish (`negative`)  
- **FinBERT prediction:** Bullish (`positive`, logit `+1.518` vs. baseline `-0.507`)

| Pos | Token | SHAP | IG | Comparison |
|---:|---|---:|---:|---|
| 5 | `gains` | +0.866 | +0.892 | Both rank it as a top positive driver |
| 9 | `margin` | +0.616 | +1.133 | Both rank it as a top positive driver |
| 4 | `##b` | +0.263 | +0.288 | Both positive and similar size |
| 7 | `bear` | +0.118 | -0.352 | **Disagree on sign** |
| 8 | `on` | -0.113 | +0.389 | **Disagree on sign** |
| 1 | `gr` | +0.017 | -0.345 | **Disagree on sign** |

**What we see:**
- **Where they agree:** Both SHAP and IG clearly point to `gains` and `margin` as the two main tokens pushing FinBERT to predict `positive`. This supports our Phase I idea that FinBERT reacts to surface trigger words instead of reading `"gains a bear"` as getting a bearish analyst rating.
- **Where they differ:** IG gives `bear` a clear negative score (`-0.352`), meaning FinBERT did notice the negative word, just not enough to beat `gains` and `margin`. SHAP gives `bear` a small positive score (`+0.118`). They also disagree on smaller tokens like `on` and the first subword `gr`.

## 4. Group-level comparison (80 tweets)
Merging `outputs/group_ig_tokens.csv` and `outputs/group_shap_tokens.csv` on `(row_id, position)` aligned **1,882 content tokens across all 80 sampled tweets**:

| Group | Median Top-5 Overlap | Shared Top-5 Sign Agreement | Median Per-Tweet Pearson $r$ |
|---|---:|---:|---:|
| Bearish → Bullish (n=20) | 0.600 | 1.000 | 0.640 |
| Bullish → Bearish (n=20) | 0.600 | 1.000 | 0.694 |
| Bearish → Bearish (n=20) | 0.600 | 1.000 | 0.756 |
| Bullish → Bullish (n=20) | 0.600 | 1.000 | 0.689 |

- **Top-5 token overlap (median across 80 tweets):** `0.60` (3 out of 5 tokens) in all four groups.
- **Sign agreement on shared top-5 tokens:** `1.00` (100%) in all four groups—whenever both methods pick the same important token, they agree on its direction.
- **Token-level Pearson correlation (IG vs. SHAP):** `0.684` overall per-tweet median (`0.682` pooled across all 1,882 tokens). Agreement is highest on clear `Bearish -> Bearish` tweets (`0.756`) and lowest on `Bearish -> Bullish` disagreements (`0.640`), where mixed cues make token attributions noisier.
- **Recurring tokens:** Both methods highlight the same top recurring cues in the 2×2 group plots (`outputs/group_ig_top_tokens.png` and `outputs/group_shap_top_tokens.png`): `down`, `misses`, and `revenue` for `Bearish -> Bearish`; `up`, `beats`, and `toyota` for `Bullish -> Bullish`; `down` and `low` for `Bullish -> Bearish`; and `gains` and `vs` for `Bearish -> Bullish`.

## 5. Main takeaways and limitations
- **What FinBERT learned:** Both methods show that FinBERT relies heavily on individual sentiment cue words. Correct predictions are backed by strong, clear cues (`down`, `misses`, `up`, `beats`), while disagreements happen when a single trigger word (`gains`, `down`, `low`) or neutral framing word (`after`, `vs`) overrides the actual context.
- **Why comparing two methods helped:** Across 80 tweets, IG and SHAP tell a consistent story (100% sign agreement on shared top-5 tokens, median $r = 0.684$), which increases confidence in our Phase II findings. On ambiguous tweets like the Grubhub example, comparing both methods also shows where attributions diverge—IG reveals that `bear` actually pulled against `positive`, whereas SHAP alone might suggest FinBERT missed it.
- **Limitations:**
  - Both methods depend on the `[PAD]` baseline; a `[MASK]` baseline could change the scores.
  - WordPiece splits company names and rarer words into subwords (e.g., `Grubhub` → `gr`, `##ub`, `##hu`, `##b`, or `mer` from *merger*), which makes individual subword scores harder to interpret.
  - Both methods use numerical approximations: IG uses `n_steps=50` (leaving small convergence deltas, with occasional outliers up to `0.736`), and SHAP uses 64 antithetic permutations on the focus tweet and 8 permutations per tweet on the 80-tweet group sample.
  - The group comparison covers 80 sampled tweets (20 per group), not the entire dataset.