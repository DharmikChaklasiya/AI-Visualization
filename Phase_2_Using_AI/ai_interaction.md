## Prompt used: 
### Attachments: 
FinBert_Insights_CAPTUM.ipynb, investigation.ipynb, df_bear_butpred_bull.csv, df_bull_but_pred_bear.csv, pred_tweets.csv, rise_context_manual_review.csv, rise_counterfactual_predictions.csv, rise_frequency_by_actual_predicted.csv, shap_token_agg_bear_pred_bull.csv, shap_token_agg_bull_pred_bear.csv, shap_token_agg_bull_true_positive.csv, shap_token_comparison_error_directions.csv, shap_token_consistency_bear_pred_bull.csv, shap_token_occurences_bear_pred_bull.csv
### prompt
i have these investigation notebooks and data available from finbert.

This is the task goal:
What did the model learn?
In this phase, you will investigate how the model produces particular predictions or outputs, ideally continuing directly from where Phase 1 left off. For example, try to dig into the behaviors you found in Phase I. This means opening the black box (weights, representations, attention, gradients).
You might compare how different input groups are organized in the learned representation space, or investigate how these representations change from one layer to another. If you train or fine-tune the model yourself, you may also examine when a particular behavior emerges during training or visualize how input representations change across checkpoints. You may use explanation techniques such as saliency maps, attention maps, LIME, SHAP, and K-nearest neighbors, or other techniques. Each pair should use at least two techniques and compare or combine the insights they provide.
The goal is not simply to visualize how the model represents an arbitrary set of examples, but to understand which regions of the representational space are associated with different behaviors or input groups. For example, instead of displaying several saliency maps and describing them individually, you might hypothesize that the model relies more heavily on background information for an error group discovered in Phase I. You would then compare saliency maps across correct and incorrect examples to understand whether this difference is consistent.

please prepare me a new jupyter notebook that fulfills the criteria for this phase and makes solid plotting

## Answer:

I'll start by reading your two existing notebooks and the larger CSVs. That tells me which model and tokenizer you used and what Phase I found, so the new notebook continues from it.

Hugging Face is blocked from this sandbox, so I can't download FinBERT here. I'll check whether I can install the Python stack and test the notebook end-to-end with a small stand-in BERT.

The ML stack installed, so I can test the notebook against a small stand-in BERT, though not the real FinBERT. Before writing any chart code I'll skim the dataviz guidance.

Palette check: the gray "neutral" slot is intentionally achromatic, and I'll pair color with markers and direct labels throughout. Next I'll write the notebook builder.

Now I'll build the stand-in test model: a tiny BERT with a tokenizer trained on your tweets. It's only for exercising the code and layout, not for any real results.

It ran end-to-end on the first pass. Now I'll check the printed outputs and look at the figures.

All cells ran with no errors. Next I'll look at the figures for layout problems.

Now I'll apply the fixes: integer layer ticks, collision-free labels and legends in A2, C1, D2 and F2a, and the code oddities I noticed.

The notes about changed files are just my own edits. I'll check the fixed figures.

One last layout fix: the y-labels in F1 collide. After that I'll build the clean, output-free notebook and compile-check every cell.

I've built the Phase II notebook, but I haven't run it on the real FinBERT, so it has no real results yet. This sandbox can't reach Hugging Face. I ran every cell, and the saved figures, against a small BERT I trained on your tweets as a stand-in. All 38 cells ran without errors and the figures render cleanly. The numbers from that run mean nothing. The version I'm sending has its outputs cleared.

**What it does**

It continues from your Phase I findings and tests four hypotheses about the two error groups (`bear→bull` 80 tweets, `bull→bear` 210 tweets). Each hypothesis uses at least two techniques, and the notebook compares or combines them:

- **H1, direction words have a fixed polarity.** The notebook checks this with:
  - Integrated Gradients (IG) word effects, from Captum, which you already used.
  - Swapping *rise* for *fall* in your 67 tweets that contain "rise".
  - A controlled template test: subjects that are bad when they rise (crude inventories, yields) against subjects that are good when they rise (profits, sales).
  - Activation patching of *rise* → *fall*, which shows which layer and token position carries the direction information.
- **H2, where the error arises.** It compares three readouts across all layers: linear probes, a k-NN vote and position on the negative→positive centroid axis. It also adds a logit lens (the model's own head applied to each layer) and a UMAP of the representation space at three depths. The TF-IDF neighbourhood from Phase I is included for contrast.
- **H3, attention versus attribution.** It compares attention, rollout, IG and your Phase I SHAP. A masking test then checks which one actually breaks the wrong prediction, against a random baseline.
- **H4, formatting tokens (URLs, tickers, punctuation) push predictions.** It tests this by category, using both attention and IG.

The last section builds a summary of each hypothesis from the numbers computed earlier, with the rules written out in the code. The verdicts are simple counting heuristics, so read them next to the figures.

**What to expect when you run it**

- Point it at your files with `PHASE2_DATA`, or leave the default `../data/predictions`. It finds your CSVs even with the hash prefixes. The model defaults to `ProsusAI/finbert`.
- The first cell after loading prints how closely the notebook's predictions match your Phase I predictions. It should be close to 100 percent. If it isn't, the groups follow the current model and it warns you.
- On CPU, IG on about 650 tweets is the slowest step, around 10–20 minutes. You can lower it with `PHASE2_IG_N` and `PHASE2_IG_STEPS`. The model features and IG results are cached in `cache_phase2/`.
- It needs `captum`, and `umap-learn` is optional (it falls back to PCA). It was only tested with a recent `transformers` release.

The notebook states the hypotheses up front and writes its conclusions from the computed numbers, so it doesn't claim results I haven't seen. Once you've run it, check that the markdown and the summary agree with what the figures show.

Files are in /home/claude:
- FinBert_Phase2_What_Did_The_Model_Learn.ipynb

## Output:
FinBert_Phase2_What_Did_The_Model_Learn.ipynb (took a long time actualy verifying and running)