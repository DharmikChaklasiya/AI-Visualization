## Overview

The `Phase II notebook` investigates why FinBERT makes two types of sentiment errors:

- **80 bear→bull errors:** genuinely bearish tweets predicted as positive.
- **210 bull→bear errors:** genuinely bullish tweets predicted as negative.

It compares model representations, attention, gradient attribution, and direct input interventions. All plots use:

- Vermillion for negative/bearish.
- Grey for neutral.
- Blue for positive/bullish.
- Purple for bear→bull errors.
- Green for bull→bear errors.

## Plot-by-plot findings

### 00 — Error groups

**`00_error_groups.png`** establishes the experimental populations and compares fresh predictions with the Phase I predictions. The agreement was 100%, confirming that the same error groups could be used.

### A1 — Layer-wise probes

**`A1_probe_layers.png`** trains linear sentiment probes on mean-pooled and `[CLS]` representations from every model layer.

It shows that the errors are already encoded incorrectly very early:

- At mean pooling, wrong-class predictions begin at about 46% for bear→bull and 50% for bull→bear tweets.
- By the final `[CLS]` layer, the probe predicts the wrong class for 95% and 91%, respectively.
- `[CLS]` first becomes persistently wrong at layer 9 for bear→bull and layer 1 for bull→bear.

This strongly supports **H2: the mistake is born in the representations and not repaired in later layers**.

### A2 — k-NN and sentiment-axis geometry

**`A2_axis_knn.png`** uses two independent representations:

- k-NN among correctly classified tweets.
- Projection onto the negative-to-positive class-centroid axis.

The TF-IDF k-NN result from Phase I is included for comparison.

The k-NN and centroid readouts generally agree that error tweets occupy the region associated with their incorrect prediction. It also suggests that FinBERT’s learned geometry differs from surface lexical similarity, although the lexical neighbourhood already contains some bias toward the wrong class.

### A3 — PCA maps

**`A3_maps.png`** plots tweet representations in 2D at selected layers using PCA.

The maps show whether error tweets migrate toward the wrong sentiment cluster as representations pass through the network. They provide visual confirmation of the probe and k-NN results but, because PCA is a lossy projection, are interpreted as secondary evidence rather than definitive proof.

### B — Logit lens

**`B_logit_lens.png`** applies the final classification head to `[CLS]` states from every layer.

The median first-decision layer is 12 for both error groups and for the correct negative/positive groups. In other words, the standard logit lens does not reveal a cleaner “early mistake versus late mistake” pattern. It mainly confirms that the model commits strongly at the final layer.

The tiny difference between reconstructed final logits and actual logits indicates that the head is being applied reliably, while the lens itself remains a heuristic.

### C1 — Attention enrichment

**`C1_attention_enrichment.png`** measures where `[CLS]` attention goes across the final layers and through attention rollout.

Attention is grouped into:

- Up and down cues.
- Rating cues.
- Function words.
- Content words.
- Numbers.
- Tickers or hashtags.
- URLs.
- Punctuation.

For bear→bull errors, up-cue words are noticeably enriched in the late attention pattern. In bull→bear errors, down-cue words receive more attention than correct positive references. These differences show that attention is sensitive to direction words, but they do not establish that attention caused the prediction.

### C2 — `Rise` attention heads

**`C2_rise_heads.png`** isolates tweets containing the word *rise* and identifies which heads and layers assign attention to it.

The analysis found 67 tweets containing *rise*. The plot examines:

- Whether any head focuses disproportionately on *rise*.
- Which attention heads contribute the strongest directional signal.
- Whether `rise` attention differs between correct and error groups.

Attention to *rise* is concentrated rather than distributed randomly, but a later faithfulness test shows that attention ranking does not necessarily identify the most causal words.

### D1 — Integrated-Gradients examples

**`D1_examples.png`** shows individual tweet-level Integrated Gradients (IG).

Positive IG values push toward bullish/positive sentiment; negative values push toward bearish/negative sentiment. It demonstrates that direction words, especially *rise*, *up*, *down*, and *cuts*, can dominate individual error explanations.

The target score was `logit(positive) − logit(negative)`.

### D2 — Direction-cue word forest plots

**`D2_word_forest.png`** compares aggregate IG effects for the main cue words.

It found:

- **Bear→bull:** *up* words contribute a mean `+1.26` logit toward bullishness, with a 95% CI of `+0.92 to +1.63`.
- **Bull→bear:** *down* words contribute a mean `+1.70` logit toward bearishness, with a 95% CI of `+1.37 to +2.03`.

The effect is present in 33 of 80 bear→bull errors and 53 of 210 bull→bear errors. The forest plot therefore supports the fixed-polarity interpretation of direction cues.

### D3 — Category and evidence-balance plots

**D3a** and **D3b** compare IG contributions by word category.

One panel measures the share of absolute attribution assigned to each category. Another measures signed IG toward the bullish or bearish class. A final scatter plot compares each tweet’s total positive and negative evidence.

The key finding is that a small set of semantically salient direction words can supply a strong directional push, while many tweets contain competing bullish and bearish evidence.

### E — Explanation-method agreement

**`E_method_agreement.png`** compares word-by-word rankings from:

- Phase I SHAP.
- Integrated Gradients.
- Attention and absolute IG.

There were 40 matched tweets and 549 word pairs in the SHAP–IG comparison. The median Spearman correlation was:

- **SHAP–IG: 0.36**
- **Attention–|IG|: 0.27** for bear→bull errors.
- **Attention–|IG|: 0.23** for bull→bear errors.

The methods agree only moderately. SHAP and IG capture more similar signals than attention and IG. This indicates that internal attention is not a complete explanation of token importance.

### F1 — Token-deletion faithfulness test

**`F1_deletion.png`** masks 1–5 words ranked by:

- Integrated Gradients.
- Attention.
- Random selection.

It records whether masking changes the prediction and how much the bullishness score moves.

After masking three words:

- Bear→bull: IG **0.775**, attention **0.588**, random **0.355** flip rate.
- Bull→bear: IG **0.752**, attention **0.581**, random **0.319** flip rate.

IG-ranked masking consistently breaks wrong predictions most effectively, while attention performs better than random but substantially worse than IG.

This is the notebook’s strongest evidence supporting **H3: attention is less faithful than gradient attribution**.

### F2a — Real-world *rise* counterfactuals

**`F2a_rise_counterfactuals.png`** replaces *rise* with *fall* or *increase* in all 67 real tweets containing that word.

Across the 67 tweets:

- **Rise→fall** decreased the net positive-minus-negative score by about `1.33` for truly bullish tweets and `0.70` for truly bearish tweets.
- **Rise→increase** had only a small effect.
- The rise→fall effect was significantly stronger for positive tweets than for negative tweets in this wild-text sample, but both directions moved negative.

This supports the idea that *rise* has a strong built-in bullish polarity even when the surrounding domain makes a rise bearish.

### F2b — Controlled word templates

**`F2b_templates.png`** constructs 10 bad-when-rising subjects and 10 good-when-rising subjects, combining them with rising/falling verbs and tails.

A context-sensitive model should have opposite slopes for the two subject groups. Instead:

- 100% of bad-when-rising subjects had positive rise-minus-fall slopes.
- Mean slope: **0.62** for bad subjects.
- Mean slope: **1.22** for good subjects.

This is much more consistent with a general positive polarity for rising verbs than with context-sensitive interpretation.

### F3 — Activation patching

**`F3_patching.png`** creates clean and corrupted pairs by changing *rise* to *fall*. It patches clean hidden states into the corrupted run at:

- The word position.
- `[CLS]`.
- Other words.
- `[SEP]`.

The experiment used 55 pairs with a sufficiently large clean-corrupted score difference.

It found that:

- *Rise* affects the model from early layers onward.
- The `[CLS]` representation becomes important in later layers.
- `[CLS]` restoration crosses 50% at layer 12.

This indicates that direction information is initially introduced around the changed word and later accumulated into `[CLS]`, which drives the final decision.

## Hypothesis verdicts

| Hypothesis | Verdict | Conclusion |
|---|---|---|
| **H1: Direction cues have context-free polarity** | Supported | *Rise/up/gains* are treated positively and *down/cut/lower* negatively even across contexts where that interpretation is semantically questionable. |
| **H2: Errors appear early and remain unrepaired** | Supported | Mean-pooled embeddings already classify many errors incorrectly, and `[CLS]` probes remain wrong at the final layer. |
| **H3: Attention is less faithful than gradient attribution** | Supported | IG consistently identifies words whose removal causes larger prediction changes than attention-ranked or random words. |
| **H4: Formatting tokens systematically cause errors** | Not supported | URLs, tickers, and punctuation were not attributed significantly differently in errors versus correctly classified tweets of the true class. |

## Main conclusion

The investigation suggests that FinBERT learns and later applies a strong, context-insensitive polarity for financial direction words. The error mechanism is also largely present in early representations and becomes difficult to repair. Attention is useful for describing where information flows, but gradient attribution and causal interventions provide stronger evidence of what actually influences the prediction.

The format/hypothesis was not substantiated: punctuation, URLs, and tickers do not appear to contribute systematically more to the errors than to correct predictions.

## Limitations

- The two error groups are relatively small: 80 and 210 tweets.
- Probe accuracy describes what is linearly readable, not necessarily what the model causally uses.
- Logit lens is a heuristic for a head trained on only the final layer.
- IG depends on the padding baseline and the positive-minus-negative target function.
- The IG completeness error was 0.456, which is substantially above the desired 0.1 threshold and indicates that this calculation should be repeated with more IG steps.
- Controlled templates test fixed word-level polarity but cannot represent every real-world financial context.
- Activation patching is limited to *rise→fall* pairs.