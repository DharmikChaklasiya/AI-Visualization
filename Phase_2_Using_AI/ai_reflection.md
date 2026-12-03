# AI Reflection – FinBERT Explainability Dashboard

**AI-aided pair**

| First name | Last name | Student ID |
|---|---|---|
| first-name | last | k........ |
| first-name | last | k........ |

**Group:** AI and VIS - Finance Project · **Model:** FinBERT · **Data:** Twitter Financial News

Detailed record: `ai-interactions/phase2_ai_pair_log.md`

## 1. How we used GenAI

We used ChatGPT as a development and analysis assistant to move beyond a conventional accuracy score and investigate *how* FinBERT reached incorrect sentiment predictions. The AI helped us design the Phase II notebook, select Explainable AI (XAI) techniques, generate analysis code, and interpret the resulting plots.

We continued with the two Phase I error groups:

- **80 bear→bull errors:** Tweets labelled negative but predicted positive.
- **210 bull→bear errors:** Tweets labelled positive but predicted negative.

The underlying model was ProsusAI/FinBERT, loaded with the Hugging Face Transformers library. We used the fresh model predictions as the experimental ground truth and verified 100% agreement with the Phase I predictions.

ChatGPT helped us combine several complementary approaches rather than relying on one explanation:

- Layer-wise linear probes, k-NN classification and sentiment-axis projection.
- Logit-lens analysis of the model's own classifier applied at every layer.
- `[CLS]` and WordPiece attention, including attention rollout.
- Integrated Gradients and comparison with Phase I SHAP results.
- Token deletion, word swapping, template counterfactuals and activation patching.
- Interactive and static visualisations for individual and aggregate evidence.

## 2. What we investigated

The Phase II notebook tested four hypotheses:

1. **H1 – Context-free polarity:** FinBERT assigns fixed bullish or bearish meanings to direction cues such as *rise*, *up*, *fall*, *down* and *cut*, regardless of context.
2. **H2 – Where the error is born:** The incorrect sentiment is already present in FinBERT's representations and is not repaired by deeper layers.
3. **H3 – Attention is not the explanation:** Attention identifies visible cues, but gradient attribution and causal interventions are more faithful explanations.
4. **H4 – Formatting drives errors:** Repeated `/`, `$`, ticker, URL and punctuation tokens are systematically assigned extra attribution in the error groups.

The following plot groups document these investigations.

### 00 — Error groups

The error-group plot summarises the 80 bear→bull and 210 bull→bear tweets and compares the fresh predictions with the Phase I dataset. This provided a sanity check before the deeper representation and attribution analyses.

### A1 — Layer-wise representation probes

We trained linear sentiment probes on correctly classified tweets and applied them to every layer of the error tweets. Both mean-pooled embeddings and `[CLS]` states were tested.

The mean-pooled representation already assigned the wrong class to about:

- 46% of bear→bull errors.
- 50% of bull→bear errors.

At the final `[CLS]` layer, the wrong class was assigned to 95% of bear→bull errors and 91% of bull→bear errors. The `[CLS]` probe first became persistently wrong at layer 9 for bear→bull errors and layer 1 for bull→bear errors.

These plots support H2: for these tweets, the incorrect evidence is present early and becomes stronger rather than being repaired.

### A2 and A3 — k-NN, sentiment-axis and PCA plots

The k-NN plots compare error tweets with correctly classified neighbours in learned embedding space. The sentiment-axis plots project representations onto a negative-to-positive centroid axis.

All three learned-space readouts—probes, k-NN and centroid projection—generally place the error tweets near their incorrect sentiment category. PCA maps at selected layers provide a visual representation of this movement through the network.

TF-IDF k-NN is also shown as a Phase I lexical-space baseline. It shows that learned representations differ from, but also preserve aspects of, surface word similarity.

### B — Logit lens

The logit-lens plot applies FinBERT's final pooler and classifier to the `[CLS]` state at every layer. It is a heuristic because the classifier was trained for the final layer, so we interpret it together with the probes.

The median decision layer was layer 12 for both error groups and for correct negative and positive examples. Thus, the lens usually commits the final prediction at the top of the network, but it does not contradict the probe finding that the error information is already readable much earlier.

### C1 and C2 — Attention

The attention-enrichment plots measure where `[CLS]` pays attention across word categories in the final layers and through attention rollout.

Up-cue words are strongly enriched in bear→bull errors, while down-cue words are strongly enriched in bull→bear errors. The dedicated `rise`-attention plots found 67 tweets containing that word and identify heads that focus strongly on it.

However, attention is a description of information flow, not proof of causation. The later deletion test tested whether attention-ranked words really controlled the prediction.

### D1 and D2 — Integrated Gradients

The example plots show token-level IG contributions for individual tweets. Positive values push the bullishness score upward and negative values push it downward.

The word-forest plots aggregate these contributions across groups. In bear→bull errors, up-cue words push toward the wrong class by an average of 1.26 logits, with a 95% bootstrap confidence interval of 0.92–1.63. This effect is present in 33 of 80 tweets.

In bull→bear errors, down-cue words push toward the wrong class by an average of 1.70 logits, with a 95% confidence interval of 1.37–2.03. This effect is present in 53 of 210 tweets.

### D3 — Category-level attribution

The category plots divide IG attribution into up cues, down cues, ratings, function words, content words, numbers, tickers/hashtags, URLs and punctuation. They compare absolute attribution share and net directional evidence in both error groups and correct references.

One important result is that formatting tokens do not receive substantially more attribution in errors:

- Bear→bull errors: 19.0% versus 18.5% for correct negative tweets; `p = 0.969`.
- Bull→bear errors: 20.2% versus 18.7% for correct positive tweets; `p = 0.274`.

This does not support H4.

### E — Method agreement

This plot compares Phase I SHAP, IG and attention by correlating word-level rankings within individual tweets.

The median agreement was:

- SHAP–IG: 0.36.
- Attention–absolute IG: 0.27 for bear→bull errors.
- Attention–absolute IG: 0.23 for bull→bear errors.

SHAP and IG are more aligned than attention and IG, but even their agreement is only moderate. No method should therefore be treated as equivalent to another.

### F1 — Token-deletion faithfulness

In this causal test, the top words identified by IG, attention or random selection were replaced with `[MASK]`, and the prediction was measured again.

After masking three words:

| Error group | IG | Attention | Random |
|---|---:|---:|---:|
| Bear→bull | 77.5% flip | 58.8% flip | 35.5% flip |
| Bull→bear | 75.2% flip | 58.1% flip | 31.9% flip |

IG-ranked words are the most effective at changing the prediction. This supports H3: attention is a useful descriptive signal but is less faithful than gradient attribution under direct intervention.

### F2a — Rise-swap counterfactuals in real tweets

For every real tweet containing *rise*, we replaced *rise* with *fall* or *increase*.

Replacing *rise* with *fall* reduced the net positive-minus-negative score by 0.70 in truly bearish tweets and 1.33 in truly bullish tweets. Replacing it with *increase* had a much smaller effect. The result suggests that FinBERT applies a generally bullish prior to *rise*, even though a rise can be financially bearish in cases such inventories, yields or inflation.

### F2b — Controlled templates

We combined good-when-rising subjects and bad-when-rising subjects with rising and falling verbs.

A context-sensitive model would assign reversed slopes to the two subject categories. Instead:

- 100% of bad-when-rising subjects kept a positive rising-minus-falling slope.
- The mean bad-subject slope was 0.615.
- The mean good-subject slope was 1.218.

This supports H1. The model strongly favours the lexical polarity of the verb and is less sensitive to whether rising is desirable for the subject.

### F3 — Activation patching

The final causal analysis compared clean tweets containing *rise* with corrupted twins containing *fall*. It restored clean hidden states at the changed word, `[CLS]`, the remaining words and `[SEP]`.

The patching plot shows that *rise*-related information begins at the changed word position and is progressively accumulated into `[CLS]`. `[CLS]` restoration reaches more than 50% at layer 12, immediately before the final prediction.

This explains one mechanism for the fixed direction-cue effect, but only for *rise→fall* and not every possible model error.

## 3. How AI influenced our analysis

AI had the strongest influence in broadening the analysis and structuring the evidence. It helped us translate the Phase I observations into testable hypotheses and choose methods that answer different questions:

- Probes ask what information is encoded.
- Logit lenses ask how close the model's own classifier is to a decision.
- Attention asks where information can flow.
- IG asks how model output is locally affected by token embeddings.
- Deletion, swaps and patching ask how interventions change the output.

The dashboard is intended to remain exploratory. It presents aggregate evidence and allows individual tweets to be inspected, but it does not by itself prove that FinBERT uses the displayed word exactly as the plot suggests.

The human group members remained responsible for checking that labels, datasets and source code matched the project, selecting relevant interpretations and deciding which conclusions were justified.

## 4. Failure patterns and limitations

The Phase II plots provide useful evidence, but all XAI results require careful interpretation:

- **Small error groups:** There are 80 bear→bull and 210 bull→bear errors. Word-level findings should not be overgeneralised.
- **Small repeated examples:** Cue-word results rely on relatively few repeated occurrences.
- **Probes are representational readouts:** A probe can detect information without demonstrating that the model causally uses it.
- **Logit lens is approximate:** Applying the trained final head to intermediate `[CLS]` states is only a heuristic.
- **Attribution is baseline-dependent:** IG uses padding-token embeddings as a baseline and the target score `logit(positive) − logit(negative)`.
- **IG completeness was imperfect:** The mean relative completeness error was 0.456. This is high and indicates that more integration steps would improve the IG approximation.
- **Tokenization complicates interpretation:** WordPiece splits words into pieces. Attributions are merged by word ID, but the original split can still affect the result.
- **Softmax confidence is not calibrated certainty:** Probabilities describe the model's output distribution, not necessarily the probability that it is correct.
- **Attention is not an explanation by itself:** High attention does not prove causal control; low attention does not prove that a token is irrelevant.
- **Market-label conventions matter:** A rise in inventories or yields can be bearish even though the word *rise* is generally positive. The dataset's market-direction convention may legitimately differ from everyday interpretation.
- **Limited scope:** The analysis covers positive-versus-negative disagreements. Neutral errors are not included.
- **Intervention scope:** Template and activation-patching tests isolate direction cues. They explain one mechanism but not every type of FinBERT error.

## 5. Best practices we found

- Use predictions already collected for the dataset, but verify that fresh predictions agree with them.
- Define error groups explicitly and compare each with correctly classified reference tweets.
- Combine representational, descriptive and causal methods.
- Cache expensive model passes and state extractions so they can be reproduced.
- Preserve all three logits or probabilities while also reporting the positive-minus-negative score.
- Merge WordPiece pieces into words before visualising and aggregating attributions.
- Use bootstrap confidence intervals or significance tests in aggregate, while avoiding exact conclusions from single examples.
- Compare IG with SHAP and attention before selecting one explanation.
- Validate explanations by masking or swapping tokens, not only by observing high-attribution words.
- Distinguish model behaviour from the real-world financial meaning of a phrase.
- Record model name, random seed, maximum sequence length, IG steps and baseline to support reproducibility.

## 6. Next steps

The overall conclusion is that FinBERT's errors are associated with a strong, context-insensitive direction-word prior. The evidence supports H1 and H2, supports H3 under the token-deletion test, and does not support H4.

This conclusion should be communicated carefully. It does not prove that FinBERT has learned the exact rule “rise is positive,” nor does it prove that every error has the same cause. It is a consistent explanation supported by early representations, word attribution, word swaps and activation patching.

Potential next steps include:

- Re-running IG with more steps to reduce completeness error.
- Analysing neutral-related errors.
- Comparing different FinBERT fine-tuning checkpoints to see when direction-word priors appear.
- Training a small adapter on bear→bull errors and re-running layer probes to identify which representations change.
- Expanding context-sensitive templates beyond one-word verb swaps.
- Measuring whether an adapter or targeted data augmentation reduces the context-free cue effect.
- Combining aggregate statistical evidence with individual explanations in the interactive dashboard.
