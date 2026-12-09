# AI Reflection – Midpoint (Phase I)

**AI-aided pair**
| First name | Last name | Student ID |
|---|---|---|
| Dharmik | Chaklasiya | K51849432 |
| Saranajjan | Senthilkumar | k12442723 |

**Group:** AI and VIS - Finance Project · **Model:** FinBERT · **Data:** Twitter Financial News (train split)
Detailed record: [`ai-interactions/phase1_ai_pair_log.md`](ai-interactions/phase1_ai_pair_log.md)

## 1. How we used GenAI
**Dharmik Chaklasiya** 

Claude (with a Hugging Face Hub connector) for planning, code, statistics, figures and fact checks; details in section 2 and log #1–#7, #11.

2026-11-07 — Saranajjan Senthilkumar:

ChatGPT suggested verdicts and notes for 120 neutral-labelled disagreements. I reviewed and accepted all suggestions without changes, then uploaded the CSV. This was AI-assisted annotation with human verification, not independent annotation.

## 2. How AI influenced our analysis
2026-11-03 — Saranajjan Senthilkumar

I reviewed B2 and B3 with ChatGPT’s assistance. The review produced suggestions to mark the 0.9 threshold in B2, describe word associations without implying causation in B3, and investigate whether “misses” co-occurs with “beats.” These remain suggestions; no plot changes have been implemented.

**Dharmik Chaklasiya** 

I used Claude for most of the pipeline: reviewing our plan, writing the baseline and analysis notebooks, testing patterns statistically and drawing the figures. It also had a Hugging Face connector, so it could check FinBERT's config and the dataset sizes against the source files (log #5).
AI shaped our analysis in three ways. It proposed the main hypothesis, that the dataset's *Neutral* means "no stance on a stock" while FinBERT judges tone (#6). It suggested testing every pattern on the whole split, with Fisher tests and confidence intervals, instead of reading examples. And when the group ruled out a second model, it proposed the probability triangle as a FinBERT-only replacement for the MiniLM map (#7).
Rejected or changed: the MiniLM/UMAP map (group decision, #3) and the synthetic edit set (group decision).


## 3. Failure patterns
2026-11-03 — Saranajjan Senthilkumar

Runnable AI-generated code does not automatically support reliable conclusions. Results from a small, balanced sample may not reflect performance across the dataset’s natural class distribution. Maximum softmax scores should not be treated as calibrated probabilities of correctness, and words associated with errors should not automatically be interpreted as their causes. These limitations require broader evaluation, calibration checks, and manual inspection before drawing conclusions.

**Dharmik Chaklasiya**

- **Recalled facts presented as knowledge:** FinBERT's label order came from memory before it was verified (F1).
- **Code that only fails when run:** pandas incompatibilities, a broken string escape that left an old figure in place, and an export cell that would have overwritten Sarang's reviewed CSV (F8, F10).
- **Arbitrary settings:** cue-word lists, number of clusters, and a first topic clustering that put most tweets into one group (F4, F7).
- **Plausible but unproven interpretations:** the "why" is a hypothesis until the manual review and the blind check support it (F6, F9).


## 4. Best practices we found
2026-11-03 — Saranajjan Senthilkumar

Map labels by meaning rather than assuming numeric IDs match between the model and dataset. Preserve all three sentiment scores, verify outputs after execution, and report sample sizes alongside error rates. Use row-normalized confusion matrices to compare classes with different frequencies. Inspect complete tweets before interpreting disagreements, and document which AI suggestions were accepted, modified, or left unverified.

**Dharmik Chaklasiya**
Turn every AI-stated fact into an assertion or a check against the source. Ask for sample sizes and significance with every claimed pattern. Judge figures by rendering them, not by reading the code. Write down your own interpretation before reading the AI's. Keep AI-assisted annotations separate from independent human ones.


## 5. Comparison with the human-only pair
2026-11-03 — Saranajjan Senthilkumar

Both pairs use FinBERT and the agreed train split, while developing their investigations separately. Our comparison should examine the questions explored, visualization choices, verification effort, and evidence supporting conclusions. My initial experience shows that AI can accelerate implementation, but we have not yet completed a structured comparison demonstrating whether it improved the depth or quality of the investigation.

**Dharmik Chaklasiya** _(first draft written with Claude from our AI log, Matthias' `Phase_1_report/Groups-comparison.md` and the midpoint feedback; reviewed and edited by me; see log #15)_

**Insights found or missed.** Both pairs reached the same core conclusion from different directions: FinBERT reacts to single trigger words rather than to the meaning of the whole tweet. The human-only pair showed this with trigger-word examples and a sentence embedding. We showed it with word associations (B3), the *beats + misses* case (B6) and FinBERT ignoring the sign of price moves (C2). Two things only the AI-aided pair found: that error rates depend strongly on the topic (earnings and macro news vs. dividend announcements, B4/E2), and that most "Neutral" errors are disagreements about what Neutral means rather than clear model mistakes (manual review D2: 28% clear mistakes, 58% ambiguous). We did not look at simple input properties such as tweet length in depth; the human-only pair did.

**Visualization choices.** With AI we built more and more specialised views: a probability triangle of FinBERT's softmax scores, a word2vec map with clusters and sub-clusters, slice plots with 95% confidence intervals, and a short explanation under every figure. The human-only pair used fewer, simpler plots; the midpoint feedback asked them to add titles and axis labels. We agree with Matthias that our plots look better, but polish is not the same as insight: several of our figures needed several rounds before they were readable (F5, layout fixes in #7 and #13).

**Breadth and depth.** AI clearly increased breadth (3 notebooks, 15 figures, 7 tested hypotheses) and, to a lesser extent, depth (sub-clusters in E3, the manual review). The midpoint feedback asked the human-only pair for "more specific insights about model behavior" and did not criticise our analysis. That points the same way, although it partly reflects how the work was presented in the video.

**Speed vs. verification.** AI made us much faster at writing code and plots. Checking it took real time, though: we logged 11 failure patterns (F1–F11). These included facts stated from memory, code that only broke when executed (twice on string escaping), a cell that would have overwritten our manual review, arbitrary settings (word lists, number of clusters, UMAP parameters), and review verdicts suggested by ChatGPT and accepted without change. Overall we saved time, but only because we ran every notebook end to end and looked at every rendered figure.

**Confidence.** I agree with Matthias that confidence has two layers. Statistically our conclusions are better supported: every pattern is tested on the full train split with significance tests, and the main topic finding appears with two independent methods (TF-IDF in B4, word2vec in E2). Personally we understand the human-only pair's conclusions better than some of our own pipeline, because we did not write every line ourselves. Our weakest point is the manual review: the verdicts were AI-suggested, and the planned blind check (D3) was not completed. So the claim "most Neutral errors are ambiguous labels" rests partly on AI judgement.

