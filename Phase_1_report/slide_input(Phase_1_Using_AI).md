# Phase I · AI-aided pair: input for the final video

**Pair:** Dharmik Chaklasiya & Saranajjan Senthilkumar · **Suggested length:** about 2 minutes, 5 slides
**All figures:** `Phase_1_Using_AI/figures/` · **Label the slides clearly as "Phase I · AI-aided pair"**

**Our question:** why does FinBERT give a sentiment to tweets that people labelled *Neutral*?
**Setup:** FinBERT on the train split (9,543 tweets), black box (only inputs, outputs and softmax scores).

---

## Slide 1 · How big is the problem?
**Figure:** `A1_errors_counts_and_pct.png`

**Say:** "FinBERT gets 71% right, but 60% of all 2,747 errors are Neutral tweets that it calls Bearish or Bullish. A quarter of all Neutral tweets get a sentiment."

**Point at:** left panel, the two longest bars (*Neutral → Bearish*, *Neutral → Bullish*); right panel, the middle row (true Neutral), its orange and blue parts.

---

## Slide 2 · Where does it happen? (word2vec, as suggested in the feedback session)
**Figures:** `E1_w2v_map.png` (left) + `E2_w2v_cluster_errors.png` (right)

**Say:** "Every dot is a tweet; similar wording sits close together. The errors are not spread evenly but depend on the topic: in earnings headlines 59% of Neutral tweets get a sentiment, in coronavirus/Fed/economy/China news 51%. Dividend and results announcements: only 3–4%."

**Point at:** E1, the orange area in the lower centre; E2, the two top dots vs. the bottom ones.

---

## Slide 3 · Why? Trigger words
**Figure:** `B3_neutral_trigger_words.png`

**Say:** "Neutral tweets that FinBERT calls Bearish contain bad-news words that are not about a stock: *virus, court, protesters, strike*. The ones it calls Bullish contain *beats, revenue, record, deal*. Same conclusion as the human-only pair: FinBERT reacts to single trigger words."

**Point at:** the top bars in each panel.

---

## Slide 4 · Numbers are ignored
**Figure:** `C2_signed_moves.png`

**Say:** "FinBERT mostly ignores the sign of a price move: tweets with '+x%' that people labelled Bullish are called Neutral 56% of the time."

**Point at:** the large grey part of the lower bar.

---

## Slide 5 · Is it really the model's fault?
**Figure:** `D2_review_verdicts.png`

**Say:** "We reviewed 120 of these errors by hand: only 28% are clear model mistakes, 58% are ambiguous. In this dataset 'Neutral' means 'no stance on a stock', while FinBERT judges the tone of the news. Caveat: ChatGPT suggested the verdicts and Sarang checked them."

**Point at:** the orange part (*model_mistake*) vs. the large grey part (*ambiguous*).

---

**Closing line:** "FinBERT reacts to tone and single words, not to what a tweet means for a stock."

## Optional, if there is time
| Figure | One sentence |
|---|---|
| `B6_beats_misses.png` | "When a tweet contains both *beats* and *misses*, FinBERT says Bullish 58% of the time." |
| `B7_china_bearish.png` | "China-related tweets are labelled Bearish 23% of the time but predicted Bearish 41%, even without negative words." |

## For the AI4Vis reflection slide
- AI made us faster and broader (3 notebooks, 15 figures, 7 tested hypotheses).
- It also cost checking time: 11 logged failure patterns (bugs, facts from memory, arbitrary settings, AI-suggested review verdicts).
- Details: `ai_reflection_midpoint.md` (section 5) and `ai-interactions/phase1_ai_pair_log.md`.
