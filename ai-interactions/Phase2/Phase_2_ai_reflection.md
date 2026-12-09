# AI Reflection – Phase 2

**AI-aided pair**
| First name | Last name | Student ID |
|---|---|---|
| Matthias | Jenewein | k52201944 |
| Henry-Willy | Lechner | k12007370 |

## 1. How we used GenAI

We used ChatGPT as a development and analysis assistant to move beyond a conventional accuracy score and investigate *how* FinBERT reached incorrect sentiment predictions. The AI helped us design the Phase II notebooks, select Explainable AI (XAI) techniques, generate analysis code.

ChatGPT helped us combine several complementary approaches rather than relying on one explanation:

- Layer-wise linear probes, k-NN classification and sentiment-axis projection.
- Logit-lens analysis of the model's own classifier applied at every layer.
- `[CLS]` and WordPiece attention, including attention rollout.
- Integrated Gradients and comparison with Phase I SHAP results.
- Token deletion, word swapping, template counterfactuals and activation patching.
- Interactive and static visualisations for individual and aggregate evidence.

## 2. How AI influenced our analysis

It impacted the analysis in a big way, because of the level of detail we were able to engage in (e.g. in the layer-wise analysis).
-> We could dive deeper into disecting what the FinBert model is doing.

## 3. Failure patterns

It showed clear failure patterns when it was not given context, e.g. we tried to start of the Phase 2 with barely any context, but this resulted in barely anything interesting. When we gave ChatGPT more context and provided sources (a huge reference of this project is: https://embeddings-explained.lingvis.io/), it generated outputs in the desired direction.

## 4. Best practices we found

Providing full context and actually checking what it is doing in the individual steps (Phase_2_Using_AI/ai_interaction.md). Otherwise it has a "choice overload", and chooses the most basic/averaged approach on how to fulfill the task.

## 5. Comparison with the human-only pair

The human-only pai focused mostly on the output-side of the model. E.g. what is the outcome of this model when I feed it this combination of words and came to a similar conclusion as the AI-aided pair (few key-words push the classification). However, the problem is more nuanced, naively we can say that yes, words like "up" and "down" push the model into a direction, but when asking why is that, we need a deeper investigation in to the layers and different techniques like Shap and IG to actually test gain insights.