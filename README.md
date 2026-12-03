# DS701 Final Project: What Yelp Review Text Tells Us

**Team:** Becky Marcus, Ganbei Kan, Natalie Quintana
**Course:** DS701, Fall 2026

## Objective

We analyze 10,000 Yelp reviews of 524 Pittsburgh-area businesses (December 2005 to December 2015) to answer three questions about what a review's text reveals:

1. **Rating from text:** If you only read a review's words, how well can a model tell whether it is low (1–2 stars), mid (3 stars) or high (4–5 stars), and which words drive that prediction?
2. **Topics:** Without using star ratings, do reviews form interpretable topics, and how do those topics relate to rating and to time?
3. **Useful votes:** Does writing a longer review increase the number of "useful" votes it receives, and what other factors confound this?

The full questions and our causal diagram for Question 3 are in [`QUESTIONS.md`](QUESTIONS.md).

## Repository structure

```
DS701_final_project/
├── README.md                 this file
├── QUESTIONS.md              the three research questions + causal diagram
├── final-project.pdf         assignment description
├── Causal Diagram.jpg        assumed causal structure for Question 3
├── data/
│   └── review.json           10,000 Yelp reviews, one JSON record per line
├── final_notebook.ipynb      ★ the combined analysis: Questions 1, 2 and 3 in one notebook
├── Natalie Notebook.ipynb    working notebook for Question 1
├── Ganbei_notebook.ipynb     working notebook for Question 2
└── causal_analysis.ipynb     working notebook for Question 3
```

**Start with `final_notebook.ipynb`.** It contains all three analyses with explanations after each step. The individual notebooks are the working versions each question was developed in.

## How to run

```bash
pip install pandas numpy scikit-learn scipy matplotlib seaborn statsmodels jupyter
jupyter notebook final_notebook.ipynb
```

Then choose **Kernel → Restart & Run All**. The data loads from `data/review.json` (Question 2) or from the course URL (Questions 1 and 3), so an internet connection is needed for the first section. A full run takes a few minutes; the k-means sweeps in Question 2 are the slowest part.

**Data cleaning:** all three analyses drop 7 duplicate reviews (the same user posting the same text about the same business twice), leaving **9,993 reviews**.

## Major results

### Question 1: Predicting the rating group from text

TF-IDF (stop words kept, single words + word pairs, min_df = 2) with class-balanced logistic regression (L2), tuned on a validation split and tested once on a held-out 20%.

| | Accuracy | Macro F1 |
|---|---|---|
| Always predict "high" (baseline) | 0.627 | 0.257 |
| **Our model (test set)** | **0.771** | **0.687** |

- Works best on clearly positive (F1 0.87) and negative (0.73) reviews; mid reviews are hard (0.47) and are more often mistaken for high (101) than low (61).
- **Top words:** low = *not, worst, terrible, rude, minutes*; mid = *but, ok, decent, however*; high = *great, delicious, amazing, love*.
- Removing stop words hurt, because sklearn's list includes *not, no, but, however, never*. Lasso (L1) kept only 335 of 81,253 features but scored lower (0.65 vs 0.68).

### Question 2: Topics in review text

TF-IDF → truncated SVD (100 dimensions, LSA) → L2-normalize → k-means with k = 10. Star ratings were used only after clustering.

- **k = 10** was chosen because the elbow plot is flat, the silhouette has a small local peak at k = 10, and k = 10 is the smallest k where the clear subjects each get their own topic.
- **Six clear subject topics** (28% of reviews): pizza, coffee & tea, beer bars & hot dogs, Pittsburgh sandwiches, hotels and hair salons. Four broad topics hold the other 72%: general praise, restaurant meal details, stores & shopping, and car & customer service.
- **Rating:** mean stars range from **3.12** (restaurant meal details) and 3.28 (car & customer service) to **4.09** (hair salons) and 4.02 (coffee & tea). Chi-square p ≈ 10⁻²⁶⁴, but the effect is modest (Cramér's V ≈ 0.19), and part of it comes from sentiment words the clustering picked up.
- **Time:** car & customer service, restaurant meals and pizza grew in share from 2005–08 to 2015, while stores & shopping fell. The shift is significant but very small (Cramér's V ≈ 0.06).
- **Robustness:** ARI 0.60–0.64 across random seeds and 0.54 for an alternative pipeline. NMF independently finds pizza, sandwiches, hotels, beer and coffee (overall ARI 0.31).

### Question 3: Review length and useful votes

Poisson regression of useful votes on log word count, star rating, the reviewer's and business's prior review counts, and review age, with standard errors clustered by both business and reviewer.

- **Longer reviews get more useful votes:** doubling a review's length is associated with about **49% more useful votes** (95% CI 39%–60%), or about 59% after adjusting for review content (TF-IDF/SVD components).
- **Other factors:** reviewers with more prior reviews (coefficient 0.35 on log prior reviews), older reviews (0.17 per year, since they have had longer to collect votes) and more extreme ratings (0.22 on rating extremity) also get more useful votes.
- The model is well calibrated by star rating (observed/predicted 0.97–1.03), but the data are overdispersed (Pearson dispersion ≈ 2.4), which the clustered standard errors partly address.
- These are associations from observational data: the causal diagram in `QUESTIONS.md` shows the confounders we adjusted for, and unmeasured ones (e.g. reviewer reputation outside this sample) may remain.

## How we used AI

We used AI assistants (Claude) as a coding and writing aid. Every result in this repository comes from code we ran ourselves in our own notebooks.

| Question | How AI was used |
|---|---|
| Q1 (Natalie) | Explaining how to write the code and methods like TF-IDF and macro F1; I then went through the notebook block by block to check accuracy and changed anything that needed it. |
| Q2 (Ganbei) | Explaining pandas, matplotlib, TF-IDF, SVD, silhouette and ARI while learning them; drafting the explanation cells after each code cell; writing the k-check cell that tests which subjects get their own topic at each k; reviewing the pipeline, which surfaced the duplicate reviews, the need for effect sizes (Cramér's V) next to p-values, and the sentiment overlap between topics and ratings; formatting the write-up; and git help for the pull request. |
| Q3 (Becky) | *[Becky: describe how AI was used for Question 3.]* |

### Reflections on challenges AI presented

- **Results depend on the environment.** When the AI reran our code with different library versions, k-means produced slightly different clusters (in its run, k = 10 merged hair salons into another topic; in ours it did not). We learned to trust only the outputs from our own Restart & Run All, never numbers produced elsewhere.
- **AI-written text goes stale.** After we dropped 7 duplicate reviews, k-means reshuffled the topics and every AI-drafted interpretation (topic numbers, sizes, ratings, test statistics) became wrong. We had to rerun everything and rewrite each explanation against the new outputs.
- **Plausible claims need evidence.** The AI drafted a justification for k = 10 and a list of failed experiments that were not yet backed by cells in our notebook. We either added the code that produces the evidence (the k-check cell) or removed the claim.
- **Partly run notebooks mislead.** At one point half of the Question 2 notebook showed outputs from an older run with different topic labels. Checking execution order before trusting any output became part of our routine.
- **Useful as a critic, not a decision-maker.** AI was most valuable when it questioned our analysis (non-independent reviews, circularity between sentiment and rating, significance vs. effect size). Deciding what to report, and how strongly, remained our job.

## Limitations

- **Small, narrow sample:** 524 businesses in one metro area. Some topics are mostly one business (55% of sandwich reviews come from a single restaurant).
- **Non-independent reviews:** reviews cluster by business and by reviewer (the 10 largest businesses supply 20% of reviews), so plain p-values and bootstrap intervals are too optimistic.
- **Bag-of-words text features** ignore word order, which hurts mixed 3-star reviews in Question 1 and forces each review into a single topic in Question 2.
- **Observational data:** none of the relationships in Questions 2 and 3 are causal estimates without the assumptions stated in the causal diagram.
