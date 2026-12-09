"""
Plain-language guide text for the Streamlit dashboard (no Streamlit / torch imports).

Every statement here describes something the code or the saved results actually contain:
the dataset (dataset/Dataset-description.md), the 5 per-domain specialists, the three
IndoBERT variants (config.py), the synonym-substitution perturbation at 10 / 20 / 30 % of
the words with an IndoBERT cosine gate of [0.80, 0.95] (perturbation_engine.py), and the
two evaluation bases (full test set vs matched subset, evaluation_engine.summarize_model_results).
"""

from typing import Dict, List, Tuple

APP_TITLE = "Indonesian clickbait detection: how reliable is it?"
APP_SUBTITLE = (
    "An interactive report on how well IndoBERT models spot clickbait headlines, "
    "and how much that changes on a new topic or after words are swapped for synonyms."
)

# ─────────────────────────────────────────────────────────────────────────────
# TAB NAMES (plain words first, research question second)
# ─────────────────────────────────────────────────────────────────────────────

TAB_START = "Start here"
TAB_OVERVIEW = "1. Overall accuracy"
TAB_SHIFT = "2. New topics"
TAB_PERTURB = "3. Reworded headlines"
TAB_BAYES = "4. Statistical evidence"
TAB_LIVE = "5. Try a headline"
TAB_SUMMARY = "6. Summary & downloads"

TABS: List[str] = [TAB_START, TAB_OVERVIEW, TAB_SHIFT, TAB_PERTURB, TAB_BAYES, TAB_LIVE, TAB_SUMMARY]

# (tab, question it answers, what you can do, needs extra setup?)
TAB_GUIDE: List[Tuple[str, str, str, str]] = [
    (TAB_OVERVIEW, "How good is each model on topics it was trained for, and on topics it was not? (RQ2)",
     "Compare in-domain and cross-domain scores for the three models.", "No"),
    (TAB_SHIFT, "Which topic-to-topic transfers lose the most? (RQ1)",
     "Read the 5x5 heatmap and the Source Drop / Target Drop tables.", "No"),
    (TAB_PERTURB, "Does swapping words for synonyms (10 / 20 / 30 %) hurt the model? (RQ3)",
     "See how the score moves from Clean to Low, Medium and High, and how many predictions flip.", "No"),
    (TAB_BAYES, "Are the differences real or just noise?",
     "Read the credible intervals for every comparison in the study.", "No"),
    (TAB_LIVE, "What does a trained model say about my own headline? (RQ4)",
     "Type a headline, optionally reword it, and see both predictions.", "Yes: torch + trained checkpoints"),
    (TAB_SUMMARY, "What are the main findings in plain language?",
     "Read the findings and the limits, and download them.", "No"),
]

# ─────────────────────────────────────────────────────────────────────────────
# START HERE
# ─────────────────────────────────────────────────────────────────────────────

WHAT_IS_THIS = """
**What is this?** A dashboard for a thesis on **clickbait detection in Indonesian news headlines**.
It lets you explore the results of three IndoBERT models (**base**, **large** and **lite**) that
classify a headline as *clickbait* or *non-clickbait*.

**What problem does it address?** A clickbait detector that scores well on the topics it was trained
on may not stay reliable in real use, where headlines come from other topics and are worded
differently. This dashboard measures two things:

1. **Topic shift**: what happens when a model trained on one news topic is tested on another.
2. **Wording changes**: what happens when words in a headline are replaced by synonyms.
"""

DATA_AND_MODELS = """
- **Data:** 5,000 Indonesian news headlines from CNN Indonesia, Kompas, Detik, Tempo and Tribun News,
  1,000 in each of five topics (called *domains*): **Technology, Politics, Health, Sport, Education**.
  Three annotators labelled each headline *clickbait* or *non-clickbait* (Fleiss' kappa 0.72).
- **Models:** three IndoBERT variants: **base**, **large** and **lite**. For each variant, five
  *specialists* were trained, one per domain, so every model has 5 specialists.
- **Test set:** 15% of each domain, i.e. 150 headlines per domain (750 in total). Each specialist is
  scored on its own domain's test set and on the four other domains' test sets.
"""

STEPS: List[Tuple[str, str]] = [
    ("Pick a model in the sidebar (optional).",
     "The sidebar choice drives the heatmap (tab 2), the detail tables (tab 3) and the live demo (tab 5). Tabs 1, 4 and 6 always cover all three models."),
    ("Read tab 1 for the headline numbers.",
     "It shows how well the models do on their own topic (in-domain) versus another topic (cross-domain)."),
    ("Open tab 2 to see where the model struggles.",
     "The heatmap shows every source-to-target pair; green means a higher score and red a lower one."),
    ("Open tab 3 to see the effect of rewording.",
     "Clean, Low, Medium and High are scored on the same headlines, so the change is due to the rewording only."),
    ("Use tab 4 when you need to know whether a difference is reliable.",
     "It gives the statistical evidence behind the comparisons in tabs 1 to 3."),
    ("Try your own headline in tab 5 (if set up), then read tab 6 for the summary.",
     "Tab 6 lists the findings and the limits of the study and lets you download them."),
]

INPUTS = """
**You do not need to upload anything to read the results.** Tabs 1 to 4 and 6 read the saved
evaluation files automatically:

| What | Where it comes from | Needed for |
|---|---|---|
| Evaluation results (`<model>/complete_evaluation.json`) | the *Results folder* in the sidebar (found automatically) | tabs 1, 2, 3, 6 |
| Bayesian results (`statistical_analysis/statistical_analysis.json`) | same folder | tab 4 (and part of tab 6) |
| A headline you type | the text box in tab 5 | tab 5 only |
| Trained checkpoints (`<checkpoint root>/<model>/<Domain>/best_model.pt`) and `torch` | your machine | tab 5 only |

**Choices you can make:** the model (sidebar), the metric (drop-down in tabs 2 and 3), the domain and
perturbation level (tab 5).
"""

TWO_BASES = """
**Two sets of headlines are used, and their numbers must not be compared with each other.**

| | Full test set | Matched subset |
|---|---|---|
| Headlines | all 150 per domain (750) | only headlines that could be reworded at *all three* levels (361 of 750) |
| Used for | in-domain, cross-domain, Source/Target Drop (**the main performance result**) | Clean / Low / Medium / High |
| Why | the fairest measure of model performance | Clean, Low, Medium and High use *identical* headlines, so a change in F1 is caused by the rewording and not by a different set of headlines |

Each tab shows a banner saying which set it uses.
"""

LIMITS = [
    "One training run (one seed) and one checkpoint per model and domain. Results describe these checkpoints, not every possible training run.",
    "Rewording results use only headlines that could be reworded at all three levels (361 of 750), which favours headlines that are easy to reword.",
    "Nobody checked by hand that a headline keeps the same label after its words are replaced.",
    "The statistical model completed with warnings: it fits the middle of the data well but not the extremes (see tab 4).",
    "The live demo (tab 5) is only available when torch and the trained checkpoints are installed on the machine running this dashboard.",
]

# ─────────────────────────────────────────────────────────────────────────────
# GLOSSARY (term, plain-language meaning)
# ─────────────────────────────────────────────────────────────────────────────

GLOSSARY: List[Tuple[str, str]] = [
    ("Clickbait / non-clickbait", "The two classes. A clickbait headline tries to provoke curiosity (sensational words, teasing questions, withheld information). In the data, label 1 is clickbait and 0 is non-clickbait."),
    ("Domain", "The news topic: Technology, Politics, Health, Sport or Education."),
    ("Specialist", "A model fine-tuned on one domain only. Each model variant has five."),
    ("In-domain", "A specialist tested on the test headlines of **its own** domain."),
    ("Cross-domain", "A specialist tested on the test headlines of **another** domain. There are 20 such source-to-target pairs."),
    ("Accuracy", "Share of headlines classified correctly. Can look good when one class is much larger than the other."),
    ("Macro-precision", "Of the headlines the model labelled a class, how many truly were that class. Averaged over both classes."),
    ("Macro-recall", "Of the headlines that truly were a class, how many the model found. Averaged over both classes."),
    ("Macro-F1", "Combines macro-precision and macro-recall into one number from 0 to 1 (higher is better). Both classes count equally, so it is a better headline measure than accuracy when the classes are unbalanced. This study's main metric."),
    ("Source Drop (SD)", "Score of the source specialist on its own domain minus its score on the target domain. Positive = it loses performance when moved to the new topic."),
    ("Target Drop (TD)", "Score of the target specialist on its own domain minus the source specialist's score on that domain. Positive = the source specialist is worse than a model trained on the target topic."),
    ("Perturbation", "Replacing some words in a headline with synonyms from a thesaurus. Replacements must keep the part of speech, must not be antonyms, and must stay close in meaning (IndoBERT cosine similarity between 0.80 and 0.95)."),
    ("Clean / Low / Medium / High", "The original headline, and versions with about 10 %, 20 % and 30 % of words replaced."),
    ("Prediction flip %", "Share of headlines whose predicted class changed after rewording. 0 % means no prediction changed."),
    ("95% credible interval (CI)", "The range that, given the model and the data, contains the true value with 95 % probability. If it excludes 0 the effect is considered clear; if it includes 0 the data cannot tell the effect from zero."),
    ("P(>0)", "Probability that the effect is positive. Values near 0.5 mean no direction is favoured; near 1 (or 0) means the direction is fairly certain."),
    ("R-hat, ESS, divergences", "Checks that the statistical model was fitted reliably. Wanted: R-hat at most 1.01, large ESS (the number of effectively independent draws), and 0 divergences."),
    ("Posterior predictive check (PPC)", "Compares scores simulated from the fitted model with the real ones. A flagged issue means the model does not reproduce some feature of the data, here the extreme low and high scores."),
]

# ─────────────────────────────────────────────────────────────────────────────
# PER-TAB "HOW TO READ THIS" TEXT
# ─────────────────────────────────────────────────────────────────────────────

OVERVIEW_HELP = """
**Question answered (RQ2):** how much does performance change between a topic the model was trained on
and a topic it was not?

**How to read it**
- **In-domain ("own topic" bar)** = the average of the five specialists, each tested on its own domain.
- **Cross-domain ("another topic" bar)** = the average over the 20 source-to-target pairs.
- **Gap** = in-domain minus cross-domain. A bigger gap means the model depends more on the topic it was trained on.
- Use the metric drop-down to switch between Macro-F1, accuracy, macro-precision and macro-recall. Macro-F1 is the main one.
- The chart's vertical axis starts at 0.7 so the differences are visible.
"""

SHIFT_HELP = """
**Question answered (RQ1):** when a specialist meets a new topic, how much does it lose?

**How to read the heatmap**
- Each **row** is the specialist (the topic it was trained on). Each **column** is the test headlines it was scored on.
- The **diagonal** (same topic) is the in-domain score. Everything off the diagonal is cross-domain.
- **Green = higher score, red = lower.** A red cell is a hard transfer.

**How to read Source Drop and Target Drop**
- *Source Drop*: how much the specialist loses when moved from its own topic to the other one.
- *Target Drop*: how much worse that specialist is than a specialist trained on the target topic.
- Values are in score points (0.05 = 5 points on a 0 to 1 scale). **Positive means performance was lost.**
- The two mean values in the summary table are always equal; look at the per-pair table to see where they differ.

**What to do with it:** if you plan to apply a specialist to another topic, look up that pair in the per-pair table to see what to expect.
"""

PERTURB_HELP = """
**Question answered (RQ3):** if words in a headline are replaced by synonyms, does the model still get it right?

**How to read it**
- **Clean** is the unchanged headline. **Low / Medium / High** replace about 10 % / 20 % / 30 % of the words.
- All four use the **same headlines** (the matched subset), so any change comes from the rewording only.
- **Clean minus level**: positive means the score dropped; near zero means the model barely noticed; negative means the score went up.
- **Flip %**: share of predictions that changed. Compare it with the score change. A model can flip some predictions while keeping the same overall F1 if flips go in both directions.
- Dotted lines are cross-domain, solid lines are in-domain.

**Caution:** differences of about 0.01 are small, and from a single training run. The statistical evidence tab says which of them can be told apart from noise.
"""

BAYES_HELP = """
**Question answered:** are the differences seen in tabs 1 to 3 reliable, or could they be noise?

**How it works:** one statistical model was fitted to all 300 Macro-F1 scores (3 models × 25 source/target pairs × 4 conditions).
Each row below is one *comparison* (a "contrast") with its estimated size.

**How to read a row**
- **mean**: the estimated difference in Macro-F1. The sign convention is written in each group heading.
- **95% CI lower / upper**: the range of plausible values. **If it contains 0, the data cannot separate the effect from no effect.**
- **P(>0)**: probability that the difference is positive.
- **CI excludes 0**: a quick flag. *True* means a clear effect; *False* means not clear.

**Model quality (top row of numbers):** the sampling check passed if R-hat is at most 1.01 and there are 0 divergences.
"""

LIVE_HELP = """
**Question answered (RQ4):** can a trained model be used from a web page, and what does it say about a headline?

**What happens when you press Analyze**
1. The domain specialist you chose reads your headline and predicts *clickbait* or *non-clickbait* with a **confidence** (the model's probability for that prediction).
2. If you ticked *Also reword it*, the same synonym substitution used in the experiment is applied at the chosen level, and the model predicts again on the reworded headline.

**How to read the result**
- **Confidence** is the model's own probability. It is not a guarantee that the prediction is right.
- **"changed"** under the reworded prediction means the model is sensitive to that rewording. **"unchanged"** means it is not.
- The replacement table lists which words were swapped and how close in meaning they are (cosine between 0.80 and 0.95).
- A warning that the rewording did not meet all criteria means the headline would have been left out of the experiment.
"""

SUMMARY_HELP = """
Each line below is generated from the loaded result files, so the numbers always match the other tabs.
Lines are tagged with the evaluation set they come from (**full test set** or **matched subset**) or **Bayesian**.
"""

# Example headlines taken from the dataset (title and label verified in dataset/data/*.csv)
EXAMPLE_HEADLINES: Dict[str, Tuple[str, str]] = {
    "Clickbait example (Technology)": ("Technology", "Apakah Telkomsel 5G Benar-Benar Lebih Cepat dari WiFi?"),
    "Non-clickbait example (Technology)": ("Technology", "Komdigi: Banyak Paket Internet Belum Penuhi Aturan Kuota Tak Hangus"),
    "Clickbait example (Health)": ("Health", "Wanita 108 Tahun Masih Bugar, Begini Rutinitasnya Biar Panjang Umur"),
}

MODEL_BLURBS: Dict[str, str] = {
    "base": "IndoBERT base (indobenchmark/indobert-base-p1)",
    "large": "IndoBERT large (indobenchmark/indobert-large-p1)",
    "lite": "IndoBERT lite (indobenchmark/indobert-lite-base-p1), the lightweight variant",
}
