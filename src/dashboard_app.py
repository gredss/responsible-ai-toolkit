"""
Streamlit dashboard for the IndoBERT clickbait robustness study.

Run:   streamlit run src/dashboard_app.py

The dashboard reads the files written by the run_*.ipynb notebooks:

    <results>/<base|large|lite>/complete_evaluation.json
    <results>/statistical_analysis/statistical_analysis.json      (optional)

It opens on a "Start here" tab (what the app is, the data, the workflow, inputs, glossary,
limits) followed by six result tabs. Tabs 1 to 3 use the FULL TEST SET, tab 3's
Clean/Low/Medium/High use the MATCHED SUBSET; the two bases are never mixed in one table
or chart. All explanatory text lives in dashboard_guide.py.

    Start here             what this is, how to use it, glossary, limits
    1. Overall accuracy    RQ2  in-domain vs cross-domain
    2. New topics          RQ1  5x5 matrix, Source Drop and Target Drop
    3. Reworded headlines  RQ3  Clean / Low / Medium / High on identical headlines
    4. Statistical evidence     Bayesian contrasts (Macro-F1)
    5. Try a headline      RQ4  classify (and optionally reword) a typed headline
    6. Summary & downloads plain-language findings and downloads

Only tab 5 needs torch, transformers and the trained checkpoints; they are imported lazily,
so every other tab works on a machine without a GPU.
"""

import importlib.util
import os
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import dashboard_data as dd
import dashboard_guide as gd
from config import config as _app_config

DOMAINS = list(_app_config.data.DOMAINS)
MODEL_NAMES = {
    "base": _app_config.model.INDOBERT_BASE,
    "large": _app_config.model.INDOBERT_LARGE,
    "lite": _app_config.model.INDOBERT_LITE,
}
HEATMAP_COLORSCALE = _app_config.dashboard.HEATMAP_COLORSCALE
LEVEL_LABELS = {"clean": "Clean", "low": "Low (10%)", "medium": "Medium (20%)", "high": "High (30%)"}
MODEL_COLORS = {"base": "#1f77b4", "large": "#d62728", "lite": "#2ca02c"}


# ─────────────────────────────────────────────────────────────────────────────
# CACHED LOADERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading evaluation results ...")
def _load_results(root: str) -> Dict[str, Dict[str, Any]]:
    return dd.load_all_results(root)


@st.cache_data(show_spinner=False)
def _load_statistics(root: str) -> Optional[Dict[str, Any]]:
    return dd.load_statistics(root)


@st.cache_resource(show_spinner="Loading model checkpoint ...")
def _load_specialist(model: str, checkpoint_path: str):
    """Load one domain specialist. torch / transformers are imported here, not at module level."""
    from model_trainer import ModelTrainer
    trainer = ModelTrainer(model_name=MODEL_NAMES[model])
    trainer.load_checkpoint(checkpoint_path)
    return trainer


@st.cache_resource(show_spinner="Loading perturbation engine (IndoBERT + thesaurus) ...")
def _load_perturbation_engine(thesaurus_path: str):
    from perturbation_engine import PerturbationEngine
    return PerturbationEngine(thesaurus_path=thesaurus_path)


# ─────────────────────────────────────────────────────────────────────────────
# SMALL UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_table(df: pd.DataFrame, fmt: str = "{:.4f}"):
    numeric = df.select_dtypes("number").columns
    return df.style.format({c: fmt for c in numeric if not str(c).startswith(("headlines", "n", "pairs"))})


def _pick_metric(key: str) -> str:
    """Metric selector showing the readable label and returning the results key (e.g. macro_f1)."""
    label = st.selectbox(
        "Metric", list(dd.METRIC_LABELS.values()), key=key,
        help="Macro-F1 is the main metric of this study. See 'Glossary' on the Start here tab.",
    )
    return next(k for k, v in dd.METRIC_LABELS.items() if v == label)


def _basis_banner(kind: str):
    (st.info if kind == "full" else st.warning)(
        ("Evaluation set: **full test set**. " if kind == "full" else "Evaluation set: **matched subset**. ")
        + (dd.FULL_TEST_NOTE if kind == "full" else dd.MATCHED_NOTE)
    )


def _header(title: str, question: str, takeaway: str = ""):
    """Tab heading: the question the tab answers, then a one-line result computed from the data."""
    st.subheader(title)
    st.markdown(f"**Question:** {question}")
    if takeaway:
        st.success(f"**Result in one line:** {takeaway}")


def _how_to_read(text: str, expanded: bool = False):
    with st.expander("How to read this tab", expanded=expanded):
        st.markdown(text)


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


# ─────────────────────────────────────────────────────────────────────────────
# START HERE
# ─────────────────────────────────────────────────────────────────────────────

def render_start(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]], model: str):
    st.header(gd.APP_TITLE)
    st.markdown(gd.APP_SUBTITLE)
    st.markdown(gd.WHAT_IS_THIS)

    s = dd.summarize_model_results(all_results[model])
    st.markdown(f"#### Key numbers for the **{model}** model (change the model in the sidebar)")
    c1, c2, c3 = st.columns(3)
    if s["avg_in_domain_f1"] is not None:
        c1.metric("Macro-F1 on its own topic", f"{s['avg_in_domain_f1']:.3f}",
                  help="In-domain, full test set (750 headlines). The main performance result.")
    if s["avg_cross_domain_f1"] is not None:
        c2.metric("Macro-F1 on another topic", f"{s['avg_cross_domain_f1']:.3f}",
                  help="Cross-domain, full test set, average over 20 source-to-target pairs.")
    if s["matched_drop_high"] is not None:
        c3.metric("Score change when 30% of words are replaced", f"{-s['matched_drop_high']:+.3f}",
                  help="Macro-F1 at High minus Clean, on the same matched headlines. "
                       "A negative number means the score dropped. Computed on a different set of "
                       "headlines than the two numbers on the left, so do not subtract them.")
    st.caption("1.000 would be perfect. The first two numbers use the full test set; the third uses the "
               "matched subset (see 'Two sets of headlines' below).")

    st.markdown("#### What is in this dashboard")
    st.dataframe(
        pd.DataFrame(gd.TAB_GUIDE, columns=["Tab", "Question it answers", "What you can do", "Extra setup?"]),
        hide_index=True,
    )

    st.markdown("#### How to use it, step by step")
    for number, (step, detail) in enumerate(gd.STEPS, start=1):
        st.markdown(f"**{number}. {step}** {detail}")

    st.markdown("#### The data and the models")
    st.markdown(gd.DATA_AND_MODELS)
    for name in all_results:
        st.markdown(f"- **{name}**: {gd.MODEL_BLURBS.get(name, name)}")

    st.markdown("#### What you need to provide")
    st.markdown(gd.INPUTS)

    st.markdown("#### Two sets of headlines (important when reading numbers)")
    st.markdown(gd.TWO_BASES)

    with st.expander("Glossary: what the terms mean", expanded=False):
        for term, meaning in gd.GLOSSARY:
            st.markdown(f"**{term}**: {meaning}")

    st.markdown("#### Limits of this study")
    for item in gd.LIMITS:
        st.markdown(f"- {item}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: OVERALL ACCURACY (RQ2)
# ─────────────────────────────────────────────────────────────────────────────

def render_overview(all_results: Dict[str, Dict[str, Any]]):
    table = dd.scenario_metrics_table(all_results)
    _header("1. Overall accuracy: own topic vs a new topic (RQ2)",
            "How much worse is each model on a topic it was not trained on?",
            dd.overview_takeaway(all_results))
    _basis_banner("full")
    _how_to_read(gd.OVERVIEW_HELP)
    if table.empty:
        st.warning("No in-domain / cross-domain results found.")
        return

    metric = st.selectbox("Metric", list(dd.METRIC_LABELS.values()), index=0, key="ov_metric",
                          help="Macro-F1 is the main metric of this study.")
    sub = table[table["metric"] == metric]
    fig = go.Figure()
    fig.add_bar(x=sub["model"], y=sub["in_domain"], name="Own topic (in-domain, 5 specialists)")
    fig.add_bar(x=sub["model"], y=sub["cross_domain"], name="Another topic (cross-domain, 20 pairs)")
    fig.update_layout(barmode="group", yaxis_title=metric, xaxis_title="Model",
                      yaxis_range=[0.7, 1.0], height=380, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig)
    st.caption("The vertical axis starts at 0.7 so small differences are visible; bar heights are not proportional to the score.")

    st.markdown("**All four metrics**")
    pivot = table.pivot_table(index=["model", "metric"], values=["in_domain", "cross_domain", "gap"])
    pivot = pivot[["in_domain", "cross_domain", "gap"]].reset_index().rename(columns={
        "in_domain": "own topic", "cross_domain": "another topic", "gap": "gap (own minus another)"})
    st.dataframe(_fmt_table(pivot), hide_index=True)

    st.markdown("**Macro-F1 on each topic's own test set (in-domain)**")
    rows = [
        {"model": m, **{d: r["in_domain"][d]["metrics"]["macro_f1"] for d in dd.domains_of(r)}}
        for m, r in all_results.items()
    ]
    st.dataframe(_fmt_table(pd.DataFrame(rows)), hide_index=True)

    with st.expander("The same numbers in the layout of model_comparison.csv"):
        full, matched = dd.full_test_vs_matched_tables(all_results)
        st.caption("Full test set (own topic and another topic)")
        st.dataframe(_fmt_table(full), hide_index=True)
        st.caption("Matched subset (Clean / Low / Medium / High use identical headlines; "
                   "do not compare with the table above)")
        st.dataframe(_fmt_table(matched), hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: NEW TOPICS (RQ1)
# ─────────────────────────────────────────────────────────────────────────────

def render_domain_shift(all_results: Dict[str, Dict[str, Any]], model: str):
    results = all_results[model]
    st.subheader("2. New topics: where does performance drop? (RQ1)")
    st.markdown(f"**Question:** when a specialist trained on one topic is used on another, how much does it lose? "
                f"(showing the **{model}** model; change it in the sidebar)")
    metric_key = _pick_metric("ds_metric")
    takeaway = dd.domain_shift_takeaway(results, metric_key)
    if takeaway:
        st.success(f"**Result in one line:** {takeaway}")
    _basis_banner("full")
    _how_to_read(gd.SHIFT_HELP)

    matrix = dd.cross_domain_matrix(results, metric_key)
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=list(matrix.columns), y=list(matrix.index),
        colorscale=HEATMAP_COLORSCALE, text=matrix.values, texttemplate="%{text:.3f}",
        colorbar=dict(title=dd.METRIC_LABELS[metric_key]),
        hovertemplate="Trained on: %{y}<br>Tested on: %{x}<br>score: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"{model}: {dd.METRIC_LABELS[metric_key]} of each specialist on each topic",
        xaxis_title="Tested on (target topic)", yaxis_title="Trained on (source topic)", height=480,
    )
    st.plotly_chart(fig)
    st.caption("The diagonal is the model on its own topic. Green = higher score, red = lower.")

    diag = np.diag(matrix.values)
    off = matrix.values[~np.eye(len(matrix), dtype=bool)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Own topic (diagonal)", f"{diag.mean():.4f}", help="Average of the 5 cells on the diagonal.")
    c2.metric("Another topic (off-diagonal)", f"{off.mean():.4f}", help="Average of the 20 other cells.")
    c3.metric("Gap", f"{diag.mean() - off.mean():.4f}", help="Own topic minus another topic.")

    st.markdown(f"**Average Source Drop and Target Drop over the 20 pairs ({dd.METRIC_LABELS[metric_key]}, all models)**")
    st.dataframe(_fmt_table(dd.domain_shift_summary(all_results, metric_key)), hide_index=True)
    st.caption(
        "The two averages are always equal, because every topic is the source 4 times and the target 4 times. "
        "They differ for an individual pair; see the table below."
    )

    pairs = dd.domain_shift_table(results, metric_key)
    with st.expander(f"Source Drop and Target Drop for each of the 20 pairs ({model})"):
        st.caption("Sorted from the largest Source Drop. SD (%) and TD (%) are the drops relative to the starting score.")
        st.dataframe(_fmt_table(pairs.sort_values("SD", ascending=False), "{:.4f}"), hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: REWORDED HEADLINES (RQ3)
# ─────────────────────────────────────────────────────────────────────────────

def render_perturbation(all_results: Dict[str, Dict[str, Any]], model: str):
    st.subheader("3. Reworded headlines: does swapping words for synonyms hurt? (RQ3)")
    st.markdown(f"**Question:** if 10%, 20% or 30% of the words are replaced by synonyms, does the model still "
                f"classify the headline the same way? (detail tables show the **{model}** model)")
    metric_key = _pick_metric("pt_metric")
    takeaway = dd.perturbation_takeaway(all_results[model])
    if takeaway:
        st.success(f"**Result in one line ({model}):** {takeaway}")
    _basis_banner("matched")
    _how_to_read(gd.PERTURB_HELP)

    st.markdown("**Score at each level, averaged over topics (all models)**")
    fig = go.Figure()
    for name, res in all_results.items():
        for scenario, dash in (("in_domain", "solid"), ("cross_domain", "dot")):
            curve = dd.perturbation_curve(dd.perturbation_rows(res, scenario, metric_key))
            if curve:
                fig.add_scatter(
                    x=[LEVEL_LABELS[s] for s in dd.SEQUENCE], y=[curve[s] for s in dd.SEQUENCE],
                    mode="lines+markers",
                    name=f"{name}, {'own topic' if scenario == 'in_domain' else 'another topic'}",
                    line=dict(color=MODEL_COLORS.get(name), dash=dash, width=3),
                )
    fig.update_layout(yaxis_title=dd.METRIC_LABELS[metric_key], xaxis_title="Share of words replaced",
                      height=420, legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(fig)
    st.caption("Solid line = own topic (in-domain), dotted line = another topic (cross-domain). "
               "A flat line means the rewording made no measurable difference.")

    st.markdown(f"**{model}: how much did the score change? (Clean minus level; positive = the score dropped)**")
    drops = []
    for scenario in ("in_domain", "cross_domain"):
        rows = dd.perturbation_rows(all_results[model], scenario, metric_key)
        if rows.empty:
            continue
        drops.append({
            "scenario": "own topic" if scenario == "in_domain" else "another topic",
            "rows": len(rows), "headlines per row (mean)": rows["n"].mean(),
            "Clean": rows["clean"].mean(),
            **{f"Clean - {lv.capitalize()}": rows[f"drop_{lv}"].mean() for lv in dd.LEVELS},
            **{f"flip % {lv}": rows[f"flip_{lv}"].mean() for lv in dd.LEVELS},
        })
    st.dataframe(pd.DataFrame(drops).style.format(precision=4), hide_index=True)
    st.caption("flip % = share of predictions that changed compared with the Clean prediction on the same headline.")

    scenario_label = st.radio("Show detail for", ["in-domain (own topic)", "cross-domain (another topic)"],
                              horizontal=True, key="pt_detail")
    scenario = "in_domain" if scenario_label.startswith("in-domain") else "cross_domain"
    detail = dd.perturbation_rows(all_results[model], scenario, metric_key)
    if not detail.empty:
        st.caption("One row per topic (own topic) or per source-to-target pair (another topic). "
                   "n = number of matched headlines in the row.")
        st.dataframe(detail.style.format(precision=4), hide_index=True)

    with st.expander("Why is Clean different from the number on tab 1?"):
        st.write(
            "Clean is re-scored on exactly the headlines kept for Low, Medium and High. "
            "That makes Clean versus Low/Medium/High a like-for-like comparison. "
            "Do not compare this Clean value with the own-topic value on tab 1: "
            "that one is computed on the full test set (a different set of headlines)."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: STATISTICAL EVIDENCE (BAYESIAN)
# ─────────────────────────────────────────────────────────────────────────────

def render_bayesian(statistics: Optional[Dict[str, Any]]):
    _header("4. Statistical evidence: which differences are real?",
            "Can the differences in tabs 1 to 3 be told apart from noise?",
            dd.bayesian_takeaway(statistics))
    if not statistics:
        st.warning("No statistical_analysis.json found in the results folder. "
                   "Run run_bayesian_statistics.ipynb to create it, or choose another results folder in the sidebar.")
        return
    st.warning(
        "Evaluation set: **matched subset**. 300 observations = 3 models x 25 source/target pairs x 4 conditions. "
        "One seed and one checkpoint per cell."
    )
    _how_to_read(gd.BAYES_HELP)

    conv = statistics.get("convergence", {})
    st.markdown("**Was the statistical model fitted reliably?**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", statistics.get("status", "?"),
              help="'completed_with_warnings' means sampling was fine but the model does not reproduce every feature of the data (see below).")
    c2.metric("R-hat max", f"{conv.get('rhat_max', float('nan')):.4f}", help="Wanted: at most 1.01.")
    c3.metric("ESS bulk min", f"{conv.get('ess_bulk_min', float('nan')):.0f}",
              help="Effective number of independent draws; larger is better.")
    c4.metric("Divergences", conv.get("n_divergences", "?"), help="Wanted: 0.")
    fit = statistics.get("model_fit", {})
    if fit.get("ppc_fit_issues"):
        st.caption(
            "Warning: the model does not reproduce the most extreme scores "
            f"({', '.join(fit['ppc_fit_issues'])}). The comparisons below are about averages, "
            "so this is expected to matter little, but that was not tested."
        )

    contrasts = statistics.get("contrasts", {})
    st.markdown("**Comparisons (each row is one comparison)**")
    for title, keys in dd.contrast_groups(list(contrasts)):
        st.markdown(f"**{title}**")
        st.dataframe(
            dd.contrasts_table(contrasts, keys).style.format(
                {"mean": "{:+.4f}", "95% CI lower": "{:+.4f}", "95% CI upper": "{:+.4f}", "P(>0)": "{:.3f}"}
            ),
            hide_index=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: TRY A HEADLINE (RQ4)
# ─────────────────────────────────────────────────────────────────────────────

def render_live_prediction(model: str):
    st.subheader("5. Try a headline (RQ4)")
    st.markdown(f"**Question:** what does a trained model say about a headline I type? "
                f"(uses the **{model}** model; change it in the sidebar)")
    _how_to_read(gd.LIVE_HELP)

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with st.expander("Settings: where the checkpoints and the thesaurus are"):
        ck_root = st.text_input("Checkpoint folder", value=os.environ.get("DASHBOARD_CHECKPOINT_DIR", os.path.join(repo, "checkpoints")),
                                help="Expected layout: <folder>/<model>/<Domain>/best_model.pt")
        thesaurus = st.text_input("Thesaurus file (dict.json)", value=os.path.join(repo, "dataset", "data", "dict.json"),
                                  help="Used only if you tick 'Also reword it'.")

    found = [d for d in DOMAINS if os.path.exists(os.path.join(ck_root, model, d, "best_model.pt"))]
    st.markdown("**Is this tab ready to use?**")
    st.markdown(
        f"- {'OK' if _torch_available() else 'Missing'}: `torch` and `transformers` installed\n"
        f"- {'OK' if found else 'Missing'}: trained checkpoints for **{model}** ({len(found)} of {len(DOMAINS)} domains found)\n"
        f"- {'OK' if os.path.exists(thesaurus) else 'Missing'}: thesaurus file (only needed for rewording)"
    )
    if not _torch_available() or not found:
        st.info(
            "This tab is optional. Every other tab works without it. To enable it: "
            "(1) `pip install torch transformers`; "
            "(2) copy the trained checkpoints to the checkpoint folder so that "
            f"`<folder>/{model}/<Domain>/best_model.pt` exists (or set `DASHBOARD_CHECKPOINT_DIR`); "
            "(3) reload this page."
        )
        return

    st.markdown("**Step 1: choose a domain specialist**")
    domain = st.selectbox("Domain specialist", found, key="live_domain",
                          help="Each specialist was trained on one news topic. Pick the topic closest to your headline.")
    ckpt = os.path.join(ck_root, model, domain, "best_model.pt")

    st.markdown("**Step 2: enter a headline (Indonesian)**")
    options = ["Type my own"] + list(gd.EXAMPLE_HEADLINES)
    choice = st.selectbox("Start from an example", options, key="live_example",
                          help="Examples are real headlines from the dataset.")
    example = gd.EXAMPLE_HEADLINES.get(choice)
    if example:
        st.caption(f"This example is from the {example[0]} domain; choose that specialist above for the best match.")
    text = st.text_area("Headline", value=example[1] if example else "", height=100,
                        placeholder="Masukkan judul berita ...", key=f"live_text_{choice}")

    st.markdown("**Step 3 (optional): reword it**")
    use_perturbation = st.checkbox("Also reword it (replace words with synonyms)",
                                   help="Applies the same synonym substitution used in the experiment.")
    level_label = st.selectbox("How many words to replace", [LEVEL_LABELS[x] for x in dd.LEVELS]) if use_perturbation else None
    level = next((k for k in dd.LEVELS if LEVEL_LABELS[k] == level_label), None)

    st.markdown("**Step 4: run**")
    if not st.button("Analyze", type="primary"):
        return
    if not text.strip():
        st.warning("Enter a headline first.")
        return

    try:
        trainer = _load_specialist(model, ckpt)
    except Exception as exc:  # missing torch, bad checkpoint, no network for the tokenizer ...
        st.error(f"Could not load the model: {exc}")
        return

    pred, proba = trainer.predict([text])
    label, conf = int(pred[0]), float(proba[0][int(pred[0])])
    st.markdown("**Result**")
    c1, c2 = st.columns(2)
    c1.metric("Prediction (original headline)", "Clickbait" if label == 1 else "Non-clickbait")
    c2.metric("Confidence", f"{conf:.1%}", help="The model's own probability for this prediction. Not a guarantee that it is correct.")

    if not use_perturbation:
        return
    try:
        engine = _load_perturbation_engine(thesaurus)
        meta = engine.apply_perturbation_with_metadata(text, level)
    except Exception as exc:
        st.error(f"Could not reword the headline: {exc}")
        return

    st.markdown(f"**Reworded headline ({LEVEL_LABELS[level]})**")
    st.write(meta["perturbed_text"])
    if not meta["perturbation_success"]:
        st.warning(
            f"Rewording did not meet all success criteria ({meta.get('feasibility_reason', 'n/a')}); "
            f"{meta['words_changed']} of {meta['total_words']} words changed. In the experiment such "
            "headlines are excluded from the matched subset."
        )
    changes = [{"original": r["original"], "replacement": r["replacement"],
                "similarity (cosine)": r["word_cosine_similarity"]} for r in meta.get("replacements", [])]
    if changes:
        st.caption("Words that were replaced")
        st.dataframe(pd.DataFrame(changes).style.format({"similarity (cosine)": "{:.3f}"}), hide_index=True)

    p_pred, p_proba = trainer.predict([meta["perturbed_text"]])
    p_label, p_conf = int(p_pred[0]), float(p_proba[0][int(p_pred[0])])
    c1, c2 = st.columns(2)
    c1.metric("Prediction (reworded headline)", "Clickbait" if p_label == 1 else "Non-clickbait",
              delta="changed" if p_label != label else "unchanged", delta_color="inverse" if p_label != label else "off")
    c2.metric("Confidence", f"{p_conf:.1%}", delta=f"{p_conf - conf:+.1%}")

    fig = go.Figure()
    fig.add_bar(name="Original", x=["Non-clickbait", "Clickbait"], y=list(map(float, proba[0])))
    fig.add_bar(name="Reworded", x=["Non-clickbait", "Clickbait"], y=list(map(float, p_proba[0])))
    fig.update_layout(barmode="group", yaxis_title="Probability", height=300)
    st.plotly_chart(fig)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6: SUMMARY & DOWNLOADS
# ─────────────────────────────────────────────────────────────────────────────

def render_reliability(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]]):
    _header("6. Summary & downloads", "What are the main findings, in plain language?")
    st.markdown(gd.SUMMARY_HELP)
    findings = dd.reliability_findings(all_results, statistics)
    for line in findings:
        st.markdown(f"- {line}")

    st.markdown("**Download**")
    full, matched = dd.full_test_vs_matched_tables(all_results)
    c1, c2 = st.columns(2)
    c1.download_button("Findings (.txt)", "\n".join(findings), "reliability_summary.txt", "text/plain")
    c2.download_button(
        "Model comparison (.csv)",
        full.merge(matched, on="model", suffixes=(" [full test]", " [matched subset]")).to_csv(index=False),
        "model_comparison_split.csv", "text/csv",
        help="Columns are tagged [full test] or [matched subset]; do not compare across the two groups.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Clickbait detection reliability", layout="wide")
    st.title(gd.APP_TITLE)

    with st.sidebar:
        st.header("About")
        st.caption("Results of three IndoBERT clickbait detectors on Indonesian news headlines. "
                   "New here? Open the **Start here** tab.")
        default_root = dd.find_results_root(dd.candidate_results_roots(__file__))
        with st.expander("Advanced: results folder"):
            root = st.text_input("Results folder", value=default_root,
                                 help="Folder that contains base/, large/, lite/ and statistical_analysis/. "
                                      "Found automatically; change it only to load other results.")

    all_results = _load_results(root) if root else {}
    if not all_results:
        st.error(
            f"No <model>/complete_evaluation.json found under '{root}'. "
            "Open 'Advanced: results folder' in the sidebar and enter the folder that contains base/, large/ and lite/ "
            "(or set the DASHBOARD_RESULTS_DIR environment variable and restart)."
        )
        return
    statistics = _load_statistics(root)

    with st.sidebar:
        model = st.selectbox(
            "Model to inspect", list(all_results),
            help="Used by the heatmap (tab 2), the detail tables (tab 3) and the live demo (tab 5). "
                 "Tabs 1, 4 and 6 always show all models.",
        )
        st.caption(gd.MODEL_BLURBS.get(model, model))
        st.divider()
        st.caption("Loaded models: " + ", ".join(all_results))
        st.caption("Statistical results: " + ("found" if statistics else "not found (tab 4 will be empty)"))

    tabs = st.tabs(gd.TABS)
    with tabs[0]:
        render_start(all_results, statistics, model)
    with tabs[1]:
        render_overview(all_results)
    with tabs[2]:
        render_domain_shift(all_results, model)
    with tabs[3]:
        render_perturbation(all_results, model)
    with tabs[4]:
        render_bayesian(statistics)
    with tabs[5]:
        render_live_prediction(model)
    with tabs[6]:
        render_reliability(all_results, statistics)


if __name__ == "__main__":
    main()
