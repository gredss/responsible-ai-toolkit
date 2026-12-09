"""
Data layer for the Streamlit dashboard (no Streamlit / plotly / torch imports).

Reads the files written by the notebooks and turns them into plain DataFrames:

    <results_root>/<model>/complete_evaluation.json        (model = base | large | lite)
    <results_root>/statistical_analysis/statistical_analysis.json   (optional)

Two evaluation bases exist and must never be compared with each other:

    FULL TEST SET   150 headlines per domain. Used for in-domain, cross-domain,
                    Source Drop and Target Drop (the headline model performance).
    MATCHED SUBSET  only headlines perturbed successfully at ALL three levels
                    (361 of 750). Used for Clean / Low / Medium / High, so the
                    change in F1 reflects the perturbation and not a different
                    set of headlines.

Metric keys in the results are ``accuracy``, ``macro_precision``, ``macro_recall``
and ``macro_f1`` (there is no plain ``f1``).
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from evaluation_engine import (
    PERTURBATION_LEVELS,
    split_domain_pair,
    summarize_model_results,
)

MODELS: List[str] = ["base", "large", "lite"]
LEVELS: List[str] = list(PERTURBATION_LEVELS)
SEQUENCE: List[str] = ["clean"] + LEVELS

METRIC_LABELS: Dict[str, str] = {
    "macro_f1": "Macro-F1",
    "accuracy": "Accuracy",
    "macro_precision": "Macro-precision",
    "macro_recall": "Macro-recall",
}

FULL_TEST_NOTE = (
    "Full test set (150 headlines per domain). Not comparable with the matched-subset "
    "numbers on the Perturbation tab."
)
MATCHED_NOTE = (
    "Matched subset: only headlines perturbed successfully at all three levels, so Clean, "
    "Low, Medium and High use identical headlines. Not comparable with the full-test numbers."
)


# ─────────────────────────────────────────────────────────────────────────────
# LOADING
# ─────────────────────────────────────────────────────────────────────────────

def candidate_results_roots(file_path: str) -> List[str]:
    """Places a results folder is usually found, relative to this source file."""
    here = os.path.dirname(os.path.abspath(file_path))
    repo = os.path.dirname(here)                 # .../ths_test
    parent = os.path.dirname(repo)               # folder holding ths_test
    return [
        os.environ.get("DASHBOARD_RESULTS_DIR", ""),
        os.path.join(parent, "final-result-T4", "results"),
        os.path.join(repo, "results"),
        os.path.join(os.getcwd(), "results"),
    ]


def find_results_root(candidates: List[str]) -> str:
    """First candidate that holds at least one <model>/complete_evaluation.json."""
    for path in candidates:
        if path and any(
            os.path.exists(os.path.join(path, m, "complete_evaluation.json")) for m in MODELS
        ):
            return path
    return next((c for c in candidates if c), "")


def load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_all_results(root: str) -> Dict[str, Dict[str, Any]]:
    """{model: complete_evaluation dict} for every model that has a result file."""
    loaded = {}
    for model in MODELS:
        data = load_json(os.path.join(root, model, "complete_evaluation.json"))
        if data is not None:
            loaded[model] = data
    return loaded


def load_statistics(root: str) -> Optional[Dict[str, Any]]:
    return load_json(os.path.join(root, "statistical_analysis", "statistical_analysis.json"))


def domains_of(results: Dict[str, Any]) -> List[str]:
    return list(results.get("domains") or results.get("in_domain", {}).keys())


# ─────────────────────────────────────────────────────────────────────────────
# FULL TEST SET: RQ1 and RQ2
# ─────────────────────────────────────────────────────────────────────────────

def scenario_metrics_table(all_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """
    RQ2: accuracy, precision, recall and F1 for in-domain vs cross-domain.
    One row per (model, metric). In-domain = mean of the 5 specialists on their own
    test set; cross-domain = mean of the 20 off-diagonal source->target pairs.
    """
    rows = []
    for model, results in all_results.items():
        in_vals = [v["metrics"] for v in results.get("in_domain", {}).values()]
        cross_vals = [
            v["metrics"] for k, v in results.get("cross_domain", {}).items()
            if split_domain_pair(k)[0] != split_domain_pair(k)[1]
        ]
        for key, label in METRIC_LABELS.items():
            if not in_vals or not cross_vals:
                continue
            in_mean = sum(m[key] for m in in_vals) / len(in_vals)
            cross_mean = sum(m[key] for m in cross_vals) / len(cross_vals)
            rows.append({
                "model": model, "metric": label,
                "in_domain": in_mean, "cross_domain": cross_mean,
                "gap": in_mean - cross_mean,
            })
    return pd.DataFrame(rows)


def cross_domain_matrix(results: Dict[str, Any], metric: str = "macro_f1") -> pd.DataFrame:
    """5x5 matrix, rows = source specialist, columns = target test set."""
    domains = domains_of(results)
    matrix = pd.DataFrame(index=domains, columns=domains, dtype=float)
    for key, value in results.get("cross_domain", {}).items():
        source, target = split_domain_pair(key)
        matrix.loc[source, target] = value["metrics"][metric]
    return matrix


def domain_shift_table(results: Dict[str, Any], metric: str = "macro_f1") -> pd.DataFrame:
    """
    RQ1: Source Drop and Target Drop for each of the 20 cross-domain pairs.

        SD = source specialist on source test  - source specialist on target test
        TD = target specialist on target test  - source specialist on target test
    """
    rows = []
    for key, value in results.get("cross_domain", {}).items():
        source, target = split_domain_pair(key)
        shift = value.get("domain_shift")
        if source == target or not shift:
            continue
        rows.append({
            "source": source, "target": target,
            "SD": shift[f"sd_{metric}"], "TD": shift[f"td_{metric}"],
            "SD (%)": shift[f"sd_{metric}_pct"], "TD (%)": shift[f"td_{metric}_pct"],
        })
    return pd.DataFrame(rows)


def domain_shift_summary(all_results: Dict[str, Dict[str, Any]],
                         metric: str = "macro_f1") -> pd.DataFrame:
    """Mean SD and TD over the 20 pairs, per model."""
    rows = []
    for model, results in all_results.items():
        table = domain_shift_table(results, metric)
        if table.empty:
            continue
        rows.append({"model": model, "mean SD": table["SD"].mean(), "mean TD": table["TD"].mean(),
                     "pairs": len(table)})
    return pd.DataFrame(rows)


def full_test_vs_matched_tables(all_results: Dict[str, Dict[str, Any]]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    The same layout as model_comparison.csv, split in two tables so the two
    evaluation bases are never shown side by side as if they were comparable.
    """
    full_rows, matched_rows = [], []
    for model, results in all_results.items():
        s = summarize_model_results(results)
        full_rows.append({
            "model": model,
            "in-domain Macro-F1": s["avg_in_domain_f1"],
            "cross-domain Macro-F1": s["avg_cross_domain_f1"],
            "headlines (in-domain)": s["n_in_domain_test"],
        })
        matched_rows.append({
            "model": model,
            "Clean": s["matched_f1_clean"], "Low": s["matched_f1_low"],
            "Medium": s["matched_f1_medium"], "High": s["matched_f1_high"],
            "headlines": s["n_matched_headlines"],
        })
    return pd.DataFrame(full_rows), pd.DataFrame(matched_rows)


# ─────────────────────────────────────────────────────────────────────────────
# MATCHED SUBSET: RQ3
# ─────────────────────────────────────────────────────────────────────────────

def perturbation_rows(results: Dict[str, Any], scenario: str,
                      metric: str = "macro_f1") -> pd.DataFrame:
    """
    One row per domain (scenario='in_domain') or per cross-domain pair
    (scenario='cross_domain'), all on the matched subset.

    Columns: source, target, n, clean, low, medium, high, drop_<level>, flip_<level>
    (drop = clean - level; flip = % of predictions that changed vs clean).
    """
    rows = []

    def _row(source, target, block):
        clean = block["clean"]
        row = {"source": source, "target": target,
               "n": int(clean.get("common_ids_count", clean.get("num_samples", 0))),
               "clean": clean["metrics"][metric]}
        for level in LEVELS:
            level_block = block["semantic"][level]
            row[level] = level_block["metrics"][metric]
            row[f"drop_{level}"] = row["clean"] - row[level]
            flip = level_block.get("prediction_flip", {}).get("flip_rate_pct")
            row[f"flip_{level}"] = flip
        return row

    if scenario == "in_domain":
        for domain, block in results.get("perturbation", {}).items():
            if isinstance(block, dict) and "semantic" in block and "clean" in block:
                rows.append(_row(domain, domain, block))
    else:
        for key, block in results.get("cross_domain_perturbation", {}).items():
            if "_to_" not in key:
                continue
            source, target = key.split("_to_", 1)
            if source != target and "semantic" in block:
                merged = {"clean": block["clean"], "semantic": block["semantic"]}
                rows.append(_row(source, target, merged))
    return pd.DataFrame(rows)


def perturbation_curve(rows: pd.DataFrame) -> Dict[str, float]:
    """Unweighted mean of clean / low / medium / high over the rows."""
    if rows.empty:
        return {}
    return {name: float(rows[name].mean()) for name in SEQUENCE}


# ─────────────────────────────────────────────────────────────────────────────
# BAYESIAN RESULTS
# ─────────────────────────────────────────────────────────────────────────────

def contrast_groups(contrast_keys: List[str]) -> List[Tuple[str, List[str]]]:
    """Group contrast names by research question, in the order used by the report."""
    def _select(pred):
        return [k for k in contrast_keys if pred(k)]

    groups = [
        ("RQ1 domain shift: in-domain minus cross-domain gap per model",
         _select(lambda k: k.endswith("_in_vs_cross") or k.startswith("interaction_domainshift_"))),
        ("RQ2 in-domain vs cross-domain (positive = in-domain higher)",
         _select(lambda k: k == "in_domain_vs_cross_domain")),
        ("RQ2 (supporting) model variants (positive = first model higher)",
         _select(lambda k: k.startswith("model_") and not k.endswith("_in_vs_cross"))),
        ("RQ3 perturbation level (positive = F1 drops)",
         _select(lambda k: k.startswith("clean_vs_") or k in ("low_vs_medium", "medium_vs_high"))),
        ("RQ3 (interaction) model x perturbation",
         _select(lambda k: k.startswith("interaction_degradation_"))),
        ("RQ3 (interaction) perturbation x scenario (positive = in-domain drops more)",
         _select(lambda k: k.startswith("interaction_scenario_"))),
    ]
    return [(title, keys) for title, keys in groups if keys]


def _positive_means(note: str) -> str:
    """direction_note from the results, minus the unfilled '{m1}' placeholder some notes contain."""
    note = re.sub(r"\s*\(i\.e\. \{m1\}[^)]*\)", "", note or "")
    return re.sub(r"^Positive = ", "", note).strip()


def contrasts_table(contrasts: Dict[str, Any], keys: List[str]) -> pd.DataFrame:
    rows = []
    for key in keys:
        c = contrasts[key]
        rows.append({
            "contrast": key, "mean": c["mean"],
            "95% CI lower": c["ci_95_lower"], "95% CI upper": c["ci_95_upper"],
            "P(>0)": c["prob_positive"],
            "clear effect": "yes" if not (c["ci_95_lower"] <= 0 <= c["ci_95_upper"]) else "no",
            "a positive value means": _positive_means(c.get("direction_note", "")),
        })
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# ONE-LINE TAKEAWAYS (computed from the loaded results, shown at the top of each tab)
# ─────────────────────────────────────────────────────────────────────────────

def _range(values: List[float]) -> str:
    lo, hi = min(values), max(values)
    return f"{lo:.3f}" if abs(hi - lo) < 5e-4 else f"{lo:.3f} to {hi:.3f}"


def overview_takeaway(all_results: Dict[str, Dict[str, Any]]) -> str:
    sums = [summarize_model_results(r) for r in all_results.values()]
    sums = [s for s in sums if s["avg_in_domain_f1"] is not None and s["avg_cross_domain_f1"] is not None]
    if not sums:
        return ""
    in_f1 = [s["avg_in_domain_f1"] for s in sums]
    cross_f1 = [s["avg_cross_domain_f1"] for s in sums]
    return (
        f"Macro-F1 is {_range(in_f1)} when a model is tested on its own topic and {_range(cross_f1)} "
        f"on another topic (gap {_range([a - b for a, b in zip(in_f1, cross_f1)])})."
    )


def domain_shift_takeaway(results: Dict[str, Any], metric: str = "macro_f1") -> str:
    pairs = domain_shift_table(results, metric)
    if pairs.empty:
        return ""
    worst = pairs.loc[pairs["SD"].idxmax()]
    best = pairs.loc[pairs["SD"].idxmin()]
    label = METRIC_LABELS[metric]
    return (
        f"Largest Source Drop ({label}): {worst['source']} to {worst['target']} "
        f"({worst['SD']:.3f}). Smallest: {best['source']} to {best['target']} ({best['SD']:+.3f})."
    )


def perturbation_takeaway(results: Dict[str, Any]) -> str:
    s = summarize_model_results(results)
    if s["matched_f1_clean"] is None or s["matched_f1_high"] is None:
        return ""
    return (
        f"On the same {s['n_matched_headlines']} headlines, Macro-F1 goes from Clean {s['matched_f1_clean']:.3f} "
        f"to Low {s['matched_f1_low']:.3f}, Medium {s['matched_f1_medium']:.3f} and High {s['matched_f1_high']:.3f} "
        f"(Clean minus High = {s['matched_drop_high']:+.3f})."
    )


def bayesian_takeaway(statistics: Optional[Dict[str, Any]]) -> str:
    if not statistics or not statistics.get("contrasts"):
        return ""
    clear = [k for k, c in statistics["contrasts"].items()
             if not (c["ci_95_lower"] <= 0 <= c["ci_95_upper"])]
    total = len(statistics["contrasts"])
    return (
        f"{len(clear)} of {total} comparisons have a 95% interval that excludes 0 "
        f"({', '.join(clear) if clear else 'none'}). For the rest the data cannot separate the effect from zero."
    )


# ─────────────────────────────────────────────────────────────────────────────
# RELIABILITY SUMMARY (plain-language, every number comes from the results)
# ─────────────────────────────────────────────────────────────────────────────

def reliability_findings(all_results: Dict[str, Dict[str, Any]],
                         statistics: Optional[Dict[str, Any]] = None) -> List[str]:
    """Plain-language findings. No verdicts such as 'production ready' are made."""
    findings: List[str] = []

    for model, results in all_results.items():
        s = summarize_model_results(results)
        if s["avg_in_domain_f1"] is not None and s["avg_cross_domain_f1"] is not None:
            findings.append(
                f"[{model}, full test set] Macro-F1 is {s['avg_in_domain_f1']:.3f} in-domain and "
                f"{s['avg_cross_domain_f1']:.3f} cross-domain "
                f"(gap {s['avg_in_domain_f1'] - s['avg_cross_domain_f1']:.3f})."
            )
        shift = domain_shift_summary({model: results})
        if not shift.empty:
            findings.append(
                f"[{model}, full test set] mean Source Drop = Target Drop = "
                f"{shift['mean SD'].iloc[0]:.3f} Macro-F1 over {int(shift['pairs'].iloc[0])} pairs."
            )
        if s["matched_f1_clean"] is not None and s["matched_f1_high"] is not None:
            findings.append(
                f"[{model}, matched subset of {s['n_matched_headlines']} headlines] Macro-F1 goes "
                f"Clean {s['matched_f1_clean']:.3f}, Low {s['matched_f1_low']:.3f}, "
                f"Medium {s['matched_f1_medium']:.3f}, High {s['matched_f1_high']:.3f} "
                f"(Clean minus High = {s['matched_drop_high']:.3f})."
            )

    if statistics and statistics.get("contrasts"):
        c = statistics["contrasts"].get("in_domain_vs_cross_domain")
        if c:
            findings.append(
                f"[Bayesian] in-domain minus cross-domain Macro-F1 = {c['mean']:.3f} "
                f"(95% CI {c['ci_95_lower']:.3f} to {c['ci_95_upper']:.3f})."
            )
        for level in LEVELS:
            c = statistics["contrasts"].get(f"clean_vs_{level}")
            if c:
                verdict = "excludes 0" if not (c["ci_95_lower"] <= 0 <= c["ci_95_upper"]) else "includes 0"
                findings.append(
                    f"[Bayesian] Clean minus {level.capitalize()} = {c['mean']:.4f} "
                    f"(95% CI {c['ci_95_lower']:.4f} to {c['ci_95_upper']:.4f}, the interval {verdict})."
                )
        if statistics.get("status"):
            findings.append(f"[Bayesian] model status: {statistics['status']}.")

    findings.append(
        "Limits: one seed and one checkpoint per model and domain; perturbation results use the "
        "subset of headlines that could be perturbed at all three levels, and label validity after "
        "word substitution was not checked by humans."
    )
    return findings
