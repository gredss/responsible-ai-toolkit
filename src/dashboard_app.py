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

    Mulai di sini                apa ini, cara memakai, glosarium, keterbatasan
    1. Akurasi keseluruhan       RQ2  in-domain vs cross-domain
    2. Topik baru                RQ1  matriks 5x5, Source Drop dan Target Drop
    3. Judul dengan kata diganti RQ3  Clean / Low / Medium / High pada judul yang identik
    4. Bukti statistik           kontras Bayesian (Macro-F1)
    5. Coba judul sendiri        RQ4  klasifikasi (dan penggantian kata) judul yang diketik
    6. Ringkasan & unduhan       temuan dalam bahasa sehari-hari dan unduhan

Tab 5 runs a model in one of two ways, both imported lazily so every other tab works on a
machine without torch or a GPU:

    remote  DASHBOARD_SPACE="<user>/<space>" (env var or Streamlit secret; HF_TOKEN optional)
            calls the inference Space (deploy/gradio_space), so the host needs no torch.
    local   otherwise: torch, transformers and <checkpoints>/<model>/<Domain>/best_model.pt.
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

@st.cache_data(show_spinner="Memuat hasil evaluasi ...")
def _load_results(root: str) -> Dict[str, Dict[str, Any]]:
    return dd.load_all_results(root)


@st.cache_data(show_spinner=False)
def _load_statistics(root: str) -> Optional[Dict[str, Any]]:
    return dd.load_statistics(root)


def _setting(name: str) -> str:
    """Environment variable first, then Streamlit secrets (how Community Cloud passes settings)."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:  # no secrets file
        return ""


@st.cache_resource(show_spinner="Menghubungkan ke mesin inferensi ...")
def _space_client(space: str, token: str):
    from gradio_client import Client  # lazy: only tab 5 in remote mode needs it
    return Client(space, token=token or None)


def _remote_analyze(space: str, token: str, model: str, domain: str, text: str, level: Optional[str]) -> Dict[str, Any]:
    """Call the inference Space. Returns the same dict shape as _local_analyze."""
    return _space_client(space, token).predict(model, domain, text, level or "", api_name="/analyze")


@st.cache_resource(show_spinner="Memuat checkpoint model ...")
def _load_specialist(model: str, checkpoint_path: str):
    """Load one domain specialist. torch / transformers are imported here, not at module level."""
    from model_trainer import ModelTrainer
    trainer = ModelTrainer(model_name=MODEL_NAMES[model])
    trainer.load_checkpoint(checkpoint_path)
    return trainer


@st.cache_resource(show_spinner="Memuat mesin perturbasi (IndoBERT + tesaurus) ...")
def _load_perturbation_engine(thesaurus_path: str):
    from perturbation_engine import PerturbationEngine
    return PerturbationEngine(thesaurus_path=thesaurus_path)


def _local_analyze(model: str, ckpt: str, thesaurus: str, text: str, level: Optional[str]) -> Dict[str, Any]:
    """Run the specialist on this machine. Returns the same dict shape the inference Space returns."""
    trainer = _load_specialist(model, ckpt)

    def classify(t: str) -> Dict[str, Any]:
        pred, proba = trainer.predict([t])
        label = int(pred[0])
        return {"text": t, "label_id": label, "confidence": float(proba[0][label]),
                "probs": [float(proba[0][0]), float(proba[0][1])]}

    result: Dict[str, Any] = {"original": classify(text)}
    if level:
        meta = _load_perturbation_engine(thesaurus).apply_perturbation_with_metadata(text, level)
        result["perturbed"] = {
            **classify(meta["perturbed_text"]),
            "perturbation_success": bool(meta["perturbation_success"]),
            "feasibility_reason": str(meta.get("feasibility_reason", "")),
            "words_changed": int(meta["words_changed"]),
            "total_words": int(meta["total_words"]),
            "replacements": [{"original": r["original"], "replacement": r["replacement"],
                              "word_cosine_similarity": float(r["word_cosine_similarity"])}
                             for r in meta.get("replacements", [])],
        }
    return result


def _explain_remote_error(exc: Exception) -> str:
    """Plain-Indonesian message for the failures seen with the inference Space."""
    msg = str(exc)
    if "quota" in msg.lower() or "exceeded" in msg.lower() or "limit" in msg.lower():
        return "Batas pemakaian mesin inferensi sedang tercapai. Coba lagi beberapa menit lagi."
    return ("Mesin inferensi belum merespons. Bila baru lama tidak dipakai, ia perlu sekitar satu menit untuk "
            "bangun; tunggu sebentar lalu tekan Analisis lagi. "
            f"(Rincian teknis: {type(exc).__name__}: {msg[:200]})")


# ─────────────────────────────────────────────────────────────────────────────
# SMALL UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_table(df: pd.DataFrame, fmt: str = "{:.4f}"):
    numeric = df.select_dtypes("number").columns
    return df.style.format({c: fmt for c in numeric if not str(c).startswith(("jumlah judul", "n", "pasangan"))})


def _pick_metric(key: str) -> str:
    """Metric selector showing the readable label and returning the results key (e.g. macro_f1)."""
    label = st.selectbox(
        "Metrik", list(dd.METRIC_LABELS.values()), key=key,
        help="Macro-F1 adalah metrik utama penelitian ini. Lihat 'Glosarium' di tab Mulai di sini.",
    )
    return next(k for k, v in dd.METRIC_LABELS.items() if v == label)


def _basis_banner(kind: str):
    (st.info if kind == "full" else st.warning)(
        ("Set evaluasi: **set uji penuh**. " if kind == "full" else "Set evaluasi: **subset sepadan**. ")
        + (dd.FULL_TEST_NOTE if kind == "full" else dd.MATCHED_NOTE)
    )


def _header(title: str, question: str, takeaway: str = ""):
    """Tab heading: the question the tab answers, then a one-line result computed from the data."""
    st.subheader(title)
    st.markdown(f"**Pertanyaan:** {question}")
    if takeaway:
        st.success(f"**Hasilnya dalam satu kalimat:** {takeaway}")


def _how_to_read(text: str, expanded: bool = False):
    with st.expander("Cara membaca tab ini", expanded=expanded):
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
    st.markdown(f"#### Angka kunci untuk model **{model}** (ganti model di sidebar)")
    c1, c2, c3 = st.columns(3)
    if s["avg_in_domain_f1"] is not None:
        c1.metric("Macro-F1 pada topik sendiri", f"{s['avg_in_domain_f1']:.3f}",
                  help="In-domain, set uji penuh (750 judul). Hasil kinerja utama.")
    if s["avg_cross_domain_f1"] is not None:
        c2.metric("Macro-F1 pada topik lain", f"{s['avg_cross_domain_f1']:.3f}",
                  help="Cross-domain, set uji penuh, rata-rata dari 20 pasangan sumber-ke-target.")
    if s["matched_drop_high"] is not None:
        c3.metric("Perubahan skor saat 30% kata diganti", f"{-s['matched_drop_high']:+.3f}",
                  help="Macro-F1 pada High dikurangi Clean, pada judul sepadan yang sama. "
                       "Angka negatif berarti skor turun. Dihitung pada set judul yang berbeda "
                       "dari dua angka di sebelah kiri, jadi jangan dikurangkan satu sama lain.")
    st.caption("Skor 1 berarti sempurna. Dua angka pertama memakai set uji penuh; angka ketiga memakai "
               "subset sepadan (lihat 'Dua set judul' di bawah).")

    st.markdown("#### Isi dashboard ini")
    st.dataframe(
        pd.DataFrame(gd.TAB_GUIDE, columns=["Tab", "Pertanyaan yang dijawab", "Yang bisa dilakukan", "Perlu persiapan tambahan?"]),
        hide_index=True,
    )

    st.markdown("#### Cara memakainya, langkah demi langkah")
    for number, (step, detail) in enumerate(gd.STEPS, start=1):
        st.markdown(f"**{number}. {step}** {detail}")

    st.markdown("#### Data dan model")
    st.markdown(gd.DATA_AND_MODELS)
    for name in all_results:
        st.markdown(f"- **{name}**: {gd.MODEL_BLURBS.get(name, name)}")

    st.markdown("#### Yang perlu Anda siapkan")
    st.markdown(gd.INPUTS)

    st.markdown("#### Dua set judul (penting saat membaca angka)")
    st.markdown(gd.TWO_BASES)

    with st.expander("Glosarium: arti istilah yang dipakai", expanded=False):
        for term, meaning in gd.GLOSSARY:
            st.markdown(f"**{term}**: {meaning}")

    st.markdown("#### Keterbatasan penelitian ini")
    for item in gd.LIMITS:
        st.markdown(f"- {item}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: OVERALL ACCURACY (RQ2)
# ─────────────────────────────────────────────────────────────────────────────

def render_overview(all_results: Dict[str, Dict[str, Any]]):
    table = dd.scenario_metrics_table(all_results)
    _header("1. Akurasi keseluruhan: topik sendiri vs topik baru (RQ2)",
            "Seberapa jauh kinerja tiap model menurun pada topik yang tidak dipelajarinya?",
            dd.overview_takeaway(all_results))
    _basis_banner("full")
    _how_to_read(gd.OVERVIEW_HELP)
    if table.empty:
        st.warning("Hasil in-domain / cross-domain tidak ditemukan.")
        return

    metric = st.selectbox("Metrik", list(dd.METRIC_LABELS.values()), index=0, key="ov_metric",
                          help="Macro-F1 adalah metrik utama penelitian ini.")
    sub = table[table["metric"] == metric]
    fig = go.Figure()
    fig.add_bar(x=sub["model"], y=sub["in_domain"], name="Topik sendiri (in-domain, 5 spesialis)")
    fig.add_bar(x=sub["model"], y=sub["cross_domain"], name="Topik lain (cross-domain, 20 pasangan)")
    fig.update_layout(barmode="group", yaxis_title=metric, xaxis_title="Model",
                      yaxis_range=[0.7, 1.0], height=380, legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig)
    st.caption("Sumbu vertikal dimulai dari 0.7 agar selisih kecil terlihat; tinggi batang tidak sebanding dengan skor.")

    st.markdown("**Keempat metrik**")
    pivot = table.pivot_table(index=["model", "metric"], values=["in_domain", "cross_domain", "gap"])
    pivot = pivot[["in_domain", "cross_domain", "gap"]].reset_index().rename(columns={
        "in_domain": "topik sendiri", "cross_domain": "topik lain", "gap": "selisih (sendiri dikurangi lain)",
        "metric": "metrik"})
    st.dataframe(_fmt_table(pivot), hide_index=True)

    st.markdown("**Macro-F1 pada set uji tiap topik sendiri (in-domain)**")
    rows = [
        {"model": m, **{d: r["in_domain"][d]["metrics"]["macro_f1"] for d in dd.domains_of(r)}}
        for m, r in all_results.items()
    ]
    st.dataframe(_fmt_table(pd.DataFrame(rows)), hide_index=True)

    with st.expander("Angka yang sama dalam susunan model_comparison.csv"):
        full, matched = dd.full_test_vs_matched_tables(all_results)
        st.caption("Set uji penuh (topik sendiri dan topik lain)")
        st.dataframe(_fmt_table(full), hide_index=True)
        st.caption("Subset sepadan (Clean / Low / Medium / High memakai judul yang identik; "
                   "jangan dibandingkan dengan tabel di atas)")
        st.dataframe(_fmt_table(matched), hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: NEW TOPICS (RQ1)
# ─────────────────────────────────────────────────────────────────────────────

def render_domain_shift(all_results: Dict[str, Dict[str, Any]], model: str):
    results = all_results[model]
    st.subheader("2. Topik baru: di mana kinerja menurun? (RQ1)")
    st.markdown(f"**Pertanyaan:** saat spesialis yang dilatih pada satu topik dipakai pada topik lain, seberapa besar kinerjanya turun? "
                f"(menampilkan model **{model}**; ganti di sidebar)")
    metric_key = _pick_metric("ds_metric")
    takeaway = dd.domain_shift_takeaway(results, metric_key)
    if takeaway:
        st.success(f"**Hasilnya dalam satu kalimat:** {takeaway}")
    _basis_banner("full")
    _how_to_read(gd.SHIFT_HELP)

    matrix = dd.cross_domain_matrix(results, metric_key)
    fig = go.Figure(go.Heatmap(
        z=matrix.values, x=list(matrix.columns), y=list(matrix.index),
        colorscale=HEATMAP_COLORSCALE, text=matrix.values, texttemplate="%{text:.3f}",
        colorbar=dict(title=dd.METRIC_LABELS[metric_key]),
        hovertemplate="Dilatih pada: %{y}<br>Diuji pada: %{x}<br>skor: %{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"{model}: {dd.METRIC_LABELS[metric_key]} tiap spesialis pada tiap topik",
        xaxis_title="Diuji pada (topik target)", yaxis_title="Dilatih pada (topik sumber)", height=480,
    )
    st.plotly_chart(fig)
    st.caption("Diagonal adalah model pada topiknya sendiri. Hijau = skor lebih tinggi, merah = lebih rendah.")

    diag = np.diag(matrix.values)
    off = matrix.values[~np.eye(len(matrix), dtype=bool)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Topik sendiri (diagonal)", f"{diag.mean():.4f}", help="Rata-rata dari 5 sel pada diagonal.")
    c2.metric("Topik lain (di luar diagonal)", f"{off.mean():.4f}", help="Rata-rata dari 20 sel lainnya.")
    c3.metric("Selisih", f"{diag.mean() - off.mean():.4f}", help="Topik sendiri dikurangi topik lain.")

    st.markdown(f"**Rata-rata Source Drop dan Target Drop dari 20 pasangan ({dd.METRIC_LABELS[metric_key]}, semua model)**")
    st.dataframe(_fmt_table(dd.domain_shift_summary(all_results, metric_key)), hide_index=True)
    st.caption(
        "Kedua rata-rata selalu sama, karena setiap topik menjadi sumber 4 kali dan target 4 kali. "
        "Pada tiap pasangan keduanya bisa berbeda; lihat tabel di bawah."
    )

    pairs = dd.domain_shift_table(results, metric_key)
    with st.expander(f"Source Drop dan Target Drop untuk tiap 20 pasangan ({model})"):
        st.caption("Diurutkan dari Source Drop terbesar. SD (%) dan TD (%) adalah penurunan relatif terhadap skor awal.")
        st.dataframe(_fmt_table(pairs.sort_values("SD", ascending=False).rename(
            columns={"source": "sumber", "target": "target"}), "{:.4f}"), hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: REWORDED HEADLINES (RQ3)
# ─────────────────────────────────────────────────────────────────────────────

def render_perturbation(all_results: Dict[str, Dict[str, Any]], model: str):
    st.subheader("3. Judul dengan kata diganti: apakah penggantian sinonim merugikan? (RQ3)")
    st.markdown(f"**Pertanyaan:** bila 10%, 20%, atau 30% kata diganti sinonim, apakah model masih "
                f"mengklasifikasikan judul dengan cara yang sama? (tabel rinci menampilkan model **{model}**)")
    metric_key = _pick_metric("pt_metric")
    takeaway = dd.perturbation_takeaway(all_results[model])
    if takeaway:
        st.success(f"**Hasilnya dalam satu kalimat ({model}):** {takeaway}")
    _basis_banner("matched")
    _how_to_read(gd.PERTURB_HELP)

    st.markdown("**Skor pada tiap level, dirata-rata dari semua topik (semua model)**")
    fig = go.Figure()
    for name, res in all_results.items():
        for scenario, dash in (("in_domain", "solid"), ("cross_domain", "dot")):
            curve = dd.perturbation_curve(dd.perturbation_rows(res, scenario, metric_key))
            if curve:
                fig.add_scatter(
                    x=[LEVEL_LABELS[s] for s in dd.SEQUENCE], y=[curve[s] for s in dd.SEQUENCE],
                    mode="lines+markers",
                    name=f"{name}, {'topik sendiri' if scenario == 'in_domain' else 'topik lain'}",
                    line=dict(color=MODEL_COLORS.get(name), dash=dash, width=3),
                )
    fig.update_layout(yaxis_title=dd.METRIC_LABELS[metric_key], xaxis_title="Persentase kata yang diganti",
                      height=420, legend=dict(orientation="h", y=-0.3))
    st.plotly_chart(fig)
    st.caption("Garis penuh = topik sendiri (in-domain), garis titik-titik = topik lain (cross-domain). "
               "Garis yang datar berarti penggantian kata tidak membawa perbedaan yang terukur.")

    st.markdown(f"**{model}: seberapa besar skor berubah? (Clean dikurangi level; positif = skor turun)**")
    drops = []
    for scenario in ("in_domain", "cross_domain"):
        rows = dd.perturbation_rows(all_results[model], scenario, metric_key)
        if rows.empty:
            continue
        drops.append({
            "skenario": "topik sendiri" if scenario == "in_domain" else "topik lain",
            "baris": len(rows), "judul per baris (rata-rata)": rows["n"].mean(),
            "Clean": rows["clean"].mean(),
            **{f"Clean - {lv.capitalize()}": rows[f"drop_{lv}"].mean() for lv in dd.LEVELS},
            **{f"flip % {lv}": rows[f"flip_{lv}"].mean() for lv in dd.LEVELS},
        })
    st.dataframe(pd.DataFrame(drops).style.format(precision=4), hide_index=True)
    st.caption("flip % = persentase prediksi yang berubah dibandingkan prediksi Clean pada judul yang sama.")

    scenario_label = st.radio("Tampilkan rincian untuk", ["in-domain (topik sendiri)", "cross-domain (topik lain)"],
                              horizontal=True, key="pt_detail")
    scenario = "in_domain" if scenario_label.startswith("in-domain") else "cross_domain"
    detail = dd.perturbation_rows(all_results[model], scenario, metric_key)
    if not detail.empty:
        st.caption("Satu baris per topik (topik sendiri) atau per pasangan sumber-ke-target (topik lain). "
                   "n = jumlah judul sepadan pada baris tersebut.")
        st.dataframe(detail.rename(columns={"source": "sumber", **{f"drop_{lv}": f"Clean - {lv}" for lv in dd.LEVELS},
                                            **{f"flip_{lv}": f"flip % {lv}" for lv in dd.LEVELS}})
                     .style.format(precision=4), hide_index=True)

    with st.expander("Mengapa Clean berbeda dari angka di tab 1?"):
        st.write(
            "Clean dinilai ulang tepat pada judul-judul yang dipertahankan untuk Low, Medium, dan High. "
            "Dengan begitu, perbandingan Clean dengan Low/Medium/High benar-benar sepadan. "
            "Jangan bandingkan nilai Clean ini dengan nilai topik sendiri di tab 1: "
            "nilai itu dihitung pada set uji penuh (set judul yang berbeda)."
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: STATISTICAL EVIDENCE (BAYESIAN)
# ─────────────────────────────────────────────────────────────────────────────

def render_bayesian(statistics: Optional[Dict[str, Any]]):
    _header("4. Bukti statistik: perbedaan mana yang nyata?",
            "Apakah perbedaan pada tab 1 sampai 3 bisa dibedakan dari kebetulan?",
            dd.bayesian_takeaway(statistics))
    if not statistics:
        st.warning("File statistical_analysis.json tidak ditemukan di folder hasil. "
                   "Jalankan run_bayesian_statistics.ipynb untuk membuatnya, atau pilih folder hasil lain di sidebar.")
        return
    st.warning(
        "Set evaluasi: **subset sepadan**. 300 observasi = 3 model x 25 pasangan sumber/target x 4 kondisi. "
        "Satu seed dan satu checkpoint per sel."
    )
    _how_to_read(gd.BAYES_HELP)

    conv = statistics.get("convergence", {})
    st.markdown("**Apakah model statistik berhasil dipasang dengan andal?**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", statistics.get("status", "?"),
              help="'completed_with_warnings' berarti sampling berjalan baik, tetapi model belum mereproduksi semua ciri data (lihat di bawah).")
    c2.metric("R-hat max", f"{conv.get('rhat_max', float('nan')):.4f}", help="Yang diharapkan: paling tinggi 1.01.")
    c3.metric("ESS bulk min", f"{conv.get('ess_bulk_min', float('nan')):.0f}",
              help="Jumlah sampel yang efektif independen; makin besar makin baik.")
    c4.metric("Divergences", conv.get("n_divergences", "?"), help="Yang diharapkan: 0.")
    fit = statistics.get("model_fit", {})
    if fit.get("ppc_fit_issues"):
        st.caption(
            "Peringatan: model belum mereproduksi skor yang paling ekstrem "
            f"({', '.join(fit['ppc_fit_issues'])}). Perbandingan di bawah membahas rata-rata, "
            "jadi dampaknya diperkirakan kecil, tetapi hal ini belum diuji."
        )

    contrasts = statistics.get("contrasts", {})
    st.markdown("**Perbandingan (satu baris = satu perbandingan)**")
    for title, keys in dd.contrast_groups(list(contrasts)):
        st.markdown(f"**{title}**")
        st.dataframe(
            dd.contrasts_table(contrasts, keys).style.format(
                {"mean": "{:+.4f}", "95% CI bawah": "{:+.4f}", "95% CI atas": "{:+.4f}", "P(>0)": "{:.3f}"}
            ),
            hide_index=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: TRY A HEADLINE (RQ4)
# ─────────────────────────────────────────────────────────────────────────────

def render_live_prediction(model: str):
    st.subheader("5. Coba judul sendiri (RQ4)")
    st.markdown(f"**Pertanyaan:** apa kata model terlatih tentang judul yang saya ketik? "
                f"(memakai model **{model}**; ganti di sidebar)")
    _how_to_read(gd.LIVE_HELP)

    space = _setting("DASHBOARD_SPACE")
    token = _setting("HF_TOKEN")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if space:
        # Remote mode: the model runs on the inference Space, this host needs no torch or checkpoints.
        ck_root = thesaurus = ""
        found = list(DOMAINS)
        st.markdown("**Apakah tab ini siap dipakai?**")
        st.markdown(f"- Siap: model dijalankan di mesin inferensi terpisah (`{space}`), jadi tidak ada yang perlu dipasang di sini")
    else:
        with st.expander("Pengaturan: lokasi checkpoint dan tesaurus"):
            ck_root = st.text_input("Folder checkpoint", value=os.environ.get("DASHBOARD_CHECKPOINT_DIR", os.path.join(repo, "checkpoints")),
                                    help="Susunan yang diharapkan: <folder>/<model>/<Domain>/best_model.pt")
            thesaurus = st.text_input("File tesaurus (dict.json)", value=os.path.join(repo, "dataset", "data", "dict.json"),
                                      help="Hanya dipakai bila Anda mencentang 'Ganti juga kata-katanya'.")
        found = [d for d in DOMAINS if os.path.exists(os.path.join(ck_root, model, d, "best_model.pt"))]
        st.markdown("**Apakah tab ini siap dipakai?**")
        st.markdown(
            f"- {'Siap' if _torch_available() else 'Belum ada'}: `torch` dan `transformers` terpasang\n"
            f"- {'Siap' if found else 'Belum ada'}: checkpoint terlatih untuk **{model}** ({len(found)} dari {len(DOMAINS)} domain ditemukan)\n"
            f"- {'Siap' if os.path.exists(thesaurus) else 'Belum ada'}: file tesaurus (hanya perlu untuk penggantian kata)"
        )
        if not _torch_available() or not found:
            st.info(
                "Tab ini bersifat opsional. Semua tab lain tetap berfungsi tanpanya. Untuk mengaktifkannya: "
                "(1) jalankan `pip install torch transformers`; "
                "(2) salin checkpoint terlatih ke folder checkpoint sehingga "
                f"`<folder>/{model}/<Domain>/best_model.pt` tersedia (atau atur `DASHBOARD_CHECKPOINT_DIR`); "
                "(3) muat ulang halaman ini. Alternatif: atur `DASHBOARD_SPACE` ke mesin inferensi jarak jauh."
            )
            return

    st.markdown("**Langkah 1: pilih spesialis domain**")
    domain = st.selectbox("Spesialis domain", found, key="live_domain",
                          help="Setiap spesialis dilatih pada satu topik berita. Pilih topik yang paling dekat dengan judul Anda.")
    ckpt = os.path.join(ck_root, model, domain, "best_model.pt")

    st.markdown("**Langkah 2: masukkan judul (berbahasa Indonesia)**")
    options = ["Ketik sendiri"] + list(gd.EXAMPLE_HEADLINES)
    choice = st.selectbox("Mulai dari contoh", options, key="live_example",
                          help="Contoh-contoh ini adalah judul asli dari dataset.")
    example = gd.EXAMPLE_HEADLINES.get(choice)
    if example:
        st.caption(f"Contoh ini berasal dari domain {example[0]}; pilih spesialis itu di atas agar paling sesuai.")
    text = st.text_area("Judul", value=example[1] if example else "", height=100,
                        placeholder="Masukkan judul berita ...", key=f"live_text_{choice}")

    st.markdown("**Langkah 3 (opsional): ganti kata-katanya**")
    use_perturbation = st.checkbox("Ganti juga kata-katanya (diganti dengan sinonim)",
                                   help="Memakai penggantian sinonim yang sama seperti pada eksperimen.")
    level_label = st.selectbox("Berapa banyak kata yang diganti", [LEVEL_LABELS[x] for x in dd.LEVELS]) if use_perturbation else None
    level = next((k for k in dd.LEVELS if LEVEL_LABELS[k] == level_label), None)

    st.markdown("**Langkah 4: jalankan**")
    if not st.button("Analisis", type="primary"):
        return
    if not text.strip():
        st.warning("Masukkan judul terlebih dahulu.")
        return

    try:
        if space:
            with st.spinner("Menganalisis di mesin inferensi (panggilan pertama bisa memakan waktu agak lama) ..."):
                result = _remote_analyze(space, token, model, domain, text, level)
        else:
            result = _local_analyze(model, ckpt, thesaurus, text, level)
    except Exception as exc:  # Space tertidur atau kuota habis; torch tidak ada; checkpoint rusak ...
        st.error(_explain_remote_error(exc) if space else f"Model tidak bisa dimuat: {exc}")
        return

    orig = result["original"]
    label, conf, proba = orig["label_id"], orig["confidence"], orig["probs"]
    st.markdown("**Hasil**")
    c1, c2 = st.columns(2)
    c1.metric("Prediksi (judul asli)", "Clickbait" if label == 1 else "Non-clickbait")
    c2.metric("Tingkat keyakinan", f"{conf:.1%}", help="Probabilitas dari model itu sendiri untuk prediksi ini. Bukan jaminan bahwa prediksinya benar.")

    pert = result.get("perturbed")
    if not use_perturbation or pert is None:
        return

    st.markdown(f"**Judul setelah kata diganti ({LEVEL_LABELS[level]})**")
    st.write(pert["text"])
    if not pert["perturbation_success"]:
        st.warning(
            f"Penggantian kata tidak memenuhi semua kriteria keberhasilan ({pert.get('feasibility_reason') or 'n/a'}); "
            f"{pert['words_changed']} dari {pert['total_words']} kata berubah. Pada eksperimen, judul "
            "seperti ini dikeluarkan dari subset sepadan."
        )
    changes = [{"kata asli": r["original"], "pengganti": r["replacement"],
                "kemiripan (cosine)": r["word_cosine_similarity"]} for r in pert.get("replacements", [])]
    if changes:
        st.caption("Kata yang diganti")
        st.dataframe(pd.DataFrame(changes).style.format({"kemiripan (cosine)": "{:.3f}"}), hide_index=True)

    p_label, p_conf, p_proba = pert["label_id"], pert["confidence"], pert["probs"]
    c1, c2 = st.columns(2)
    c1.metric("Prediksi (judul setelah kata diganti)", "Clickbait" if p_label == 1 else "Non-clickbait",
              delta="berubah" if p_label != label else "tetap", delta_color="inverse" if p_label != label else "off")
    c2.metric("Tingkat keyakinan", f"{p_conf:.1%}", delta=f"{p_conf - conf:+.1%}")

    fig = go.Figure()
    fig.add_bar(name="Asli", x=["Non-clickbait", "Clickbait"], y=list(map(float, proba)))
    fig.add_bar(name="Kata diganti", x=["Non-clickbait", "Clickbait"], y=list(map(float, p_proba)))
    fig.update_layout(barmode="group", yaxis_title="Probabilitas", height=300)
    st.plotly_chart(fig)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6: SUMMARY & DOWNLOADS
# ─────────────────────────────────────────────────────────────────────────────

def render_reliability(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]]):
    _header("6. Ringkasan & unduhan", "Apa temuan utamanya, dalam bahasa sehari-hari?")
    st.markdown(gd.SUMMARY_HELP)
    findings = dd.reliability_findings(all_results, statistics)
    for line in findings:
        st.markdown(f"- {line}")

    st.markdown("**Unduh**")
    full, matched = dd.full_test_vs_matched_tables(all_results)
    c1, c2 = st.columns(2)
    c1.download_button("Temuan (.txt)", "\n".join(findings), "reliability_summary.txt", "text/plain")
    c2.download_button(
        "Perbandingan model (.csv)",
        full.merge(matched, on="model", suffixes=(" [set uji penuh]", " [subset sepadan]")).to_csv(index=False),
        "model_comparison_split.csv", "text/csv",
        help="Kolom diberi tag [set uji penuh] atau [subset sepadan]; jangan dibandingkan antar kedua kelompok.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(page_title="Keandalan deteksi clickbait", layout="wide")
    st.title(gd.APP_TITLE)

    with st.sidebar:
        st.header("Tentang")
        st.caption("Hasil tiga detektor clickbait IndoBERT pada judul berita berbahasa Indonesia. "
                   "Baru pertama kali? Buka tab **Mulai di sini**.")
        default_root = dd.find_results_root(dd.candidate_results_roots(__file__))
        with st.expander("Lanjutan: folder hasil"):
            root = st.text_input("Folder hasil", value=default_root,
                                 help="Folder yang berisi base/, large/, lite/, dan statistical_analysis/. "
                                      "Ditemukan otomatis; ubah hanya bila ingin memuat hasil lain.")

    all_results = _load_results(root) if root else {}
    if not all_results:
        st.error(
            f"File <model>/complete_evaluation.json tidak ditemukan di '{root}'. "
            "Buka 'Lanjutan: folder hasil' di sidebar dan isi dengan folder yang berisi base/, large/, dan lite/ "
            "(atau atur variabel lingkungan DASHBOARD_RESULTS_DIR lalu jalankan ulang)."
        )
        return
    statistics = _load_statistics(root)

    with st.sidebar:
        model = st.selectbox(
            "Model yang ditinjau", list(all_results),
            help="Dipakai oleh heatmap (tab 2), tabel rinci (tab 3), dan demo langsung (tab 5). "
                 "Tab 1, 4, dan 6 selalu menampilkan semua model.",
        )
        st.caption(gd.MODEL_BLURBS.get(model, model))
        st.divider()
        st.caption("Model yang dimuat: " + ", ".join(all_results))
        st.caption("Hasil statistik: " + ("ditemukan" if statistics else "tidak ditemukan (tab 4 akan kosong)"))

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
