"""
Streamlit dashboard for the IndoBERT clickbait robustness study.

Run:   streamlit run src/dashboard_app.py

The dashboard reads the files written by the run_*.ipynb notebooks:

    <results>/<base|large|lite>/complete_evaluation.json
    <results>/statistical_analysis/statistical_analysis.json      (optional)

It opens on a "Start here" tab followed by six result tabs. Tabs 1 to 3 use the FULL TEST SET, tab 3's
Clean/Low/Medium/High use the MATCHED SUBSET; the two bases are never mixed in one table
or chart. All explanatory text lives in dashboard_guide.py.

    Mulai di sini                apa ini, cara memakai, glosarium, keterbatasan
    1. Akurasi keseluruhan       RQ2  in-domain vs cross-domain
    2. Domain baru               RQ1  matriks 5x5, Source Drop dan Target Drop
    3. Judul dengan kata diganti RQ3  Clean / Low / Medium / High pada judul yang identik
    4. Bukti statistik           kontras Bayesian (Macro-F1)
    5. Coba judul sendiri        RQ4  klasifikasi (dan penggantian kata) judul yang diketik
    6. Ringkasan & unduhan       temuan dalam bahasa sehari-hari dan unduhan
"""

import importlib.util
import os
import re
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
LEVEL_LABELS = {"clean": "Clean (tidak diganti)", "low": "Low (10%)", "medium": "Medium (20%)", "high": "High (30%)"}
LEVEL_SHORT_LABELS = {"clean": "Clean", "low": "Low (10%)", "medium": "Medium (20%)", "high": "High (30%)"}
MODEL_COLORS = {"base": "#3b82f6", "large": "#ef4444", "lite": "#22c55e"}


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS MOCKUP MATCHING
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
/* Main Background and Typography */
.stApp {
    background-color: #0e1117;
    color: #fafafa;
    font-family: "Source Sans Pro", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #262730;
    border-right: 1px solid rgba(255, 255, 255, 0.1);
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.1) !important;
}

/* Base custom boxes */
.st-box {
    background-color: #1a1d24;
    border: 1px solid rgba(250, 250, 250, 0.12);
    border-radius: 0.5rem;
    padding: 1rem;
    margin-bottom: 1rem;
}

.st-insight {
    background-color: rgba(16, 185, 129, 0.12);
    border-left: 0.25rem solid #10b981;
    border-radius: 0.35rem;
    padding: 0.85rem 1rem;
    color: #f1f5f9;
    font-size: 0.85rem;
    line-height: 1.5;
    margin-bottom: 1rem;
}

.st-info-box {
    background-color: rgba(0, 104, 201, 0.18);
    border-left: 0.25rem solid #0068c9;
    border-radius: 0.35rem;
    padding: 0.75rem 0.9rem;
    color: #f1f5f9;
    font-size: 0.82rem;
    line-height: 1.5;
    margin-bottom: 0.85rem;
}

.st-warning-box {
    background-color: rgba(255, 171, 0, 0.16);
    border-left: 0.25rem solid #ffab00;
    border-radius: 0.35rem;
    padding: 0.85rem 1rem;
    color: #fef3c7;
    font-size: 0.85rem;
    line-height: 1.5;
    margin-bottom: 1rem;
}

/* Metric card styling */
div[data-testid="stMetric"] {
    background-color: #1a1d24;
    border: 1px solid rgba(250, 250, 250, 0.12);
    border-radius: 0.5rem;
    padding: 0.9rem 1rem;
}
div[data-testid="stMetric"] label {
    font-size: 0.75rem !important;
    color: #94a3b8 !important;
}
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-size: 1.5rem !important;
    font-weight: 700 !important;
    color: #ffffff !important;
}

/* Tabs styling matching mockup */
.stTabs [data-baseweb="tab-list"] {
    gap: 1rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    background-color: transparent;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    color: #a3a8b8;
    font-size: 0.85rem;
    font-weight: 500;
    border-bottom: 2px solid transparent;
    background-color: transparent !important;
    padding: 0.5rem 0.25rem 0.65rem 0.25rem;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #fafafa;
}
.stTabs [aria-selected="true"] {
    color: #ff4b4b !important;
    border-bottom: 2px solid #ff4b4b !important;
    font-weight: 600 !important;
}

/* Native button primary */
button[kind="primary"] {
    background-color: #ff4b4b !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}
button[kind="primary"]:hover {
    background-color: #e63e3e !important;
}

/* Tables in dark theme */
div[data-testid="stDataFrame"] {
    background-color: #1a1d24;
    border: 1px solid rgba(250, 250, 250, 0.12);
    border-radius: 0.5rem;
    padding: 0.25rem;
}

/* Expander styling */
div[data-testid="stExpander"] {
    background-color: #1a1d24;
    border: 1px solid rgba(250, 250, 250, 0.12);
    border-radius: 0.5rem;
}
</style>
"""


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
    """Environment variable first, then Streamlit secrets."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


@st.cache_resource(show_spinner="Menghubungkan ke mesin inferensi ...")
def _space_client(space: str, token: str):
    from gradio_client import Client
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
    if level and level != "clean":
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
    msg = str(exc)
    if "quota" in msg.lower() or "exceeded" in msg.lower() or "limit" in msg.lower():
        return "Batas pemakaian mesin inferensi sedang tercapai. Coba lagi beberapa menit lagi."
    return ("Mesin inferensi belum merespons. Bila baru lama tidak dipakai, ia perlu sekitar satu menit untuk "
            "bangun; tunggu sebentar lalu tekan Analisis lagi. "
            f"(Rincian teknis: {type(exc).__name__}: {msg[:200]})")


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS & PRESENTATION
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_table(df: pd.DataFrame, fmt: str = "{:.4f}"):
    numeric = df.select_dtypes("number").columns
    return df.style.format({c: fmt for c in numeric if not str(c).startswith(("jumlah judul", "n", "pasangan"))})


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


# ─────────────────────────────────────────────────────────────────────────────
# TAB 0: MULAI DI SINI
# ─────────────────────────────────────────────────────────────────────────────

def render_start(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]], model: str):
    # Insight banner matching mockup
    st.markdown(
        """
        <div class="st-insight">
          <strong>Yang sedang diuji:</strong> Model dilatih mengenali judul clickbait pada domain berita (topik) tertentu, lalu diuji pada (1) <strong>domain berita yang berbeda</strong> dan (2) <strong>judul yang sebagian katanya diganti sinonim</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    s = dd.summarize_model_results(all_results[model])
    st.markdown(f"##### Angka utama untuk model <span style='color: #38bdf8;'>{model}</span> (bisa diganti di sidebar)", unsafe_allow_html=True)
    
    in_val = s.get("avg_in_domain_f1")
    cross_val = s.get("avg_cross_domain_f1")
    syn_val = s.get("matched_drop_high")

    delta_str = ""
    if in_val is not None and cross_val is not None:
        delta_val = cross_val - in_val
        delta_str = f"▼ {delta_val:.3f} (sedikit turun saat pindah domain)"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">Macro-F1 domain sendiri</div>
              <div style="font-size: 1.5rem; font-weight: 700; color: #ffffff; margin-top: 0.25rem;">
                {f"{in_val:.3f}" if in_val is not None else "—"}
              </div>
              <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.25rem;">Sangat tinggi saat domain sesuai latihan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">Macro-F1 domain lain</div>
              <div style="font-size: 1.5rem; font-weight: 700; color: #ffffff; margin-top: 0.25rem;">
                {f"{cross_val:.3f}" if cross_val is not None else "—"}
              </div>
              <div style="font-size: 0.75rem; color: #fb7185; margin-top: 0.25rem;">{delta_str if delta_str else "—"}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        syn_display = f"{-syn_val:+.3f}" if syn_val is not None else "—"
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">Perubahan saat 30% kata diganti</div>
              <div style="font-size: 1.5rem; font-weight: 700; color: #ffffff; margin-top: 0.25rem;">
                {syn_display}
              </div>
              <div style="font-size: 0.75rem; color: #34d399; margin-top: 0.25rem;">Hampir tidak berubah meski kata diganti</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Navigation summary table
    st.markdown(
        """
        <div class="st-box" style="padding: 0; overflow-x: auto;">
          <table style="width: 100%; text-align: left; font-size: 0.8rem; border-collapse: collapse;">
            <thead>
              <tr style="background-color: #0e1117; color: #cbd5e1; border-bottom: 1px solid rgba(255,255,255,0.1);">
                <th style="padding: 0.65rem 0.85rem;">Tab</th>
                <th style="padding: 0.65rem 0.85rem;">Apa yang bisa kamu lihat di sini</th>
                <th style="padding: 0.65rem 0.85rem;">Petunjuk</th>
              </tr>
            </thead>
            <tbody style="color: #e2e8f0;">
              <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">1. Akurasi keseluruhan</td>
                <td style="padding: 0.6rem 0.85rem;">Perbandingan skor saat domain sama vs domain baru di ketiga model.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 1 di atas</td>
              </tr>
              <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">2. Domain baru</td>
                <td style="padding: 0.6rem 0.85rem;">Peta perpindahan domain mana yang paling bikin skor turun.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 2 di atas</td>
              </tr>
              <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">3. Judul dengan kata diganti</td>
                <td style="padding: 0.6rem 0.85rem;">Efek mengganti 10%, 20%, atau 30% kata dengan sinonim.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 3 di atas</td>
              </tr>
              <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">4. Bukti statistik</td>
                <td style="padding: 0.6rem 0.85rem;">Cek apakah selisih skor memang nyata atau kebetulan.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 4 di atas</td>
              </tr>
              <tr style="border-bottom: 1px solid rgba(255,255,255,0.06);">
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">5. Coba judul sendiri</td>
                <td style="padding: 0.6rem 0.85rem;">Ketik judul berita sendiri dan lihat hasil tebakan model.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 5 di atas</td>
              </tr>
              <tr>
                <td style="padding: 0.6rem 0.85rem; font-weight: 500;">6. Ringkasan & unduhan</td>
                <td style="padding: 0.6rem 0.85rem;">Kesimpulan singkat, catatan batasan, dan tombol unduh.</td>
                <td style="padding: 0.6rem 0.85rem; color: #38bdf8;">Pilih Tab 6 di atas</td>
              </tr>
            </tbody>
          </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Info data & perbedaan 2 set judul (klik untuk membaca)", expanded=False):
        st.markdown(
            """
            **Data uji:** 5.000 judul berita bahasa Indonesia dari 5 domain (Technology, Politics, Health, Sport, Education; masing-masing 1.000 judul), dengan set uji 750 judul (150 per domain).
            
            **Mengapa angkanya bisa beda antar-tab?** Tab 1–2 memakai *set uji penuh* (750 judul), sedangkan Tab 3 memakai *subset sepadan* (361 judul yang bisa diganti sinonimnya di semua level). Karena jumlah dan jenis judulnya berbeda, angka keduanya tidak perlu disamakan langsung.
            """
        )

    with st.expander("Glosarium: arti istilah yang dipakai", expanded=False):
        for term, meaning in gd.GLOSSARY:
            st.markdown(f"**{term}**: {meaning}")

    with st.expander("Keterbatasan penelitian ini", expanded=False):
        for item in gd.LIMITS:
            st.markdown(f"- {item}")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: 1. AKURASI KESELURUHAN (RQ2)
# ─────────────────────────────────────────────────────────────────────────────

def render_overview(all_results: Dict[str, Dict[str, Any]]):
    st.markdown("### 1. Akurasi keseluruhan: domain sendiri vs domain baru")
    st.caption("Membandingkan ketepatan model saat menguji domain yang sudah dipelajari dengan domain yang belum pernah dilihat saat latihan.")

    st.markdown(
        """
        <div class="st-insight">
          <strong>Insight grafik:</strong> Semua model tetap berada di atas 0.85 di domain baru, tetapi ada penurunan 0.038–0.061 saat domain berganti. <strong>lite</strong> punya selisih penurunan paling kecil (0.038), sedangkan <strong>base</strong> paling tinggi di domain sendiri (0.916).
        </div>
        """,
        unsafe_allow_html=True,
    )

    table = dd.scenario_metrics_table(all_results)
    if table.empty:
        st.warning("Hasil in-domain / cross-domain tidak ditemukan.")
        return

    metric_label = st.selectbox(
        "Pilih metrik:",
        list(dd.METRIC_LABELS.values()),
        index=0,
        key="ov_metric_mockup",
        help="Macro-F1 adalah skor seimbang utama.",
    )

    sub = table[table["metric"] == metric_label]

    # Bar chart matching mockup style
    fig = go.Figure()
    fig.add_bar(
        x=sub["model"],
        y=sub["in_domain"],
        name="Domain sendiri (sudah dipelajari)",
        marker_color="#60a5fa",
        text=[f"{v:.3f}" for v in sub["in_domain"]],
        textposition="outside",
    )
    fig.add_bar(
        x=sub["model"],
        y=sub["cross_domain"],
        name="Domain lain (domain baru)",
        marker_color="#2563eb",
        text=[f"{v:.3f}" for v in sub["cross_domain"]],
        textposition="outside",
    )
    fig.update_layout(
        barmode="group",
        yaxis_title=metric_label,
        xaxis_title="Model",
        yaxis_range=[0.70, 1.00],
        height=380,
        plot_bgcolor="#1a1d24",
        paper_bgcolor="#1a1d24",
        font=dict(color="#fafafa", size=12),
        legend=dict(orientation="h", y=-0.2, font=dict(color="#cbd5e1")),
        margin=dict(l=40, r=40, t=30, b=50),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table matching mockup
    st.markdown("##### Tabel metrik lengkap")
    pivot = table.pivot_table(index=["model", "metric"], values=["in_domain", "cross_domain", "gap"])
    pivot = pivot[["in_domain", "cross_domain", "gap"]].reset_index().rename(columns={
        "in_domain": "Domain sendiri",
        "cross_domain": "Domain lain",
        "gap": "Selisih",
        "metric": "Metrik",
        "model": "Model",
    })
    st.dataframe(_fmt_table(pivot), hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: 2. DOMAIN BARU (RQ1)
# ─────────────────────────────────────────────────────────────────────────────

def render_domain_shift(all_results: Dict[str, Dict[str, Any]], model: str):
    results = all_results[model]
    st.markdown("### 2. Domain baru: di mana kinerja paling turun?")
    st.markdown(f"<p style='color: #cbd5e1; font-size: 0.85rem;'>Menampilkan model <strong style='color: #38bdf8;'>{model}</strong>. Setiap baris adalah model spesialis satu domain yang diuji ke semua kolom domain.</p>", unsafe_allow_html=True)

    metric_key = "macro_f1"
    matrix = dd.cross_domain_matrix(results, metric_key)

    col_hm, col_side = st.columns([2, 1])

    with col_hm:
        st.markdown(f"**Peta skor tiap pasangan domain ({model})** (baris = domain latihan, kolom = domain uji)")
        fig = go.Figure(go.Heatmap(
            z=matrix.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale=[[0.0, "#991b1b"], [0.5, "#d97706"], [1.0, "#059669"]],
            text=matrix.values,
            texttemplate="%{text:.3f}",
            colorbar=dict(title=dict(text="Macro-F1", font=dict(color="#ffffff")), tickfont=dict(color="#ffffff")),
            hovertemplate="Latihan: %{y}<br>Uji: %{x}<br>Skor: %{z:.4f}<extra></extra>",
        ))
        fig.update_layout(
            height=360,
            plot_bgcolor="#1a1d24",
            paper_bgcolor="#1a1d24",
            font=dict(color="#fafafa", size=11),
            margin=dict(l=40, r=40, t=20, b=40),
            xaxis=dict(title="Domain uji", gridcolor="rgba(255,255,255,0.08)"),
            yaxis=dict(title="Domain latihan", gridcolor="rgba(255,255,255,0.08)"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_side:
        st.markdown("**Rata-rata penurunan lintas domain**")
        summary_df = dd.domain_shift_summary(all_results, metric_key)
        if not summary_df.empty:
            st.dataframe(
                summary_df[["model", "rata-rata SD", "rata-rata TD"]].style.format({"rata-rata SD": "{:.4f}", "rata-rata TD": "{:.4f}"}),
                hide_index=True,
                use_container_width=True,
            )
        st.markdown(
            """
            <div style="font-size: 0.75rem; color: #94a3b8; line-height: 1.4; margin-top: 0.5rem;">
              <strong>SD (Source Drop):</strong> seberapa besar skor turun saat spesialis dipakai di domain lain.<br>
              <strong>TD (Target Drop):</strong> seberapa tertinggal dibanding spesialis asli domain tujuan.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Insight heatmap
    st.markdown(
        f"""
        <div class="st-insight">
          <strong>Insight heatmap:</strong> Warna hijau berarti skor tinggi; warna merah berarti skor turun cukup jauh. Pada model <strong>{model}</strong>, periksa pasangan dengan penurunan terbesar di bawah.
        </div>
        """,
        unsafe_allow_html=True,
    )

    pairs = dd.domain_shift_table(results, metric_key)
    if not pairs.empty:
        st.markdown(f"##### Pasangan dengan penurunan terbesar (model {model})")
        sorted_pairs = pairs.sort_values("SD", ascending=False).head(5).rename(
            columns={"source": "Domain latihan", "target": "Domain uji", "SD (%)": "Penurunan SD (%)", "TD (%)": "Penurunan TD (%)"}
        )
        st.dataframe(_fmt_table(sorted_pairs), hide_index=True, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: 3. JUDUL DENGAN KATA DIGANTI (RQ3)
# ─────────────────────────────────────────────────────────────────────────────

def render_perturbation(all_results: Dict[str, Dict[str, Any]], model: str):
    st.markdown("### 3. Judul dengan kata diganti: apakah ngaruh ke skor?")
    st.caption("Menguji apakah model tetap memberi tebakan yang sama ketika 10%, 20%, atau 30% kata pada judul diganti dengan sinonimnya—baik pada **topik sendiri (in-domain)** maupun **topik lain (cross-domain)**.")

    st.markdown(
        """
        <div class="st-insight">
          <strong>Insight grafik &amp; lintas-domain:</strong> Seluruh garis bergerak cukup landai dari <em>Clean</em> ke <em>High (30%)</em>, tetapi ada pemisahan jelas antara <strong>topik sendiri (garis penuh)</strong> dan <strong>topik lain (garis titik-titik)</strong>. F1 bisa tetap stabil bila perubahan prediksi terjadi ke dua arah.
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_key = "macro_f1"

    # Plotly Line Chart matching Mockup SVG
    fig = go.Figure()
    for name, res in all_results.items():
        for scenario, dash, desc in (("in_domain", "solid", "domain sama"), ("cross_domain", "dash", "domain lain")):
            curve = dd.perturbation_curve(dd.perturbation_rows(res, scenario, metric_key))
            if curve:
                fig.add_scatter(
                    x=[LEVEL_SHORT_LABELS[s] for s in dd.SEQUENCE],
                    y=[curve[s] for s in dd.SEQUENCE],
                    mode="lines+markers",
                    name=f"{name}, {desc}",
                    line=dict(color=MODEL_COLORS.get(name, "#3b82f6"), dash=dash, width=2.5),
                    marker=dict(size=7),
                )
    fig.update_layout(
        yaxis_title="Macro-F1",
        xaxis_title="Persentase kata yang diganti",
        height=380,
        plot_bgcolor="#1a1d24",
        paper_bgcolor="#1a1d24",
        font=dict(color="#fafafa", size=12),
        legend=dict(orientation="h", y=-0.25, font=dict(color="#cbd5e1")),
        margin=dict(l=40, r=40, t=30, b=50),
        xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table matching mockup
    st.markdown(f"##### Ringkasan perubahan skor & flip % per skenario (model <span style='color: #38bdf8;'>{model}</span>)", unsafe_allow_html=True)
    drops = []
    for scenario in ("in_domain", "cross_domain"):
        rows = dd.perturbation_rows(all_results[model], scenario, metric_key)
        if rows.empty:
            continue
        drops.append({
            "Skenario": "topik sendiri (in-domain)" if scenario == "in_domain" else "topik lain (cross-domain)",
            "Clean": rows["clean"].mean(),
            "Low (10%)": rows["low"].mean(),
            "Medium (20%)": rows["medium"].mean(),
            "High (30%)": rows["high"].mean(),
            "Clean - High": rows["drop_high"].mean(),
            "Flip % Low": f"{rows['flip_low'].mean():.2f}%" if pd.notnull(rows['flip_low'].mean()) else "—",
            "Flip % Med": f"{rows['flip_medium'].mean():.2f}%" if pd.notnull(rows['flip_medium'].mean()) else "—",
            "Flip % High": f"{rows['flip_high'].mean():.2f}%" if pd.notnull(rows['flip_high'].mean()) else "—",
        })
    df_drops = pd.DataFrame(drops)
    if not df_drops.empty:
        st.dataframe(
            df_drops.style.format({
                "Clean": "{:.4f}",
                "Low (10%)": "{:.4f}",
                "Medium (20%)": "{:.4f}",
                "High (30%)": "{:.4f}",
                "Clean - High": "{:+.4f}",
            }),
            hide_index=True,
            use_container_width=True,
        )
    st.caption("Clean − High: positif berarti skor turun, mendekati nol berarti nyaris tidak terpengaruh. Flip % = persentase judul yang prediksinya berubah dibanding prediksi Clean.")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: 4. BUKTI STATISTIK (BAYESIAN)
# ─────────────────────────────────────────────────────────────────────────────

def render_bayesian(statistics: Optional[Dict[str, Any]]):
    st.markdown("### 4. Bukti statistik: ini beneran beda atau kebetulan?")
    st.caption("Menguji apakah selisih skor antar-kondisi konsisten secara statistik.")

    if not statistics:
        st.warning("File statistical_analysis.json tidak ditemukan di folder hasil.")
        return

    st.markdown(
        """
        <div class="st-insight">
          <strong>Insight statistik:</strong> Perbedaan antara <strong>domain sendiri vs domain lain</strong> terbukti nyata (interval 95% tidak memuat 0). Sebaliknya, mengganti kata 10% atau 20% belum menunjukkan perbedaan yang meyakinkan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    conv = statistics.get("convergence", {})
    rhat = conv.get("rhat_max", float("nan"))
    ess = conv.get("ess_bulk_min", float("nan"))
    div = conv.get("n_divergences", 0)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">R-hat max (≤ 1.01 = baik)</div>
              <div style="font-size: 1.35rem; font-weight: 700; color: #34d399; font-family: monospace; margin-top: 0.25rem;">
                {f"{rhat:.4f}" if pd.notnull(rhat) else "—"}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">ESS bulk min</div>
              <div style="font-size: 1.35rem; font-weight: 700; color: #34d399; font-family: monospace; margin-top: 0.25rem;">
                {f"{ess:.0f}" if pd.notnull(ess) else "—"}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="st-box">
              <div style="font-size: 0.75rem; color: #94a3b8;">Divergences</div>
              <div style="font-size: 1.35rem; font-weight: 700; color: #34d399; font-family: monospace; margin-top: 0.25rem;">
                {div}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="st-warning-box">
          <strong>Catatan:</strong> Model statistik cocok untuk melihat rata-rata data, namun kurang pas untuk nilai ekstrem paling tinggi/rendah.
        </div>
        """,
        unsafe_allow_html=True,
    )

    contrasts = statistics.get("contrasts", {})
    st.markdown("##### Tabel perbandingan kontras")
    for title, keys in dd.contrast_groups(list(contrasts)):
        st.markdown(f"**{title}**")
        df_c = dd.contrasts_table(contrasts, keys)
        st.dataframe(
            df_c.style.format({
                "mean": "{:+.4f}",
                "95% CI bawah": "{:+.4f}",
                "95% CI atas": "{:+.4f}",
                "P(>0)": "{:.3f}",
            }),
            hide_index=True,
            use_container_width=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 5: 5. COBA JUDUL SENDIRI (RQ4)
# ─────────────────────────────────────────────────────────────────────────────

def render_live_prediction(model: str):
    st.markdown("### 5. Coba judul sendiri")
    st.markdown(f"<p style='color: #cbd5e1; font-size: 0.85rem;'>Memakai model <strong style='color: #38bdf8;'>{model}</strong>. Masukkan judul berita, pilih apakah mau diuji tanpa ganti kata (<strong>Clean</strong>) atau dengan sinonim, lalu jalankan.</p>", unsafe_allow_html=True)

    space = _setting("DASHBOARD_SPACE")
    token = _setting("HF_TOKEN")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if space:
        ck_root = thesaurus = ""
        found = list(DOMAINS)
    else:
        ck_root = os.environ.get("DASHBOARD_CHECKPOINT_DIR", os.path.join(repo, "checkpoints"))
        thesaurus = os.path.join(repo, "dataset", "data", "dict.json")
        found = [d for d in DOMAINS if os.path.exists(os.path.join(ck_root, model, d, "best_model.pt"))]

        if not _torch_available() or not found:
            st.info(
                "Tab inferensi lokal memerlukan `torch`, `transformers`, dan checkpoint model. "
                "Bila dijalankan secara remote, atur environment variable `DASHBOARD_SPACE`."
            )
            return

    c_dom, c_lvl = st.columns(2)
    with c_dom:
        domain = st.selectbox("Spesialis domain", found if found else list(DOMAINS), key="demo_domain_v2")
    with c_lvl:
        level_label = st.selectbox("Tingkat ganti kata", ["Clean (tidak diganti)", "Low (10%)", "Medium (20%)", "High (30%)"], key="demo_level_v2")
        level_map = {
            "Clean (tidak diganti)": "clean",
            "Low (10%)": "low",
            "Medium (20%)": "medium",
            "High (30%)": "high",
        }
        level = level_map[level_label]

    default_text = "hp terbaru: ada hp samsung dan oppo"
    text = st.text_input("Judul berita", value=default_text, key="demo_text_v2", placeholder="Tulis minimal 3 kata...")

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_clicked = st.button("Jalankan analisis", type="primary", use_container_width=True)

    if not run_clicked:
        return

    if len(text.strip().split()) < 3:
        st.warning("Tulis minimal 3 kata dulu ya supaya konteksnya terbaca.")
        return

    ckpt = os.path.join(ck_root, model, domain, "best_model.pt") if not space else ""

    try:
        if space:
            with st.spinner("Menganalisis di mesin inferensi ..."):
                result = _remote_analyze(space, token, model, domain, text, level if level != "clean" else None)
        else:
            result = _local_analyze(model, ckpt, thesaurus, text, level if level != "clean" else None)
    except Exception as exc:
        st.error(_explain_remote_error(exc) if space else f"Model tidak bisa dimuat: {exc}")
        return

    orig = result["original"]
    label_id = orig["label_id"]
    conf = orig["confidence"]
    is_clickbait = label_id == 1

    label_str = "Clickbait" if is_clickbait else "Non-clickbait"
    label_color = "#f43f5e" if is_clickbait else "#10b981"

    pert = result.get("perturbed")
    pert_text = pert["text"] if pert else text
    swap_info = "Tidak ada kata yang diganti (mode Clean)." if level == "clean" else (
        f"{pert.get('words_changed', 0)} kata diganti sinonim." if pert else "Tidak ada kata yang diganti."
    )

    c_res1, c_res2 = st.columns(2)
    with c_res1:
        st.markdown(
            f"""
            <div class="st-box" style="background-color: #0e1117;">
              <div style="font-size: 0.75rem; color: #94a3b8;">Tebakan model (judul asli)</div>
              <div style="font-size: 1.15rem; font-weight: 700; color: {label_color}; margin-top: 0.25rem;">
                {label_str}
              </div>
              <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">
                Keyakinan: <strong style="color: #ffffff;">{conf:.1%}</strong>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_res2:
        st.markdown(
            f"""
            <div class="st-box" style="background-color: #0e1117;">
              <div style="font-size: 0.75rem; color: #94a3b8;">Kondisi uji ({level_label})</div>
              <div style="font-size: 0.95rem; font-weight: 600; color: #ffffff; margin-top: 0.25rem;">
                {pert_text}
              </div>
              <div style="font-size: 0.75rem; color: #94a3b8; margin-top: 0.5rem;">
                {swap_info}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 6: 6. RINGKASAN & UNDUHAN
# ─────────────────────────────────────────────────────────────────────────────

def render_reliability(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]]):
    st.markdown("### 6. Ringkasan & unduhan")
    st.caption("Poin-poin utama hasil penelitian yang bisa langsung kamu pakai atau unduh.")

    findings = dd.reliability_findings(all_results, statistics)
    findings_html = "".join([f"<p style='margin-bottom: 0.4rem;'>• {re.sub(r'(\[[^\]]+\])', r'<span style=\"color: #38bdf8; font-family: monospace;\">\1</span>', f)}</p>" for f in findings])

    st.markdown(
        f"""
        <div class="st-box" style="line-height: 1.6; font-size: 0.85rem; color: #e2e8f0;">
          {findings_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="st-warning-box">
          <div style="font-weight: 600; margin-bottom: 0.25rem;">Hal yang perlu diingat (keterbatasan):</div>
          <p style="margin: 0 0 0.25rem 0;">• Tiap spesialis dilatih sekali (satu seed) dengan satu checkpoint.</p>
          <p style="margin: 0;">• Uji sinonim hanya mencakup 361 dari 750 judul yang lolos di ketiga level, dan label setelah ganti kata belum dicek manual satu per satu.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    full, matched = dd.full_test_vs_matched_tables(all_results)
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Unduh Temuan (.txt)",
            "\n".join(findings),
            "ringkasan_temuan.txt",
            "text/plain",
            use_container_width=True,
        )
    with c2:
        st.download_button(
            "Unduh Perbandingan model (.csv)",
            full.merge(matched, on="model", suffixes=(" [set uji penuh]", " [subset sepadan]")).to_csv(index=False),
            "model_comparison.csv",
            "text/csv",
            use_container_width=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP ENTRY
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Deteksi clickbait berbahasa Indonesia: seberapa andal?",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Sidebar matching mockup
    with st.sidebar:
        st.markdown("<label style='font-size: 0.75rem; color: #cbd5e1;'>Folder hasil</label>", unsafe_allow_html=True)
        default_root = dd.find_results_root(dd.candidate_results_roots(__file__))
        root = st.text_input("Folder hasil", value=default_root, label_visibility="collapsed")

        all_results = _load_results(root) if root else {}
        statistics = _load_statistics(root) if root else None

        if all_results:
            loaded_models = ", ".join(all_results.keys())
            stat_status = "ditemukan" if statistics else "tidak ditemukan"
            st.markdown(
                f"""
                <div style="font-size: 0.75rem; color: #e2e8f0; margin-top: 0.5rem; line-height: 1.5;">
                  <div>✅ Model yang dimuat: <strong>{loaded_models}</strong></div>
                  <div>✅ Hasil statistik: <strong>{stat_status}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        st.markdown("<label style='font-size: 0.75rem; color: #cbd5e1;'>Model yang ditinjau</label>", unsafe_allow_html=True)
        model_options = list(all_results.keys()) if all_results else ["base", "large", "lite"]
        model = st.selectbox("Model yang ditinjau", model_options, label_visibility="collapsed")
        
        st.caption(gd.MODEL_BLURBS.get(model, f"IndoBERT {model}"))

        st.markdown(
            f"""
            <div class="st-info-box">
              <strong>Macro-F1</strong> = skor ketepatan seimbang (skala 0–1; makin dekat 1 makin baik untuk mendeteksi judul clickbait maupun bukan clickbait).
              <div style="margin-top: 0.35rem; color: #7dd3fc;">Model aktif sekarang: <strong>{model}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="font-size: 0.7rem; color: #94a3b8; border-top: 1px solid rgba(255,255,255,0.1); padding-top: 0.75rem; margin-top: 1.5rem;">
              Tesis deteksi clickbait berita Indonesia • 3 varian IndoBERT
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not all_results:
        st.error(
            f"File <model>/complete_evaluation.json tidak ditemukan di '{root}'. "
            "Pastikan folder hasil berisi subfolder base/, large/, dan lite/."
        )
        return

    # Header section matching mockup
    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
          <h1 style="font-size: 1.75rem; font-weight: 700; color: #ffffff; margin-bottom: 0.25rem;">
            Deteksi clickbait berbahasa Indonesia: seberapa andal?
          </h1>
          <p style="font-size: 0.85rem; color: #cbd5e1; margin-top: 0;">
            Melihat seberapa tepat model AI mengenali judul clickbait, dan apakah ketepatannya tetap terjaga saat domain berita berganti atau katanya diganti sinonim.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 7 TABS MATCHING MOCKUP
    tab_titles = [
        "Mulai di sini",
        "1. Akurasi keseluruhan",
        "2. Domain baru",
        "3. Judul dengan kata diganti",
        "4. Bukti statistik",
        "5. Coba judul sendiri",
        "6. Ringkasan & unduhan",
    ]
    tabs = st.tabs(tab_titles)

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
