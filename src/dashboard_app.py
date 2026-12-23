"""
Streamlit dashboard for the IndoBERT clickbait detection project.

Run:   streamlit run src/dashboard_app.py

Struktur Tab:
    1. Pengenalan & Profil Penulis   Tentang projek, alasan projek dilakukan, tahun pelaksanaan, dan profil data peneliti.
    2. Deteksi & Eksplorasi Projek  Uji interaktif (klasifikasi + perturbasi sinonim), panduan, dan metrik ketahanan model.
"""

import base64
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
LEVEL_LABELS = {
    "clean": "Clean (tidak diganti)",
    "low": "Low (10%)",
    "medium": "Medium (20%)",
    "high": "High (30%)",
}
LEVEL_SHORT_LABELS = {
    "clean": "Clean",
    "low": "Low (10%)",
    "medium": "Medium (20%)",
    "high": "High (30%)",
}
MODEL_COLORS = {"base": "#3b82f6", "large": "#ef4444", "lite": "#22c55e"}


# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS MOCKUP MATCHING
# ─────────────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
.st-box {
    background-color: color-mix(in srgb, currentColor 5%, transparent);
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
    border-radius: 0.5rem;
    padding: 1rem;
    margin-bottom: 1rem;
}

div[data-testid="stHorizontalBlock"] {
    align-items: stretch !important;
}

div[data-testid="column"] {
    display: flex !important;
    flex-direction: column !important;
}

div[data-testid="column"] > div {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
}

div[data-testid="column"] > div > div[data-testid="stMarkdown"] {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
}

div[data-testid="column"] > div > div[data-testid="stMarkdown"] > div {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
}

.equal-box {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
    height: 100% !important;
    margin-bottom: 0 !important;
}
.st-insight, .st-info-box, .st-warning-box, .st-success-box {
    border-left: 0.25rem solid;
    border-radius: 0.35rem;
    padding: 0.85rem 1rem;
    line-height: 1.5;
    margin-bottom: 1rem;
}
.st-insight { background-color: rgba(16, 185, 129, 0.14); border-left-color: #10b981; }
.st-info-box { background-color: rgba(28, 131, 225, 0.14); border-left-color: #1c83e1; }
.st-warning-box { background-color: rgba(255, 171, 0, 0.16); border-left-color: #ffab00; }
.st-success-box { background-color: rgba(16, 185, 129, 0.14); border-left-color: #10b981; }

.st-muted { font-size: smaller; opacity: 0.7; }
.st-value { font-size: x-large; font-weight: 700; }
.st-value-mono { font-size: x-large; font-weight: 700; font-family: monospace; }
.st-accent { color: #1c83e1; }
.st-good { color: #09ab3b; }
.st-bad { color: #ff4b4b; }

/* ── Tab navigation bar (st.tabs - React Aria) ────────────────────────────── */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 1.5rem !important;
}

div[data-testid="stTab"] {
    padding-bottom: 0.65rem !important;
    background-color: transparent !important;
}

div[data-testid="stTab"] [data-testid="stMarkdownContainer"] p {
    font-size: 1.05rem !important;
    font-weight: 400 !important;
    color: rgba(255, 255, 255, 0.5) !important;
}

div[data-testid="stTab"][aria-selected="false"]:hover,
div[data-testid="stTab"][aria-selected="false"]:hover [data-testid="stMarkdownContainer"] p,
div[data-testid="stTab"][aria-selected="false"][data-hovered="true"],
div[data-testid="stTab"][aria-selected="false"][data-hovered="true"] [data-testid="stMarkdownContainer"] p {
    color: #ffffff !important;
}

div[data-testid="stTab"][aria-selected="true"],
div[data-testid="stTab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p {
    color: #ff4b4b !important;
    font-weight: 600 !important;
}

div[data-testid="stTab"] .react-aria-SelectionIndicator {
    background-color: #ff4b4b !important;
    height: 3px !important;
}

div[data-testid="stInfo"] {
    display: none !important;
}

div[data-testid="stMetric"], div[data-testid="stExpander"] {
    border: 1px solid color-mix(in srgb, currentColor 18%, transparent);
    border-radius: 0.5rem;
}
div[data-testid="stMetric"] { padding: 0.9rem 1rem; }

.profile-card {
    background-color: color-mix(in srgb, currentColor 4%, transparent);
    border: 1px solid color-mix(in srgb, currentColor 15%, transparent);
    border-radius: 0.6rem;
    padding: 1.5rem 1rem;
    text-align: center;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-height: 280px;
}

.profile-card a,
.profile-card a:hover,
.profile-card a:focus,
.profile-card a:active {
    display: none !important;
    pointer-events: none !important;
}

.profile-name {
    margin: 0.35rem 0 0.15rem 0;
    font-size: 1.1rem;
    font-weight: 700;
    line-height: 1.35;
}

.avatar-circle {
    width: 120px;
    height: 120px;
    border-radius: 50%;
    object-fit: cover;
    object-position: center;
    border: 3px solid #1c83e1;
    margin-bottom: 0.75rem;
    display: block;
}

.avatar-placeholder {
    width: 120px;
    height: 120px;
    border-radius: 50%;
    background-color: color-mix(in srgb, currentColor 12%, transparent);
    border: 3px solid #1c83e1;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2.2rem;
    font-weight: 700;
    color: #1c83e1;
}
</style>
"""


# ─────────────────────────────────────────────────────────────────────────────
# CACHED LOADERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Memuat data projek ...")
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


@st.cache_resource(show_spinner="Menghubungkan ke layanan inferensi model ...")
def _space_client(space: str, token: str):
    from gradio_client import Client
    return Client(space, token=token or None)


def _remote_analyze(space: str, token: str, model: str, domain: str, text: str, level: Optional[str]) -> Dict[str, Any]:
    """Call the inference Space. Returns the same dict shape as _local_analyze."""
    return _space_client(space, token).predict(model, domain, text, level or "", api_name="/analyze")


@st.cache_resource(show_spinner="Memuat model klasifikasi ...")
def _load_specialist(model: str, checkpoint_path: str):
    from model_trainer import ModelTrainer
    trainer = ModelTrainer(model_name=MODEL_NAMES[model])
    trainer.load_checkpoint(checkpoint_path)
    return trainer


@st.cache_resource(show_spinner="Memuat modul sinonim tesaurus ...")
def _load_perturbation_engine(thesaurus_path: str):
    from perturbation_engine import PerturbationEngine
    return PerturbationEngine(thesaurus_path=thesaurus_path)


def _local_analyze(model: str, ckpt: str, thesaurus: str, text: str, level: Optional[str]) -> Dict[str, Any]:
    trainer = _load_specialist(model, ckpt)

    def classify(t: str) -> Dict[str, Any]:
        pred, proba = trainer.predict([t])
        label = int(pred[0])
        return {
            "text": t,
            "label_id": label,
            "confidence": float(proba[0][label]),
            "probs": [float(proba[0][0]), float(proba[0][1])],
        }

    result: Dict[str, Any] = {"original": classify(text)}
    if level and level != "clean":
        meta = _load_perturbation_engine(thesaurus).apply_perturbation_with_metadata(text, level)

        success = bool(meta["perturbation_success"])
        returned_text = meta["perturbed_text"] if success else text

        result["perturbed"] = {
            **classify(returned_text),
            "perturbation_success": success,
            "feasibility_reason": str(meta.get("feasibility_reason", "")),
            "words_changed": int(meta["words_changed"]),
            "total_words": int(meta["total_words"]),
            "requested_target": int(meta["target_words"]),
            "eligible_words": int(meta["eligible_words"]),
            "actual_target_words": int(meta["actual_target_words"]),
            "replacements": [
                {
                    "original": r["original"],
                    "replacement": r["replacement"],
                    "word_cosine_similarity": float(r["word_cosine_similarity"]),
                }
                for r in meta.get("replacements", [])
            ],
        }
    return result


def _explain_remote_error(exc: Exception) -> str:
    msg = str(exc)
    if "quota" in msg.lower() or "exceeded" in msg.lower() or "limit" in msg.lower():
        return "Batas pemakaian server inferensi sedang tercapai. Silakan coba kembali dalam beberapa saat."
    return (
        "Server inferensi sedang menyiapkan model. Jika baru pertama kali dibuka, server memerlukan waktu "
        "sekitar 1 menit untuk aktif. Silakan tunggu sebentar lalu klik tombol jalankan lagi. "
        f"(Keterangan teknis: {type(exc).__name__}: {msg[:200]})"
    )


# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _fmt_table(df: pd.DataFrame, fmt: str = "{:.4f}"):
    out = df.copy()
    numeric = out.select_dtypes("number").columns
    for c in numeric:
        if str(c).startswith(("jumlah judul", "n", "pasangan")):
            out[c] = out[c].apply(lambda v: "" if pd.isna(v) else f"{int(v)}")
        else:
            out[c] = out[c].apply(lambda v: "" if pd.isna(v) else fmt.format(v))
    return out


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None


def _get_image_base64(filename: str) -> Optional[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    grandparent = os.path.dirname(parent)

    candidates = [
        os.path.join(parent, "media", filename),
        os.path.join(here, "media", filename),
        os.path.join(os.getcwd(), "media", filename),
        os.path.join(grandparent, filename),
        os.path.join(parent, filename),
        os.path.join(here, filename),
        os.path.join(os.getcwd(), filename),
        f"/Users/graceesthersimanjuntak/Downloads/Me/thesis-v1/{filename}",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    return base64.b64encode(f.read()).decode("utf-8")
            except Exception:
                pass
    return None


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: PENGENALAN & PROFIL DATA PENULIS
# ─────────────────────────────────────────────────────────────────────────────

def render_introduction_tab():
    # 2 Kolom Ringkasan Projek & Latar Belakang (Rendered dalam 1 CSS Grid agar selalu 100% sejajar di semua zoom level)
    st.markdown(
        """
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.25rem; align-items: stretch; margin-bottom: 1.5rem;">
          <div class="st-box" style="display: flex; flex-direction: column; justify-content: space-between; height: 100%; margin-bottom: 0;">
            <div>
              <div style="font-weight: 700; color: #1c83e1; font-size: 0.95rem; text-transform: uppercase; margin-bottom: 0.6rem;">
                TENTANG PROJEK
              </div>
              <p style="margin-bottom: 0.6rem; line-height: 1.55;">
                Projek ini mengembangkan sistem klasifikasi teks berbasis arsitektur <strong>IndoBERT</strong> (varian <em>Lite, Base</em>, dan <em>Large</em>) yang dilatih menggunakan <strong>5.000 judul berita</strong> bahasa Indonesia dari 5 portal berita nasional terkemuka.
              </p>
              <p style="margin-bottom: 0.6rem; line-height: 1.55;">
                Data mencakup 5 topik berita utama: <strong>Kesehatan, Olahraga, Pendidikan, Teknologi, dan Politik</strong> untuk mengelompokkan judul berita secara otomatis menjadi kategori <em>Clickbait</em> atau <em>Non-clickbait</em>.
              </p>
              <p style="margin-bottom: 0.6rem; line-height: 1.55;">
                Sistem mengevaluasi performa model saat diuji pada topik yang sama maupun topik baru, serta menguji ketahanan model terhadap variasi sinonim kata.
              </p>
            </div>
            <div style="margin-top: 0.75rem; padding-top: 0.5rem; border-top: 1px solid color-mix(in srgb, currentColor 12%, transparent); font-size: 0.9rem;">
              <strong>Tahun Pelaksanaan:</strong> 2026/2027
            </div>
          </div>
          <div class="st-box" style="display: flex; flex-direction: column; justify-content: space-between; height: 100%; margin-bottom: 0;">
            <div>
              <div style="font-weight: 700; color: #059669; font-size: 0.95rem; text-transform: uppercase; margin-bottom: 0.6rem;">
                ALASAN PROJEK DILAKUKAN
              </div>
              <ul style="margin: 0; padding-left: 1.2rem; line-height: 1.55;">
                <li style="margin-bottom: 0.5rem;">
                  <strong>Penyebaran Clickbait yang Masif:</strong> Judul berita yang melebih-lebihkan fakta sering kali mengecoh pembaca di media digital dan menurunkan kredibilitas informasi.
                </li>
                <li style="margin-bottom: 0.5rem;">
                  <strong>Tantangan Perubahan Topik (Domain Shift):</strong> Model AI yang hanya dilatih pada satu topik berita (misal: Politik) kerap mengalami penurunan akurasi saat diterapkan pada topik lain (misal: Kesehatan).
                </li>
                <li>
                  <strong>Ketahanan terhadap Variasi Kata:</strong> Penulis berita sering menggunakan sinonim atau variasi padanan kata yang berpotensi mengelabui sistem deteksi otomatis jika model tidak diuji secara andal.
                </li>
              </ul>
            </div>
            <div style="margin-top: 0.75rem; padding-top: 0.5rem; border-top: 1px solid color-mix(in srgb, currentColor 12%, transparent); font-size: 0.9rem;">
              <strong>Fokus Pengujian:</strong> Lintas Topik & Substitusi Sinonim
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Tim Peneliti & Pengembang Projek")
    st.caption("Projek ini dikerjakan oleh tim peneliti Program Studi Data Science (Tahun Akademik 2026/2027).")

    p1, p2, p3 = st.columns(3)

    grace_b64 = _get_image_base64("Grace_Esther_Photo.jpg")
    common_b64 = _get_image_base64("8ae9e92fa4e69967aa61bf2bda967b7b.jpg")

    def _render_avatar_html(b64_str: Optional[str], initial: str) -> str:
        if b64_str:
            return f'<img src="data:image/jpeg;base64,{b64_str}" class="avatar-circle" alt="Foto Profil" />'
        return f'<div class="avatar-placeholder">{initial}</div>'

    with p1:
        avatar_html = _render_avatar_html(grace_b64, "G")
        st.markdown(
            f"""
            <div class="profile-card">
              {avatar_html}
              <div class="profile-name">GRACE ESTHER DAMERIA SIMANJUNTAK</div>
              <div class="st-muted" style="margin-bottom: 0.35rem; font-size: 0.88rem;">NIM: <em>2702305576</em></div>
              <div style="font-size: 0.9rem; font-weight: 500; color: #1c83e1;">Peneliti & Pengembang Projek</div>
              <div class="st-muted" style="font-size: 0.82rem; margin-top: 0.25rem;">Tahun Pelaksanaan 2026/2027</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p2:
        avatar_html = _render_avatar_html(common_b64, "A")
        st.markdown(
            f"""
            <div class="profile-card">
              {avatar_html}
              <div class="profile-name">ANGELA VALERIE CHRISTY</div>
              <div class="st-muted" style="margin-bottom: 0.35rem; font-size: 0.88rem;">NIM: <em>2702244624</em></div>
              <div style="font-size: 0.9rem; font-weight: 500; color: #1c83e1;">Peneliti & Pengembang Projek</div>
              <div class="st-muted" style="font-size: 0.82rem; margin-top: 0.25rem;">Tahun Pelaksanaan 2026/2027</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with p3:
        avatar_html = _render_avatar_html(common_b64, "K")
        st.markdown(
            f"""
            <div class="profile-card">
              {avatar_html}
              <div class="profile-name">KHANSA NABILAH AWALI</div>
              <div class="st-muted" style="margin-bottom: 0.35rem; font-size: 0.88rem;">NIM: <em>2702349836</em></div>
              <div style="font-size: 0.9rem; font-weight: 500; color: #1c83e1;">Peneliti & Pengembang Projek</div>
              <div class="st-muted" style="font-size: 0.82rem; margin-top: 0.25rem;">Tahun Pelaksanaan 2026/2027</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: DETEKSI & EKSPLORASI PROJEK
# ─────────────────────────────────────────────────────────────────────────────

def render_interactive_and_dashboard_tab(all_results: Dict[str, Dict[str, Any]], statistics: Optional[Dict[str, Any]], model: str):
    st.markdown("### Uji Interaktif Deteksi Judul Berita")
    st.markdown(
        f"<p>Sistem menggunakan model terlatih <strong style='color: #1c83e1;'>IndoBERT {model.upper()}</strong>. "
        "Ketik judul berita pada formulir di bawah ini untuk melihat apakah model mengenalinya sebagai <em>Clickbait</em> atau <em>Non-clickbait</em>.</p>",
        unsafe_allow_html=True,
    )

    # Panduan Penggunaan & Batasan Input
    with st.expander("Panduan Penggunaan, Pengertian Clickbait & Batasan Input (Klik untuk membaca)", expanded=False):
        c_g1, c_g2 = st.columns(2)
        with c_g1:
            st.markdown(
                """
                **Apa itu Clickbait?**
                *Clickbait* adalah judul berita yang dirancang secara sengaja untuk memancing rasa penasaran secara berlebihan, sering kali menyembunyikan informasi inti, menggunakan kata bombastis/hiperbola, atau memicu emosi agar pembaca mengklik tautan tersebut.

                **Contoh Judul Clickbait:**
                - *"Geger! Ternyata Ini Alasan Rahasia di Balik Keputusan Mengejutkan Sang Menteri..."* (Menyembunyikan informasi & bombastis)
                - *"Bikin Kaget, Begini Cara Cepat Kaya dalam Semalam yang Jarang Diketahui Orang!"* (Janji berlebihan)

                **Contoh Judul Non-Clickbait (Informatif):**
                - *"Kementerian Kesehatan Luncurkan 5 Program Layanan Posyandu Terpadu di Jakarta."*
                - *"Harga Saham Sektor Teknologi Mengalami Kenaikan 2,4 Persen pada Penutupan Hari Ini."*
                """
            )
        with c_g2:
            st.markdown(
                """
                **Ketentuan & Batasan Input Judul:**
                1. **Minimal 3 Kata:** Model membutuhkan konteks kalimat yang utuh minimal 3 kata agar dapat membaca struktur makna.
                   - *Contoh tidak valid:* `"Harga BBM"` (Hanya 2 kata $\rightarrow$ ditolak).
                   - *Contoh valid:* `"Pemerintah resmi mengumumkan penyesuaian harga BBM nasional."` (8 kata $\rightarrow$ diterima).
                2. **Bahasa:** Disarankan menggunakan judul berita berbahasa Indonesia.
                3. **Uji Sinonim (Perturbasi):** Fitur ini mengganti 10%, 20%, atau 30% kata dengan padanan sinonim resmi dari tesaurus bahasa Indonesia dengan tingkat kemiripan makna $0.80 - 0.95$.
                   - *Catatan:* Untuk tingkat *High (30%)*, kalimat idealnya memiliki minimal 4–5 kata yang memiliki padanan kata dalam tesaurus.
                """
            )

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
            st.warning(
                "Mode inferensi lokal aktif: Checkpoint model lokal belum terdeteksi. "
                "Untuk uji coba interaktif daring, sambungkan DASHBOARD_SPACE ke server Hugging Face Space."
            )

    c_dom, c_lvl = st.columns(2)
    with c_dom:
        domain = st.selectbox("Pilih Topik Berita (Spesialis Model)", found if found else list(DOMAINS), key="demo_domain_v2")
    with c_lvl:
        level_label = st.selectbox(
            "Uji Variasi Kata (Sinonim)",
            ["Clean (Asli / Tanpa Diganti)", "Low (Ganti 10% Kata)", "Medium (Ganti 20% Kata)", "High (Ganti 30% Kata)"],
            key="demo_level_v2",
        )
        level_map = {
            "Clean (Asli / Tanpa Diganti)": "clean",
            "Low (Ganti 10% Kata)": "low",
            "Medium (Ganti 20% Kata)": "medium",
            "High (Ganti 30% Kata)": "high",
        }
        level = level_map[level_label]

    text = st.text_input(
        "Ketikkan Judul Berita yang Ingin Diuji (Minimal 3 Kata)",
        value="",
        key="demo_text_v2",
        placeholder="Ketik judul berita di sini...",
    )
    st.caption("Contoh judul: hp terbaru: ada hp samsung dan oppo")

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_clicked = st.button("Jalankan Model", type="primary", use_container_width=True)

    if run_clicked:
        words_list = text.split()
        normalized_text = " ".join(words_list)
        word_count = len(words_list)

        if word_count < 3:
            st.warning(
                f"**Input Belum Memenuhi Syarat Minimal:** Judul yang Anda masukkan hanya memiliki **{word_count} kata** (`{normalized_text}`). "
                "Sistem mewajibkan minimal **3 kata** agar struktur kalimat dapat dianalisis secara akurat oleh model AI. "
                "Silakan tambahkan kata pendukung pada judul Anda."
            )
        else:
            ckpt = os.path.join(ck_root, model, domain, "best_model.pt") if not space else ""

            try:
                if space:
                    with st.spinner("Model sedang memproses judul berita..."):
                        result = _remote_analyze(space, token, model, domain, normalized_text, level if level != "clean" else None)
                else:
                    result = _local_analyze(model, ckpt, thesaurus, normalized_text, level if level != "clean" else None)
            except Exception as exc:
                st.error(_explain_remote_error(exc) if space else f"Model tidak dapat dijalankan: {exc}")
                result = None

            if result is not None:
                orig = result["original"]
                label_id = orig["label_id"]
                conf = orig["confidence"]
                is_clickbait = label_id == 1

                label_str = "CLICKBAIT" if is_clickbait else "NON-CLICKBAIT"
                label_color = "#f43f5e" if is_clickbait else "#10b981"
                label_desc = "Judul ini terindikasi memancing klik secara berlebihan." if is_clickbait else "Judul ini terindikasi wajar dan informatif."

                pert = result.get("perturbed")
                pert_text = pert["text"] if pert else normalized_text

                words_changed = pert.get("words_changed", 0) if pert else 0
                perturbation_success = bool(pert.get("perturbation_success", False)) if pert else False
                requested_target = pert.get("requested_target", 0) if pert else 0
                eligible_words = pert.get("eligible_words", 0) if pert else 0
                reason = pert.get("feasibility_reason", "") if pert else ""

                if level == "clean":
                    swap_info = "Judul diuji dalam bentuk aslinya tanpa modifikasi kata."
                    warning_msg = None
                    calc_explanation = None
                elif perturbation_success:
                    swap_info = f"Berhasil mengganti {words_changed} kata dengan sinonim kontekstual."
                    warning_msg = None
                    calc_explanation = None
                else:
                    swap_info = f"Penggantian kata tidak tuntas ({words_changed}/{requested_target} kata berhasil diganti)."
                    
                    target_ratio_pct = {"low": "10%", "medium": "20%", "high": "30%"}.get(level, "")

                    # Terjemahkan kode alasan internal ke bahasa Indonesia yang ramah pengguna awam
                    if reason == "TARGET_COUNT_ROUNDED_TO_ZERO" or (requested_target == 0 and word_count < 5):
                        reason_friendly = "Jumlah kata terlalu sedikit untuk persentase penggantian yang dipilih (target pembulatan menghasilkan 0 kata)"
                    elif reason == "INSUFFICIENT_ELIGIBLE_WORDS":
                        reason_friendly = "Kosakata dalam judul tidak memiliki cukup padanan sinonim yang cocok dalam tesaurus"
                    elif reason == "INSUFFICIENT_VALID_REPLACEMENTS":
                        reason_friendly = "Kandidat kata pengganti tidak memenuhi batas kemiripan makna [0.80 - 0.95]"
                    elif not reason:
                        reason_friendly = "Kosakata dalam judul belum memenuhi kriteria padanan sinonim yang ditentukan"
                    else:
                        reason_friendly = "Tidak ditemukan kata pengganti yang memenuhi kriteria kemiripan konteks"

                    if reason == "TARGET_COUNT_ROUNDED_TO_ZERO" or requested_target == 0:
                        warning_msg = (
                            f"**Penyebab:** Pada tingkat {level_label} ({target_ratio_pct}), judul dengan {word_count} kata menghasilkan target penggantian 0 kata. "
                            "Untuk menguji variasi kata pada tingkat ini, disarankan menggunakan judul berita yang memiliki minimal 5-10 kata."
                        )
                        calc_explanation = (
                            f"**Rincian Perhitungan Sistem:**\n"
                            f"- Total kata dalam judul: **{word_count} kata**\n"
                            f"- Persentase target ({target_ratio_pct}): **{word_count} × {target_ratio_pct} = {requested_target} kata**\n"
                            f"- Kata yang memenuhi syarat: **{eligible_words} kata**\n"
                            f"*Karena target perhitungan menghasilkan 0 kata, model tetap menguji judul dalam bentuk aslinya.*"
                        )
                    elif reason == "INSUFFICIENT_ELIGIBLE_WORDS" or word_count < 4:
                        warning_msg = (
                            f"**Penyebab:** Kalimat terlalu pendek ({word_count} kata) atau kosakata dalam judul tidak memiliki cukup padanan sinonim yang sesuai di tesaurus pada rentang kemiripan [0.80, 0.95]."
                        )
                        calc_explanation = (
                            f"**Rincian Perhitungan Sistem:**\n"
                            f"- Total kata dalam judul: **{word_count} kata**\n"
                            f"- Target penggantian ({target_ratio_pct}): **{requested_target} kata**\n"
                            f"- Kata yang memenuhi syarat tesaurus: **{eligible_words} kata**\n"
                            f"- Kata yang berhasil diganti: **{words_changed} kata**\n"
                            f"*Karena kata yang memenuhi syarat ({eligible_words}) lebih sedikit dari target ({requested_target}), sistem mengembalikan teks asli agar evaluasi tetap valid.*"
                        )
                    else:
                        warning_msg = (
                            f"Penggantian kata belum memenuhi target rasio ({words_changed} dari {requested_target} kata berhasil diganti). "
                            f"Keterangan: {reason_friendly}."
                        )
                        calc_explanation = (
                            f"- Total kata: {word_count} | Target penggantian: {requested_target} kata | Kata memenuhi syarat: {eligible_words} kata."
                        )

                st.markdown(
                    f"""
                    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; align-items: stretch; margin-top: 0.5rem; margin-bottom: 0.5rem;">
                      <div class="st-box" style="display: flex; flex-direction: column; justify-content: space-between; height: 100%; margin-bottom: 0;">
                        <div>
                          <div class="st-muted">Hasil Klasifikasi Judul Asli</div>
                          <div style="font-size: 1.4rem; font-weight: 800; color: {label_color}; margin-top: 0.25rem;">
                            {label_str}
                          </div>
                          <div style="font-size: 0.9rem; margin-top: 0.2rem; opacity: 0.85;">
                            {label_desc}
                          </div>
                        </div>
                        <div class="st-muted" style="margin-top: 0.75rem; padding-top: 0.4rem; border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); font-size: 0.9rem;">
                          Tingkat Keyakinan Model: <strong>{conf:.1%}</strong>
                        </div>
                      </div>
                      <div class="st-box" style="display: flex; flex-direction: column; justify-content: space-between; height: 100%; margin-bottom: 0;">
                        <div>
                          <div class="st-muted">Hasil Uji Variasi ({level_label})</div>
                          <div style="font-weight: 600; font-size: 1.05rem; margin-top: 0.25rem; line-height: 1.45;">
                            {pert_text}
                          </div>
                        </div>
                        <div class="st-muted" style="margin-top: 0.75rem; padding-top: 0.4rem; border-top: 1px solid color-mix(in srgb, currentColor 10%, transparent); font-size: 0.88rem;">
                          {swap_info}
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if warning_msg:
                    st.warning(f"**Informasi Penggantian Kata (Perturbasi):**\n\n{warning_msg}\n\n{calc_explanation}")
                elif level != "clean" and perturbation_success:
                    st.success(f"**Perturbasi Berhasil:** {words_changed} kata berhasil disubstitusi dengan padanan sinonim berbobot semantik sepadan.")

    st.divider()

    # Bagian Dashboard Analisis Kinerja Model
    st.markdown("### Analisis & Metrik Ketahanan Projek")
    st.caption("Eksplorasi performa model IndoBERT pada topik berita yang sama (In-Domain), topik baru (Cross-Domain), serta ketahanan terhadap penggantian sinonim kata.")

    s = dd.summarize_model_results(all_results[model])
    in_val = s.get("avg_in_domain_f1")
    cross_val = s.get("avg_cross_domain_f1")
    syn_val = s.get("matched_drop_high")

    delta_str = ""
    if in_val is not None and cross_val is not None:
        delta_val = cross_val - in_val
        delta_str = f"Turun {abs(delta_val):.3f} saat pindah ke topik berita baru"

    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="st-box">
              <div class="st-muted">Akurasi Rata-rata (Topik Sama / In-Domain)</div>
              <div class="st-value" style="margin-top: 0.25rem;">
                {f"{in_val:.3f}" if in_val is not None else "—"}
              </div>
              <div class="st-muted" style="margin-top: 0.25rem;">Sangat tinggi pada topik yang dilatihkan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="st-box">
              <div class="st-muted">Akurasi Rata-rata (Topik Baru / Cross-Domain)</div>
              <div class="st-value" style="margin-top: 0.25rem;">
                {f"{cross_val:.3f}" if cross_val is not None else "—"}
              </div>
              <div class="st-muted st-bad" style="margin-top: 0.25rem;">{delta_str if delta_str else "—"}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        syn_display = f"{-syn_val:+.3f}" if syn_val is not None else "—"
        st.markdown(
            f"""
            <div class="st-box">
              <div class="st-muted">Ketahanan Ganti Kata (30% Sinonim)</div>
              <div class="st-value" style="margin-top: 0.25rem;">
                {syn_display}
              </div>
              <div class="st-muted st-good" style="margin-top: 0.25rem;">Sangat tangguh meski kata diubah</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Sub-Visualisasi Ringkas & Intuitif
    st.markdown("#### 1. Perbandingan Ketahanan 3 Varian Model")
    table = dd.scenario_metrics_table(all_results)
    if not table.empty:
        metric_label = "Macro-F1"
        sub = table[table["metric"] == metric_label]

        fig_bar = go.Figure()
        fig_bar.add_bar(
            x=sub["model"].str.upper(),
            y=sub["in_domain"],
            name="Topik Sama (In-Domain)",
            marker_color="#60a5fa",
            text=[f"{v:.3f}" for v in sub["in_domain"]],
            textposition="outside",
        )
        fig_bar.add_bar(
            x=sub["model"].str.upper(),
            y=sub["cross_domain"],
            name="Topik Baru (Cross-Domain)",
            marker_color="#2563eb",
            text=[f"{v:.3f}" for v in sub["cross_domain"]],
            textposition="outside",
        )
        fig_bar.update_layout(
            barmode="group",
            yaxis_title="Skor Macro-F1",
            xaxis_title="Varian IndoBERT",
            yaxis_range=[0.70, 1.00],
            height=340,
            legend=dict(orientation="h", y=-0.2),
            margin=dict(l=30, r=30, t=20, b=40),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    c_hm, c_curv = st.columns(2)
    with c_hm:
        st.markdown(f"#### 2. Matriks Perpindahan Topik ({model.upper()})")
        matrix = dd.cross_domain_matrix(all_results[model], "macro_f1")
        fig_hm = go.Figure(go.Heatmap(
            z=matrix.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            xgap=2,
            ygap=2,
            colorscale=[[0.0, "#991b1b"], [0.5, "#d97706"], [1.0, "#059669"]],
            text=matrix.values,
            texttemplate="%{text:.3f}",
            colorbar=dict(title=dict(text="F1")),
            hovertemplate="Latihan: %{y}<br>Uji: %{x}<br>Skor: %{z:.4f}<extra></extra>",
        ))
        fig_hm.update_layout(
            height=320,
            margin=dict(l=30, r=30, t=20, b=40),
            xaxis=dict(title="Topik Uji"),
            yaxis=dict(title="Topik Latihan"),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

    with c_curv:
        st.markdown("#### 3. Ketahanan Terhadap Penggantian Sinonim")
        fig_pert = go.Figure()
        for name, res in all_results.items():
            curve_in = dd.perturbation_curve(dd.perturbation_rows(res, "in_domain", "macro_f1"))
            if curve_in:
                fig_pert.add_scatter(
                    x=[LEVEL_SHORT_LABELS[s] for s in dd.SEQUENCE],
                    y=[curve_in[s] for s in dd.SEQUENCE],
                    mode="lines+markers",
                    name=f"{name.upper()} (Topik Sama)",
                    line=dict(color=MODEL_COLORS.get(name, "#3b82f6"), width=2),
                )
        fig_pert.update_layout(
            yaxis_title="Skor Macro-F1",
            xaxis_title="Tingkat Penggantian Kata",
            height=320,
            legend=dict(orientation="h", y=-0.25),
            margin=dict(l=30, r=30, t=20, b=40),
        )
        st.plotly_chart(fig_pert, use_container_width=True)

    # Ringkasan Temuan Penting
    with st.expander("Ringkasan Temuan & Keterbatasan Projek (Klik untuk melihat)", expanded=False):
        st.markdown(
            """
            **Temuan Utama:**
            1. **Kinerja Tinggi:** Ketiga model IndoBERT mencapai performa prima (F1 > 0.89) pada topik berita yang dipelajarinya.
            2. **Ketahanan Lintas Topik:** Saat diuji ke topik berita baru, skor turun tipis (sekitar 0.038 - 0.069), membuktikan representasi konteks IndoBERT cukup general.
            3. **Tahan Terhadap Variasi Sinonim:** Penggantian sinonim kata hingga 30% hanya menurunkan skor F1 rata-rata sekitar 0.012 poin.

            **Keterbatasan:**
            - Dataset terdiri atas 5.000 judul berita bahasa Indonesia dari 5 portal media berita besar nasional.
            - Evaluasi berfokus pada struktur judul teks berita online, bukan isi badan berita secara penuh.
            """
        )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP ENTRY
# ─────────────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Deteksi Clickbait Berita Indonesia - Projek Evaluasi AI",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Sidebar Navigasi Sederhana
    with st.sidebar:
        st.markdown("### Pengaturan Model")
        
        default_root = dd.find_results_root(dd.candidate_results_roots(__file__))
        all_results = _load_results(default_root) if default_root else {}
        statistics = _load_statistics(default_root) if default_root else None

        st.markdown("<label class='st-muted'>Pilih Varian Model IndoBERT</label>", unsafe_allow_html=True)
        model_options = list(all_results.keys()) if all_results else ["base", "large", "lite"]
        model = st.selectbox(
            "Pilih Varian Model IndoBERT",
            model_options,
            index=0,
            label_visibility="collapsed",
            format_func=lambda m: f"IndoBERT {m.upper()}",
        )
        
        st.caption(gd.MODEL_BLURBS.get(model, f"IndoBERT {model.upper()}"))

        st.divider()
        st.markdown(
            """
            <div class="st-muted" style="line-height: 1.5;">
              <strong>Projek Deteksi Clickbait</strong><br>
              Berita Berbahasa Indonesia<br>
              Tahun Pelaksanaan 2026/2027
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not all_results:
        st.error(
            "Data evaluasi projek tidak ditemukan. Pastikan folder data hasil tersedia di direktori projek."
        )
        return

    # Header Utama (Judul Skripsi Paling Atas)
    st.markdown(
        """
        <div style="margin-bottom: 1.25rem;">
          <h1 style="margin-bottom: 0.35rem; font-size: 2rem;">
            Evaluasi Ketahanan IndoBERT untuk Deteksi Clickbait Berita Indonesia Lintas Domain dan Perturbasi Semantik
          </h1>
          <p style="margin-top: 0; font-size: 1.05rem; opacity: 0.85;">
            Projek implementasi dan evaluasi kecerdasan buatan (NLP) untuk menguji keandalan model IndoBERT dalam mendeteksi judul berita <em>clickbait</em> berbahasa Indonesia secara lintas topik dan terhadap variasi substitusi sinonim kata.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2 TAB STRUKTUR
    tab_titles = [
        "Pengenalan & Profil Penulis",
        "Deteksi & Eksplorasi Projek",
    ]

    tab_intro, tab_interactive = st.tabs(tab_titles)

    with tab_intro:
        render_introduction_tab()

    with tab_interactive:
        render_interactive_and_dashboard_tab(all_results, statistics, model)


if __name__ == "__main__":
    main()
