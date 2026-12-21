"""Inference engine for the Streamlit dashboard (tab 5, "Coba judul sendiri").

Runs on a ZeroGPU Gradio Space. It reuses the thesis code unchanged:
    model_trainer.ModelTrainer          -> classifier + predict()
    perturbation_engine.PerturbationEngine -> synonym substitution (10/20/30 %)
so results match the local dashboard. Weights are pulled from the Hub repo on demand,
one specialist in memory at a time.

API (called by the dashboard through gradio_client):
    /analyze(size, domain, text, level) -> dict
        size   : "lite" | "base" | "large"
        domain : "Education" | "Health" | "Politics" | "Sport" | "Technology"
        level  : "" (no perturbation) | "low" | "medium" | "high"
"""
import gc
import os
import sys
import threading
import time

import gradio as gr
import spaces
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from huggingface_hub import hf_hub_download  # noqa: E402
from model_trainer import ModelTrainer  # noqa: E402
from perturbation_engine import PerturbationEngine, SimilarityChecker, PERTURBATION_INTENSITIES  # noqa: E402

HF_REPO = os.environ.get("DASHBOARD_HF_REPO", "Gredss/indobert-clickbait-models")
THESAURUS = os.path.join(HERE, "data", "dict.json")
MODEL_NAMES = {
    "lite": "indobenchmark/indobert-lite-base-p1",
    "base": "indobenchmark/indobert-base-p1",
    "large": "indobenchmark/indobert-large-p1",
}
DOMAINS = ["Education", "Health", "Politics", "Sport", "Technology"]
LEVELS = ["", *PERTURBATION_INTENSITIES]  # "" = no perturbation
LABELS = ["non-clickbait", "clickbait"]

# GPU is optional. ZeroGPU only requires that a @spaces.GPU function exists; a single headline
# is cheap on CPU, and skipping the GPU avoids its daily quota and allocation failures.
# Set the Space variable USE_GPU=1 to run the classifier on the GPU (falls back to CPU on error).
USE_GPU = os.environ.get("USE_GPU", "0") == "1"

_lock = threading.Lock()
_state = {"key": None, "trainer": None, "engine": None}


def _load_trainer(size: str, domain: str):
    """Return the cached specialist, loading it (on CPU) if the selection changed."""
    key = (size, domain)
    if _state["key"] == key:
        return _state["trainer"]
    _state.update(key=None, trainer=None)
    gc.collect()
    path = hf_hub_download(HF_REPO, f"{size}/{domain}/best_model.pt")
    trainer = ModelTrainer(model_name=MODEL_NAMES[size], device="cpu")
    trainer.load_checkpoint(path)
    _state.update(key=key, trainer=trainer)
    return trainer


def _load_engine() -> PerturbationEngine:
    """Perturbation engine; its similarity encoder stays on CPU so GPU quota is only used for the classifier."""
    return PerturbationEngine(
        thesaurus_path=THESAURUS,
        similarity_checker=SimilarityChecker(device="cpu", batch_size=32),
    )


# Built once at start-up, before the first @spaces.GPU call. Creating it lazily inside a
# request made later GPU workers fail with "No CUDA GPUs are available" (seen in testing).
_state["engine"] = _load_engine()


def _move(trainer: ModelTrainer, device: str) -> None:
    """Move the loaded classifier. ModelTrainer.predict() reads .device and ._on_cuda, so keep them in sync."""
    trainer.model.to(device)
    trainer.device = torch.device(device)
    trainer._on_cuda = device.startswith("cuda")


def _classify(trainer: ModelTrainer, text: str) -> dict:
    preds, probs = trainer.predict([text])
    label = int(preds[0])
    return {
        "label": LABELS[label],
        "label_id": label,
        "confidence": float(probs[0][label]),
        "probs": [float(probs[0][0]), float(probs[0][1])],  # [non-clickbait, clickbait]
    }


@spaces.GPU(duration=60)
def _predict_on_gpu(texts: list) -> list:
    """Only the classifier forward pass needs the GPU.

    Takes plain strings only (ZeroGPU may serialise arguments); the loaded
    specialist is read from module state.
    """
    trainer = _state["trainer"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _move(trainer, device)
    try:
        return [_classify(trainer, t) for t in texts]
    finally:
        _move(trainer, "cpu")


def analyze(size: str, domain: str, text: str, level: str = ""):
    if size not in MODEL_NAMES:
        raise gr.Error(f"size harus salah satu dari {list(MODEL_NAMES)}")
    if domain not in DOMAINS:
        raise gr.Error(f"domain harus salah satu dari {DOMAINS}")
    level = (level or "").strip().lower()
    if level not in LEVELS:
        raise gr.Error(f"level harus salah satu dari {LEVELS}")
    text = (text or "").strip()
    if not text:
        raise gr.Error("Judul kosong.")

    t0 = time.time()
    with _lock:
        trainer = _load_trainer(size, domain)
        out = {"size": size, "domain": domain, "perturbation_level": level or None}

        texts = [text]
        meta = None
        if level:
            meta = _state["engine"].apply_perturbation_with_metadata(text, level)
            
            print({
                "level": level,
                "target_words": meta.get("target_words"),
                "eligible_words": meta.get("eligible_words"),
                "actual_target_words": meta.get("actual_target_words"),
                "words_changed": meta.get("words_changed"),
                "perturbation_success": meta.get("perturbation_success"),
                "engine_text": meta.get("perturbed_text"),
            }, flush=True)

            perturbation_success = bool(meta["perturbation_success"])
            texts.append(
                meta["perturbed_text"] if perturbation_success else text
            )

        results = None
        if USE_GPU:
            try:
                results = _predict_on_gpu(texts)
            except Exception as exc:  # GPU unavailable or quota exceeded: fall back to CPU
                print(f"GPU inference failed ({type(exc).__name__}); using CPU", flush=True)
        if results is None:
            results = [_classify(trainer, t) for t in texts]

    print({
        "API_LEVEL": level,
        "API_SUCCESS": meta["perturbation_success"] if meta else None,
        "API_PERTURBED_TEXT": (
            meta["perturbed_text"] if meta else None
        ),
        "API_RETURN_TEXT": (
            meta["perturbed_text"]
            if meta and meta["perturbation_success"]
            else text
        ),
    }, flush=True)

    out["original"] = {"text": text, **results[0]}
    if meta is not None:
        perturbation_success = bool(meta["perturbation_success"])

        out["perturbed"] = {
            "text": meta["perturbed_text"] if perturbation_success else text,
            **results[1],
            "perturbation_success": perturbation_success,
            "feasibility_reason": str(meta.get("feasibility_reason", "")),
            "words_changed": int(meta["words_changed"]),
            "total_words": int(meta["total_words"]),
            "replacements": [
                {
                    "original": str(r["original"]),
                    "replacement": str(r["replacement"]),
                    "word_cosine_similarity": float(r["word_cosine_similarity"]),
                }
                for r in meta.get("replacements", [])
            ],
        }
    out["seconds"] = round(time.time() - t0, 2)
    return out


demo = gr.Interface(
    fn=analyze,
    inputs=[
        gr.Dropdown(list(MODEL_NAMES), value="lite", label="Ukuran model"),
        gr.Dropdown(DOMAINS, value="Health", label="Spesialis domain"),
        gr.Textbox(value="Bikin Kaget! Ini Rahasia Hidup Sehat yang Jarang Diketahui", label="Judul"),
        gr.Dropdown(LEVELS, value="", label="Level penggantian kata (kosong = tidak diganti)"),
    ],
    outputs=gr.JSON(label="Hasil"),
    api_name="analyze",
    title="IndoBERT Clickbait: mesin inferensi",
    description="Dipakai oleh dasbor Streamlit tesis. Bobot dimuat dari Gredss/indobert-clickbait-models.",
)

if __name__ == "__main__":
    demo.launch()
