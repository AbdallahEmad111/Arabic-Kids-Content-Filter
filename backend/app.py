import json
import os
import time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
from typing import List, Optional
import joblib
import numpy as np
import tensorflow as tf
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from tensorflow.keras.layers import TextVectorization

# استدعاء دوال المعالجة والتفسير من nlp_utils.py (Sections 1, 2, 3, 6)
from nlp_utils import preprocess_arabic_text, explain_tokens

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="Arabic Kids Content Filter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================================================================================
# 1. تحميل النماذج المتدربة (Section 4 ML + Section 5 RNNs + Section 6 Attention)
# ==================================================================================
bow_vectorizer = joblib.load(MODELS_DIR / "bow_vectorizer.pkl")
nb_model = joblib.load(MODELS_DIR / "naive_bayes.pkl")
label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
classes = label_encoder.classes_.tolist()

with open(MODELS_DIR / "seq_vocab.json", "r", encoding="utf-8") as f:
    vocab_data = json.load(f)

seq_vectorizer = TextVectorization(
    max_tokens=vocab_data["max_tokens"],
    output_mode="int",
    output_sequence_length=vocab_data["sequence_length"],
    vocabulary=vocab_data["vocab"]
)

models_map = {
    "GRU_Attention": tf.keras.models.load_model(MODELS_DIR / "gru_attention_model.keras"),
    "GRU": tf.keras.models.load_model(MODELS_DIR / "gru_model.keras"),
    "LSTM": tf.keras.models.load_model(MODELS_DIR / "lstm_model.keras"),
    "SimpleRNN": tf.keras.models.load_model(MODELS_DIR / "simplernn_model.keras"),
}

with open(MODELS_DIR / "metrics.json", "r", encoding="utf-8") as f:
    training_metrics = json.load(f)


class PredictRequest(BaseModel):
    text: str
    age_group: str = "4-7"
    selected_model: str = "GRU_Attention"
    custom_blocked_words: Optional[List[str]] = []


# ==================================================================================
# 2. طبقة السياسات ومعايرة الفئة العمرية (Post-Processing & Age Policy)
# ==================================================================================
def calibrate_and_apply_age(
    raw_probs: dict,
    age_group: str,
    has_custom_block: bool,
    explained_tokens: list,
    has_negation: bool,
    oov_ratio: float
):
    if has_custom_block:
        return (
            "Unsafe",
            {"Safe": 0.0, "Supervision": 0.0, "Unsafe": 1.0},
            "تم الحجب الفوري بناءً على قائمة الكلمات المحظورة في الرقابة الأبوية.",
            True
        )

    p_safe = float(raw_probs.get("Safe", 0.0))
    p_sup = float(raw_probs.get("Supervision", 0.0))
    p_unsafe = float(raw_probs.get("Unsafe", 0.0))

    has_unsafe_word = any(t["role"] == "unsafe" for t in explained_tokens)
    has_sup_word = any(t["role"] == "supervision" for t in explained_tokens)

    # معالجة الكلمات الجديدة تماما على القاموس (OOV) حتى لا تُتهم بالباطل أنها Unsafe
    if oov_ratio >= 0.75 and not has_unsafe_word and not has_sup_word:
        p_safe = max(p_safe, 0.78)
        p_sup = min(p_sup, 0.18)
        p_unsafe = min(p_unsafe, 0.04)

    # تطبيق معامل الحساسية حسب الفئة العمرية للطفل
    if age_group == "4-7":
        p_safe *= 0.72
        p_sup *= 1.35
        p_unsafe *= 1.45 if not has_negation else 0.85
    elif age_group == "8-11":
        p_safe *= 1.0
        p_sup *= 1.0
        p_unsafe *= 1.0
    elif age_group == "12-15":
        p_safe *= 1.35
        p_sup *= 0.65
        p_unsafe *= 0.80

    total = p_safe + p_sup + p_unsafe
    if total <= 0:
        adj_probs = {"Safe": 1.0, "Supervision": 0.0, "Unsafe": 0.0}
    else:
        adj_probs = {
            "Safe": round(p_safe / total, 4),
            "Supervision": round(p_sup / total, 4),
            "Unsafe": round(p_unsafe / total, 4),
        }

    raw_label = max(raw_probs, key=raw_probs.get)
    final_label = max(adj_probs, key=adj_probs.get)
    adjusted = (final_label != raw_label)

    reasons = {
        "Safe": f"محتوى آمن ومناسب للفئة العمرية ({age_group} سنوات).",
        "Supervision": f"محتوى يتضمن تشويقًا أو مغامرات؛ يُنصح بإشراف الوالدين لعمر ({age_group} سنوات).",
        "Unsafe": f"محتوى غير آمن يتضمن عنفًا أو تنمرًا أو ألفاظًا ضارة لعمر ({age_group} سنوات)."
    }
    return final_label, adj_probs, reasons[final_label], adjusted


# ==================================================================================
# 3. نقاط الاتصال مع الواجهة (API Endpoints)
# ==================================================================================
@app.get("/api/metrics")
def get_metrics():
    return training_metrics


@app.post("/api/predict")
def predict_content(req: PredictRequest):
    start_time = time.perf_counter()

    # [Section 1 & 2]: تنظيف النص العربي
    clean_text = preprocess_arabic_text(req.text)
    if not clean_text:
        return {"error": "الرجاء إدخال نص عربي صالح للفحص."}

    # [Section 2 & 6]: تحليل الكلمات وتفسير الأوزان
    explained, has_negation = explain_tokens(clean_text, req.custom_blocked_words)
    has_custom_block = any(item["role"] == "custom_blocked" for item in explained)

    # [Section 4]: تمثيل Bag of Words
    bow_vec = bow_vectorizer.transform([clean_text])
    bow_array = bow_vec.toarray()[0]
    bow_features = bow_vectorizer.get_feature_names_out()
    bow_counts = [
        {"word": str(bow_features[i]), "count": int(bow_array[i])}
        for i in bow_array.nonzero()[0]
    ]

    # [Section 5]: تمثيل Sequence IDs
    seq_ids = seq_vectorizer(np.array([clean_text])).numpy()[0].tolist()
    non_zero_ids = [x for x in seq_ids if x != 0]
    unk_count = sum(1 for x in non_zero_ids if x == 1)
    oov_ratio = (unk_count / len(non_zero_ids)) if non_zero_ids else 1.0

    # حساب الاحتمالات الخام لكل نموذج من النماذج الخمسة
    raw_by_model = {}

    nb_probs = nb_model.predict_proba(bow_vec)[0]
    raw_by_model["NaiveBayes"] = {classes[i]: float(nb_probs[i]) for i in range(len(classes))}

    seq_input = np.array([seq_ids])
    for m_name, m_obj in models_map.items():
        probs = m_obj.predict(seq_input, verbose=0)[0]
        raw_by_model[m_name] = {classes[i]: float(probs[i]) for i in range(len(classes))}

    by_age = {}
    for ag in ["4-7", "8-11", "12-15"]:
        age_models = {}
        for m_name, r_probs in raw_by_model.items():
            final_lbl, adj_probs, reason, adjusted = calibrate_and_apply_age(
                r_probs, ag, has_custom_block, explained, has_negation, oov_ratio
            )
            age_models[m_name] = {
                "label": final_lbl,
                "raw_label": max(r_probs, key=r_probs.get),
                "confidence": round(max(adj_probs.values()) * 100, 1),
                "probabilities": adj_probs,
                "reason": reason,
                "policy_adjusted": adjusted
            }
        by_age[ag] = age_models

    current_age_models = by_age.get(req.age_group, by_age["4-7"])
    chosen = current_age_models.get(req.selected_model, current_age_models["GRU_Attention"])
    latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

    return {
        "original_text": req.text,
        "clean_text": clean_text,
        "age_group": req.age_group,
        "selected_model": req.selected_model,
        "final_label": chosen["label"],
        "confidence": chosen["confidence"],
        "probabilities": chosen["probabilities"],
        "reason": chosen["reason"],
        "policy_adjusted": chosen["policy_adjusted"],
        "has_negation": has_negation,
        "has_custom_block": has_custom_block,
        "explained_tokens": explained,
        "bow_counts": bow_counts,
        "sequence_ids": seq_ids,
        "all_models": current_age_models,
        "by_age": by_age,
        "latency_ms": latency_ms
    }


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_frontend():
    return FileResponse(str(FRONTEND_DIR / "index.html"))