import json
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras import Sequential, Model
from tensorflow.keras.layers import (
    Input, Embedding, SimpleRNN, LSTM, GRU, Dense, Dropout,
    TextVectorization, Attention, GlobalAveragePooling1D
)

# استدعاء وحدة المعالجة المسبقة (Preprocessing Module)
from nlp_utils import preprocess_arabic_text

# تثبيت العشوائية لضمان ثبات النتائج عند إعادة التشغيل
np.random.seed(42)
tf.random.set_seed(42)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "kids_content_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MAX_TOKENS = 4000
SEQUENCE_LENGTH = 40
EMBEDDING_DIM = 32


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset Not Found At {DATA_PATH}. Run data/build_dataset.py first!")

    # ==================================================================================================
    # [SECTION 1 & SECTION 2]: Dataset Loading, Text Cleaning & Splitting
    # الهدف: قراءة البيانات العربية وتنظيفها وتحويل الفئات لأرقام وتقسيمها 80% تدريب و 20% اختبار
    # ==================================================================================================
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    df = df.dropna(subset=["Text", "topic"]).copy()

    # تطبيق دالة التنظيف من ملف nlp_utils.py
    df["clean_text"] = df["Text"].apply(preprocess_arabic_text)
    df = df[df["clean_text"] != ""]

    X = df["clean_text"]
    y = df["topic"]

    # تحويل أسماء الفئات النصية (Safe, Supervision, Unsafe) إلى أرقام (0, 1, 2)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = label_encoder.classes_.tolist()
    num_classes = len(class_names)

    # تقسيم متوازن (Stratified Split) لضمان نفس نسبة الفئات في التدريب والاختبار
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=42, stratify=y_encoded
    )

    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")
    print("Classes:", dict(enumerate(class_names)))
    # ==================================================================================================
    # END OF [SECTION 1 & SECTION 2]
    # ==================================================================================================

    # ==================================================================================================
    # [SECTION 4]: Feature Extraction (Bag of Words) & Classical ML (Naive Bayes)
    # الهدف: تمثيل النص بعدّ تكرار الكلمات (CountVectorizer) وتدريب نموذج إحصائي للمقارنة
    # ==================================================================================================
    bow_vectorizer = CountVectorizer()
    X_train_bow = bow_vectorizer.fit_transform(X_train)
    X_test_bow = bow_vectorizer.transform(X_test)

    nb_model = MultinomialNB()
    nb_model.fit(X_train_bow, y_train)
    nb_preds = nb_model.predict(X_test_bow)
    nb_acc = float(accuracy_score(y_test, nb_preds))

    joblib.dump(bow_vectorizer, MODELS_DIR / "bow_vectorizer.pkl")
    joblib.dump(nb_model, MODELS_DIR / "naive_bayes.pkl")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")
    # ==================================================================================================
    # END OF [SECTION 4]
    # ==================================================================================================

    # ==================================================================================================
    # [SECTION 5]: Sequence Vectorization, Word Embeddings & RNN Architectures
    # الهدف: الحفاظ على ترتيب الكلمات (Sequence) واستخدام Embedding + (SimpleRNN, LSTM, GRU)
    # ==================================================================================================
    seq_vectorizer = TextVectorization(
        max_tokens=MAX_TOKENS,
        output_mode="int",
        output_sequence_length=SEQUENCE_LENGTH
    )
    seq_vectorizer.adapt(X_train.to_numpy())

    vocab = seq_vectorizer.get_vocabulary()
    vocab_size = len(vocab)

    with open(MODELS_DIR / "seq_vocab.json", "w", encoding="utf-8") as f:
        json.dump({
            "vocab": vocab,
            "max_tokens": MAX_TOKENS,
            "sequence_length": SEQUENCE_LENGTH
        }, f, ensure_ascii=False, indent=2)

    X_train_seq = seq_vectorizer(X_train.to_numpy()).numpy()
    X_test_seq = seq_vectorizer(X_test.to_numpy()).numpy()

    def build_and_train_rnn(layer_type: str):
        if layer_type == "SimpleRNN":
            rec_layer = SimpleRNN(32)
        elif layer_type == "LSTM":
            rec_layer = LSTM(32)
        elif layer_type == "GRU":
            rec_layer = GRU(32)
        else:
            raise ValueError("Unknown layer type")

        model = Sequential([
            Input(shape=(SEQUENCE_LENGTH,)),
            Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, mask_zero=True),
            rec_layer,
            Dropout(0.2),
            Dense(num_classes, activation="softmax")
        ])
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        history = model.fit(
            X_train_seq, y_train,
            epochs=18,
            batch_size=16,
            validation_split=0.20,
            verbose=0
        )
        probs = model.predict(X_test_seq, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_test, preds))
        model.save(MODELS_DIR / f"{layer_type.lower()}_model.keras")
        return acc, preds, history.history

    print("\nTraining [Section 5] Deep Learning Models (SimpleRNN, LSTM, GRU)...")
    rnn_acc, rnn_preds, _ = build_and_train_rnn("SimpleRNN")
    lstm_acc, lstm_preds, _ = build_and_train_rnn("LSTM")
    gru_acc, gru_preds, _ = build_and_train_rnn("GRU")
    # ==================================================================================================
    # END OF [SECTION 5]
    # ==================================================================================================

    # ==================================================================================================
    # [SECTION 6]: Self-Attention Mechanism (GRU + Scaled Dot-Product Attention)
    # الهدف: إضافة طبقة Attention تجعل الشبكة تركز على الكلمات الأهم في الجملة (مثل أدوات النفي)
    # ==================================================================================================
    def build_and_train_gru_attention():
        inputs = Input(shape=(SEQUENCE_LENGTH,))
        emb = Embedding(input_dim=vocab_size, output_dim=EMBEDDING_DIM, mask_zero=True)(inputs)

        # return_sequences=True لإخراج تمثيل لكل كلمة في الجملة وليس الكلمة الأخيرة فقط
        gru_seq = GRU(32, return_sequences=True)(emb)

        # Self-Attention: كل كلمة (Query) تحسب مدى ارتباطها بباقي كلمات الجملة (Keys & Values)
        attn_out = Attention()([gru_seq, gru_seq])

        # تجميع مخرجات الانتباه في متجه سياق واحد (Context Vector)
        context_vec = GlobalAveragePooling1D()(attn_out)
        drop = Dropout(0.2)(context_vec)
        outputs = Dense(num_classes, activation="softmax")(drop)

        attn_model = Model(inputs=inputs, outputs=outputs)
        attn_model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        history = attn_model.fit(
            X_train_seq, y_train,
            epochs=18,
            batch_size=16,
            validation_split=0.20,
            verbose=0
        )
        probs = attn_model.predict(X_test_seq, verbose=0)
        preds = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_test, preds))
        attn_model.save(MODELS_DIR / "gru_attention_model.keras")
        return acc, preds, history.history

    print("Training [Section 6] GRU + Self-Attention model...")
    attn_acc, attn_preds, attn_hist = build_and_train_gru_attention()
    # ==================================================================================================
    # END OF [SECTION 6]
    # ==================================================================================================

    # ==================================================================================================
    # [EVALUATION & REPORTING]: Classification Report & Confusion Matrix
    # ==================================================================================================
    main_report = classification_report(y_test, attn_preds, target_names=class_names, output_dict=True)
    main_cm = confusion_matrix(y_test, attn_preds).tolist()

    metrics_summary = {
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "vocab_size_bow": len(bow_vectorizer.get_feature_names_out()),
        "vocab_size_seq": vocab_size,
        "sequence_length": SEQUENCE_LENGTH,
        "classes": class_names,
        "accuracies": {
            "GRU_Attention": round(attn_acc * 100, 2),
            "GRU": round(gru_acc * 100, 2),
            "LSTM": round(lstm_acc * 100, 2),
            "SimpleRNN": round(rnn_acc * 100, 2),
            "NaiveBayes": round(nb_acc * 100, 2)
        },
        "gru_classification_report": main_report,
        "gru_confusion_matrix": main_cm,
        "gru_history": {
            "accuracy": [round(float(x), 4) for x in attn_hist["accuracy"]],
            "val_accuracy": [round(float(x), 4) for x in attn_hist["val_accuracy"]]
        }
    }

    with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, ensure_ascii=False, indent=2)

    print("\n=== Final Model Accuracies on Test Set ===")
    for name, score in metrics_summary["accuracies"].items():
        print(f"{name:15s}: {score:.2f}%")
    print(f"\nAll models and metrics saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()