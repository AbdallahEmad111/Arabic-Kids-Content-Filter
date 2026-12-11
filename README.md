# 🛡️ Arabic Kids Content Filter | فلتر محتوى الأطفال الذكي

An end-to-end **Arabic Natural Language Processing (NLP)** and **Deep Learning** parental control system that classifies Arabic titles, stories, and comments into three safety levels (**Safe**, **Supervision**, **Unsafe**) with age-group sensitivity calibration (`4–7`, `8–11`, `12–15`) and explainable token highlighting.

---

## 🎯 Project Idea & Architecture

Children on digital platforms are exposed to diverse Arabic content ranging from educational videos to mild adventure/suspense and harmful violence or cyberbullying. This system combines **Deep Learning sequence models**, **Self-Attention**, and **Rule-Based Arabic NLP Guardrails** to:
1. Clean and normalize raw Arabic text (`backend/nlp_utils.py`).
2. Compare **5 trained models** in real time (`GRU + Attention`, `GRU`, `LSTM`, `SimpleRNN`, and `Multinomial Naive Bayes`).
3. Highlight influential words (**Safe**, **Negation/Context**, **Supervision**, **Unsafe**) so parents understand *why* a decision was made.
4. Dynamically adjust classification thresholds based on the child's age group and custom parental blocklists.

---

## 📚 Coursework Mapping (Sections 1 – 6)

| Course Section | Topic | Implementation in Repository |
| :--- | :--- | :--- |
| **Section 1 & 2** | Text Cleaning, Normalization & Tokenization | `backend/nlp_utils.py` (`preprocess_arabic_text` — removes diacritics/tatweel, normalizes `أ/إ/آ → ا`, `ى → ي`, `ؤ/ئ → ء`, removes punctuation, and tokenizes words). |
| **Section 3** | Semantic Lexicon & Negation Handling | `backend/nlp_utils.py` (`LEXICON` & `explain_tokens` — classifies tokens into `safe`, `negation`, `supervision`, `unsafe` to protect awareness/educational sentences). |
| **Section 4** | Bag of Words & Classical ML | `backend/train.py` (`CountVectorizer` + `MultinomialNB` baseline model). |
| **Section 5** | Word Embeddings & RNN Architectures | `backend/train.py` (`TextVectorization(max_tokens=4000, sequence_length=40)` + `Embedding(32, mask_zero=True)` + `SimpleRNN`, `LSTM`, `GRU`). |
| **Section 6** | Self-Attention Mechanism | `backend/train.py` (`GRU(32, return_sequences=True)` + Keras `Attention()` + `GlobalAveragePooling1D` in `gru_attention_model.keras`). |

---

## 📁 Project Structure

```text
Arabic-Kids-Content-Filter/
├── backend/
│   ├── nlp_utils.py              # Preprocessing module, Arabic normalization, & Lexicon explainability
│   ├── train.py                  # Training & evaluation pipeline for all 5 models (Sections 1–6)
│   └── app.py                    # FastAPI server, age-group calibration, & REST API endpoints
├── data/
│   ├── build_dataset.py          # Seed curation & template-based Arabic dataset generator
│   └── kids_content_dataset.csv  # Balanced 860-sample Arabic dataset (Safe / Supervision / Unsafe)
├── frontend/
│   └── index.html                # Interactive RTL Arabic web lab, model comparison, & parental controls
├── models/                       # Saved trained models (.keras, .pkl), vocabulary, & metrics.json
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes venv/ and __pycache__/
└── README.md                     # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the Repository & Create a Virtual Environment
```bash
git clone https://github.com/AbdallahEmad111/Arabic-Kids-Content-Filter
cd Arabic-Kids-Content-Filter

python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Regenerate Dataset & Retrain Models
Pre-trained models are already saved inside `models/`. If you wish to rebuild the dataset or retrain from scratch:
```bash
python data/build_dataset.py
python backend/train.py
```

### 4. Start the FastAPI Server & Open the Web Interface
```bash
uvicorn backend.app:app --reload
```
Open your browser and go to: **`[http://127.0.0.1:8000](http://127.0.0.1:8000)`**