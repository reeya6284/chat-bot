# NovaCloud FAQ Chatbot

An NLP-powered FAQ chatbot that collects product FAQs, preprocesses user queries with **NLTK** (contraction expansion, regex cleaning, tokenization, stopword filtering, and WordNet lemmatization), matches questions using **TF-IDF + Cosine Similarity** (`scikit-learn`) plus conversational intent detection, and provides both a **terminal CLI** and a **web chat UI**.

## Project Structure

- `data/faqs.json` — Curated FAQ knowledge base (22 NovaCloud FAQs across 7 categories)
- `chatbot/nlp_engine.py` — `TextPreprocessor` and `FAQChatbot` matching engine
- `cli.py` — Interactive terminal chatbot (`--debug` shows preprocessed tokens)
- `server.py` — Python HTTP server & JSON API (`/api/faqs`, `/api/chat`)
- `static/index.html` — Interactive web chat interface
- `tests/test_chatbot.py` — Automated unit and API tests

## Setup

```powershell
pip install -r requirements.txt
```

NLTK corpora (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`) are pre-bundled in `nltk_data/` (or auto-downloaded on first run if missing).

## Usage

### 1. Web Chat UI
```powershell
python server.py --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

### 2. Terminal CLI
```powershell
python cli.py
# Or inspect preprocessed tokens:
python cli.py --debug
```

### 3. Run Tests
```powershell
python -m unittest discover -s tests -v
```
