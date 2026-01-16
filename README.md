# Financial PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) conversational agent that answers questions from financial reports (PDFs) with **page-level citations** and strict grounding.

Built for accuracy — refuses to hallucinate and says "Not found in the document." when information isn't present.

Passes all required acceptance tests on Adani Enterprises Q2 FY26 Earnings Presentation.

## Features

- PDF ingestion with page-preserving text extraction
- Chunking with metadata (page number + chunk ID)
- Local vector search using FAISS + HuggingFace embeddings (no paid API needed for retrieval)
- Gemini 1.5 Flash for answer generation (free tier compatible)
- Multi-turn conversation support
- Shows retrieved chunks with scores and citations `[p13:c2]`
- Strict grounding: only answers from document context
- Clean refusal: "Not found in the document."

## Quick Start

```bash
# 1. Clone repo
git clone https://github.com/yourusername/FINANCIAL-PDF-CHATBOT.git
cd FINANCIAL-PDF-CHATBOT

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Gemini API key
cp .env.example .env
# Edit .env and add: GEMINI_API_KEY=your_actual_key_here

# 5. Run the chatbot
python main.py
