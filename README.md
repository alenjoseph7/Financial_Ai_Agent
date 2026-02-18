# Financial AI Agent

A RAG-powered financial document assistant that loads SEC filings (10-K, 10-Q), chunks them, stores them in a vector database (ChromaDB), and answers questions via a LangChain agent with retrieval, summarization, and calculation tools.

## Features

- **Document ingestion**: Load PDF financial documents (10-K, 10-Q) from SEC EDGAR
- **Chunking**: Recursive character splitting (800 tokens, 200 overlap) with metadata (source, page, company)
- **Vector store**: ChromaDB with local embeddings (sentence-transformers/all-MiniLM-L6-v2)
- **RAG**: Retrieve relevant chunks for natural language queries (e.g., "What was Apple's revenue in 2024?")
- **Agent tools**: Retrieval, summarization, financial calculator, guardrails (PII filter, validation)

## Project structure

```
financial-ai-agent/
├── README.md
├── requirements.txt
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── data/
│   ├── raw/                   # Raw PDF financial documents
│   └── processed/              # Chunked text ready for embedding
├── src/
│   ├── config.py
│   ├── document_loader.py
│   ├── vector_store.py
│   ├── tools/
│   │   ├── retrieval_tool.py
│   │   ├── summarizer_tool.py
│   │   ├── calculator_tool.py
│   │   └── guardrails.py
│   ├── agent.py
│   └── prompts.py
├── app.py                     # Streamlit UI
└── tests/
    ├── test_retrieval.py
    ├── test_agent.py
    └── test_guardrails.py
```

## Setup

### 1. Clone and enter project

```bash
cd Financial_Ai_Agent
```

### 2. Virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Environment variables

Copy the example env and add your keys (never commit `.env`):

```bash
copy .env.example .env
```

Edit `.env` and set:

- `GROQ_API_KEY` – from [Groq Console](https://console.groq.com/)

### 5. Sample documents (SEC EDGAR)

1. Go to [SEC EDGAR Company Search](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany)
2. Search for a company (e.g., Apple, Tesla, JPMorgan)
3. Open "Filings" and download 3–5 **10-K** or **10-Q** filings as PDFs
4. Save PDFs in `data/raw/`

### 6. Load and index documents

```bash
python -c "
from src.document_loader import load_and_chunk_documents
from src.vector_store import VectorStore

chunks = load_and_chunk_documents()
store = VectorStore()
store.index_chunks(chunks)
print('Indexed', len(chunks), 'chunks.')
"
```

### 7. Run the app

```bash
streamlit run app.py
```

## Demo

- **Query**: "What was Apple's revenue in 2024?"
- The agent uses the retrieval tool over ChromaDB, then can summarize or compute as needed.

*(Add screenshots here after running the app.)*

## Docker (optional)

```bash
docker-compose up --build
```

## Tests

```bash
pytest tests/ -v
```

## License

MIT
