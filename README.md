# RAG Invoice Chatbot

An interactive chatbot that answers questions about invoice PDFs using Retrieval-Augmented Generation (RAG). Built with LangChain, OpenAI, FAISS, and pdfplumber.

---

## Overview

RAG Invoice Chatbot extracts text, tables, and metadata from invoice PDFs, then lets you ask natural-language questions like *"What is the invoice total?"* or *"How many chairs were ordered?"* and get accurate, context-grounded answers.

Unlike naive PDF-to-text approaches, this chatbot uses a **3-strategy table extraction** pipeline to ensure structured line-item data (quantities, rates, amounts) is preserved as clean Markdown — giving the LLM the best possible context for precise answers.

---

## How It Works

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  LOAD    │───▶│  SPLIT   │───▶│  EMBED   │───▶│  STORE   │───▶│  QUERY   │
│  PDF     │    │  Chunks  │    │  Vectors │    │  FAISS   │    │  + LLM   │
└──────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘
```

1. **Load** — Read the PDF and extract plain text, tables, and invoice metadata separately using pdfplumber and regex parsing.
2. **Split** — Break the combined content into smaller chunks (1000 chars) with section-aware separators that keep tables intact.
3. **Embed** — Convert each chunk into a numerical vector using OpenAI embeddings.
4. **Store** — Save vectors in a local FAISS index for fast similarity search.
5. **Query** — When you ask a question, the system retrieves the top-4 most relevant chunks and sends them with your question to GPT for a grounded answer.

---

## Key Features

- **3-Strategy Table Extraction** — Tries ruled-line detection, text-alignment detection, and regex fallback to capture table data from any invoice layout.
- **Invoice Metadata Parsing** — Automatically extracts invoice number, date, bill/ship addresses, subtotal, discount, shipping, and balance due via regex.
- **Structured Markdown Tables** — Tables are formatted as Markdown so the LLM can reason about rows, columns, and individual line items accurately.
- **Modern LCEL Chains** — Uses LangChain Expression Language (pipe-based composition) instead of the deprecated `RetrievalQA` API.
- **Debug Mode** — Toggle source-chunk visibility during chat to see exactly which document fragments informed each answer.
- **Verbose Extraction Logs** — Prints everything extracted (metadata, tables, plain text, chunks) so you can verify what the system sees.

---

## Project Structure

```
my_project/
├── .env                        # Your OpenAI API key (not committed to git)
├── rag_invoice_chatbot.py      # Main application script
├── requirements.txt            # Python dependencies
├── invoice.pdf                 # The invoice PDF to query
└── README.md                   # This file
```

---

## Prerequisites

- **Python 3.10+** (tested up to 3.14)
- An **OpenAI API key** with access to `gpt-3.5-turbo`

---

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-username/rag-invoice-chatbot.git
   cd rag-invoice-chatbot
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   The project requires:

   | Package | Purpose |
   |---|---|
   | `langchain-core` | Documents, prompts, runnables, output parsers |
   | `langchain-openai` | ChatOpenAI and OpenAI embeddings |
   | `langchain-community` | FAISS vector store integration |
   | `langchain-text-splitters` | Recursive text splitting |
   | `faiss-cpu` | Local vector similarity search |
   | `pdfplumber` | PDF text and table extraction |
   | `python-dotenv` | Load environment variables from `.env` |

3. **Set up your API key**

   Create a `.env` file in the project root:

   ```
   OPENAI_API_KEY=sk-proj-your-key-here
   ```

   > No quotes, no spaces around `=`.

   Alternatively, export it directly:

   ```bash
   # Linux / macOS
   export OPENAI_API_KEY="sk-proj-your-key-here"

   # Windows
   set OPENAI_API_KEY=sk-proj-your-key-here
   ```

4. **Add your invoice PDF**

   Place your invoice file as `invoice.pdf` in the project root (or update the `PDF_PATH` variable in the script).

---

## Usage

```bash
python rag_invoice_chatbot.py
```

The script will:
1. Load and parse the invoice PDF (printing all extracted data)
2. Build the FAISS vector store
3. Start an interactive chat session

### Chat Commands

| Command | Action |
|---|---|
| *any question* | Ask about the invoice and get an AI-powered answer |
| `debug` | Toggle display of retrieved source chunks |
| `quit` / `exit` / `q` | End the session |

### Example Questions

```
You: What is the invoice number?
You: Who is this invoice billed to?
You: How many items are on the invoice?
You: What is the shipping cost?
You: What is the total amount due?
You: List all line items with their quantities and prices.
```

---

## Configuration

These constants at the top of `rag_invoice_chatbot.py` can be adjusted:

| Variable | Default | Description |
|---|---|---|
| `PDF_PATH` | `"invoice.pdf"` | Path to the invoice PDF file |
| `LLM_MODEL` | `"gpt-3.5-turbo"` | OpenAI model to use |
| `LLM_TEMPERATURE` | `0` | Response randomness (0 = deterministic) |
| `CHUNK_SIZE` | `1000` | Characters per text chunk |
| `CHUNK_OVERLAP` | `100` | Overlap between adjacent chunks |

---

## Architecture

```
User Question
      │
      ▼
┌─────────────┐     ┌────────────────────┐
│  Retriever  │────▶│  FAISS Vector Store │
│  (top-k=4)  │     │  (OpenAI Embeddings)│
└─────┬───────┘     └────────────────────┘
      │ relevant chunks
      ▼
┌─────────────┐
│   Prompt    │  ← Invoice-aware template with labeled sections
│  Template   │    (METADATA / LINE ITEMS TABLE / FULL TEXT)
└─────┬───────┘
      │
      ▼
┌─────────────┐
│  ChatOpenAI │  → GPT-3.5-turbo (temperature=0)
└─────┬───────┘
      │
      ▼
┌─────────────┐
│ StrOutput   │  → Plain text answer
│   Parser    │
└─────────────┘
```

The LCEL chain composes these steps using LangChain's pipe (`|`) operator:

```python
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
```

---

## Troubleshooting

**`OPENAI_API_KEY not found`** — Make sure your `.env` file is in the same directory as the script, or set the environment variable directly.

**Tables not extracted correctly** — The 3-strategy approach handles most invoice layouts, but heavily stylized or image-based invoices may need OCR preprocessing. Check the verbose extraction logs to see what was captured.

**Chunks splitting tables mid-row** — Increase `CHUNK_SIZE` to give tables more room. The default (1000) works well for typical single-page invoices.

---

## License

This project is provided as-is for educational purposes.

