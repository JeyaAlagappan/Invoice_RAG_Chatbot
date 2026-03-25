"""
=============================================================================
RAG (Retrieval-Augmented Generation) Chatbot for Invoice PDFs
=============================================================================

This script builds a simple chatbot that can answer questions about an
invoice PDF using:
  - LangChain v1.x → orchestration framework (LCEL — LangChain Expression Language)
  - OpenAI          → LLM (GPT) for generating answers
  - FAISS           → fast vector similarity search (our vector store)
  - pdfplumber      → to extract text AND tables from PDF files

Compatible with: Python 3.14.3, LangChain v1.x+

KEY FEATURES:
  - Extracts table data as structured Markdown (not just plain text)
  - Parses invoice metadata (number, date, totals, addresses) via regex
  - Uses modern LCEL chain (not deprecated RetrievalQA)
  - Verbose print statements show exactly what was extracted

How RAG works (in plain English):
  1. LOAD   → Read the PDF, extract text AND tables separately.
  2. FORMAT → Convert tables into structured Markdown for clarity.
  3. SPLIT  → Break the combined text into small chunks.
  4. EMBED  → Convert each chunk into a numerical vector (embedding).
  5. STORE  → Save those vectors in a FAISS vector store.
  6. QUERY  → When the user asks a question, find the most relevant chunks.
  7. ANSWER → Send those chunks + the question to the LLM for a response.

Usage:
  1. Install deps:     pip install -r requirements.txt
  2. Set your API key: export OPENAI_API_KEY="sk-..."
  3. Run:              python rag_invoice_chatbot.py
=============================================================================
"""

import os
import re
import sys

# ---------------------------------------------------------------------------
# 1. IMPORTS — using modern LangChain v1.x package structure
# ---------------------------------------------------------------------------
# In LangChain v1.x, imports moved from `langchain.*` to dedicated packages:
#   - langchain_core     → Document, PromptTemplate, Runnables, OutputParsers
#   - langchain_openai   → ChatOpenAI, OpenAIEmbeddings
#   - langchain_community → FAISS and other community integrations
#   - langchain_text_splitters → text splitting utilities
# The old `from langchain.chains import RetrievalQA` is REMOVED.
# We use LCEL (LangChain Expression Language) chains instead.

# python-dotenv — loads variables from a .env file into os.environ
# WHY THIS IS NEEDED:
#   Python's os.getenv() only reads SYSTEM environment variables (set via
#   'export' in terminal). A .env file is just a text file sitting in your
#   project folder — Python CANNOT read it on its own.
#   load_dotenv() reads your .env file and injects the key-value pairs
#   into os.environ, so os.getenv("OPENAI_API_KEY") can find them.
from dotenv import load_dotenv

# pdfplumber — extracts BOTH text and tables from PDFs
import pdfplumber

# Document object — wraps text + metadata into a standard format
from langchain_core.documents import Document

# Prompt template — structures how we send context + question to the LLM
from langchain_core.prompts import PromptTemplate

# Runnables — building blocks for LCEL chains (the modern way to build chains)
from langchain_core.runnables import RunnablePassthrough

# Output parser — converts LLM response into a plain string
from langchain_core.output_parsers import StrOutputParser

# Text splitter — breaks large documents into smaller chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# OpenAI embeddings (text → vectors) and chat model (question → answer)
from langchain_openai import OpenAIEmbeddings, ChatOpenAI

# FAISS vector store — stores and searches embeddings locally
from langchain_community.vectorstores import FAISS


# ---------------------------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------------------------

PDF_PATH = "invoice.pdf"          # Path to the invoice PDF
LLM_MODEL = "gpt-3.5-turbo"      # OpenAI model to use
LLM_TEMPERATURE = 0              # 0 = deterministic, 1 = creative
CHUNK_SIZE = 1000                 # Characters per chunk (larger to keep tables intact)
CHUNK_OVERLAP = 100               # Overlap between chunks


# ---------------------------------------------------------------------------
# 3. CHECK API KEY
# ---------------------------------------------------------------------------

def check_api_key():
    """
    Load the .env file and verify that OPENAI_API_KEY is available.

    HOW IT WORKS:
      1. load_dotenv() searches for a file named '.env' in the SAME FOLDER
         as this script (rag_invoice_chatbot.py).
      2. It reads each line (e.g., OPENAI_API_KEY=sk-abc123...) and injects
         it into os.environ.
      3. Now os.getenv("OPENAI_API_KEY") can find the key.

    YOUR PROJECT FOLDER SHOULD LOOK LIKE THIS:
      my_project/
      ├── .env                        ← your API key lives here
      ├── rag_invoice_chatbot.py      ← this script
      ├── requirements.txt
      └── invoice.pdf

    YOUR .env FILE SHOULD CONTAIN (no quotes, no spaces around '='):
      OPENAI_API_KEY=sk-proj-abc123your-key-here
    """
    # --- Step 1: Load the .env file from the same directory as this script ---
    # load_dotenv() looks for '.env' in the current working directory by default.
    # override=False means: if the key is already set in the system environment,
    # keep the system value (system env takes priority over .env file).
    dotenv_loaded = load_dotenv(override=False)

    if dotenv_loaded:
        print("   ✅ Loaded .env file successfully")
    else:
        print("   ⚠️  No .env file found (will check system environment variables)")

    # --- Step 2: Now try to read the API key ---
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        print()
        print("=" * 60)
        print("  ERROR: OPENAI_API_KEY not found!")
        print()
        print("  Option 1 — Create a .env file (RECOMMENDED):")
        print("    1. Create a file named '.env' in the SAME folder")
        print("       as this script (rag_invoice_chatbot.py)")
        print("    2. Add this line to the .env file:")
        print("       OPENAI_API_KEY=sk-your-key-here")
        print("    3. Make sure there are NO quotes and NO spaces")
        print()
        print("  Option 2 — Set system environment variable:")
        print("    Linux/Mac:  export OPENAI_API_KEY='sk-...'")
        print("    Windows:    set OPENAI_API_KEY=sk-...")
        print("=" * 60)
        sys.exit(1)

    # Mask the key for safe display (show first 5 and last 4 chars only)
    masked = api_key[:5] + "..." + api_key[-4:] if len(api_key) > 10 else "****"
    print(f"   ✅ API key found: {masked}")

    return api_key


# ---------------------------------------------------------------------------
# 4. EXTRACT TABLES — 3-strategy approach for robust table extraction
# ---------------------------------------------------------------------------

def extract_tables_from_page(page) -> str:
    """
    Extract tables from a single PDF page using pdfplumber.

    We try THREE strategies in order:
      1. Default detection (ruled lines) — best for bordered tables
      2. Text-based detection — for tables using alignment/spacing
      3. Regex fallback — parse line items directly from plain text

    Why a fallback?
      pdfplumber's auto-detection can produce noisy results on invoices
      with no visible table borders. In that case, we regex-parse the
      known "Item | Quantity | Rate | Amount" pattern directly from text.

    Tables are formatted as clean Markdown for the LLM.
    """
    formatted_tables = []

    # ----- Strategy 1: Default table detection (ruled lines/borders) -----
    tables = page.extract_tables()

    # ----- Strategy 2: Text-based detection (alignment/spacing) -----
    if not tables or all(len(t) <= 1 for t in tables):
        table_settings = {
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "snap_tolerance": 5,
            "min_words_vertical": 2,
            "min_words_horizontal": 2,
        }
        tables = page.extract_tables(table_settings)

    # Check if pdfplumber produced a CLEAN table (not fragmented junk)
    # A clean table has a recognizable header row with known column names
    clean_table_found = False

    for table in tables:
        if not table:
            continue

        # Clean each cell
        cleaned_rows = []
        for row in table:
            cleaned_row = []
            for cell in row:
                if cell is None:
                    cleaned_row.append("")
                else:
                    cell_text = re.sub(r'\s+', ' ', str(cell).strip())
                    cleaned_row.append(cell_text)
            if any(c.strip() for c in cleaned_row):
                cleaned_rows.append(cleaned_row)

        if len(cleaned_rows) < 2:
            continue

        # Check if first row looks like a proper header
        # (contains words like Item, Quantity, Rate, Amount, Description, etc.)
        header_text = " ".join(cleaned_rows[0]).lower()
        header_keywords = ["item", "quantity", "rate", "amount", "description", "price", "qty", "total"]
        has_good_header = sum(1 for kw in header_keywords if kw in header_text) >= 2

        if has_good_header:
            clean_table_found = True
            headers = cleaned_rows[0]
            num_cols = len(headers)

            md_lines = []
            md_lines.append("| " + " | ".join(headers) + " |")
            md_lines.append("| " + " | ".join(["---"] * num_cols) + " |")

            for row in cleaned_rows[1:]:
                padded = row[:num_cols] + [""] * max(0, num_cols - len(row))
                md_lines.append("| " + " | ".join(padded) + " |")

            formatted_tables.append("\n".join(md_lines))

    # ----- Strategy 3: Regex fallback for borderless invoice tables -----
    # If pdfplumber didn't find a clean table, parse line items from text
    if not clean_table_found:
        plain_text = page.extract_text() or ""
        line_items = parse_line_items_from_text(plain_text)

        if line_items:
            md_lines = []
            md_lines.append("| Item | Category | Quantity | Rate | Amount |")
            md_lines.append("| --- | --- | --- | --- | --- |")
            for item in line_items:
                md_lines.append(
                    f"| {item['name']} | {item['category']} | "
                    f"{item['quantity']} | {item['rate']} | {item['amount']} |"
                )
            formatted_tables.append("\n".join(md_lines))

    return "\n\n".join(formatted_tables)


def parse_line_items_from_text(text: str) -> list:
    """
    Regex fallback: parse invoice line items directly from plain text.

    Many invoices have a pattern like:
      Item Name                    Quantity   Rate      Amount
      Global Push Button Chair     1          $48.71    $48.71
      Chairs, Furniture, FUR-CH-4421                          (category line)

    This function finds those patterns and returns structured dicts.
    """
    items = []

    # Pattern: item description followed by quantity, rate ($X.XX), amount ($X.XX)
    # Example: "Global Push Button Manager's Chair, Indigo 1 $48.71 $48.71"
    item_pattern = re.compile(
        r'^(.+?)\s+'               # Item name (non-greedy, at least 1 char)
        r'(\d+)\s+'                # Quantity (integer)
        r'\$([\d,]+\.?\d*)\s+'     # Rate (dollar amount)
        r'\$([\d,]+\.?\d*)\s*$',   # Amount (dollar amount)
        re.MULTILINE
    )

    # Pattern for category line that follows the item
    # Example: "Chairs, Furniture, FUR-CH-4421"
    category_pattern = re.compile(
        r'^([A-Za-z]+(?:,\s*[A-Za-z]+)*,\s*[A-Z]{3}-[A-Z]{2}-\d+)\s*$',
        re.MULTILINE
    )

    lines = text.split("\n")

    for i, line in enumerate(lines):
        match = item_pattern.match(line.strip())
        if match:
            item = {
                "name": match.group(1).strip(),
                "quantity": match.group(2),
                "rate": f"${match.group(3)}",
                "amount": f"${match.group(4)}",
                "category": "",
            }

            # Check if the next line is a category line
            if i + 1 < len(lines):
                cat_match = category_pattern.match(lines[i + 1].strip())
                if cat_match:
                    item["category"] = cat_match.group(1).strip()

            items.append(item)

    return items


# ---------------------------------------------------------------------------
# 5. PARSE INVOICE KEY-VALUE PAIRS — extract structured metadata
# ---------------------------------------------------------------------------

def extract_invoice_metadata(text: str) -> str:
    """
    Parse the raw invoice text to extract key-value pairs like
    Invoice Number, Date, Bill To, Ship To, totals, etc.

    This creates a clean "Invoice Metadata" section so the LLM can
    easily answer questions like:
      - "Who is this invoice for?"
      - "What is the invoice number?"
      - "What's the shipping cost?"

    We use regex patterns to find common invoice fields.
    """
    metadata = []

    # Define patterns: (friendly label, regex pattern)
    patterns = [
        ("Invoice Number",  r'#\s*(\d+)'),
        ("Date",            r'Date:\s*(.+?)(?:\n|$)'),
        ("Ship Mode",       r'Ship Mode:\s*(.+?)(?:\n|$)'),
        ("Balance Due",     r'Balance Due:\s*(\$[\d,.]+)'),
        ("Subtotal",        r'Subtotal:\s*(\$[\d,.]+)'),
        ("Discount",        r'Discount\s*\([^)]*\):\s*(\$[\d,.]+)'),
        ("Discount Rate",   r'Discount\s*\((\d+%)\)'),
        ("Shipping Cost",   r'Shipping:\s*(\$[\d,.]+)'),
        ("Total",           r'Total:\s*(\$[\d,.]+)'),
        ("Order ID",        r'Order ID\s*:\s*(.+?)(?:\n|$)'),
    ]

    for label, pattern in patterns:
        match = re.search(pattern, text)
        if match:
            metadata.append(f"{label}: {match.group(1).strip()}")

    # Extract Bill To (may span multiple lines)
    bill_match = re.search(r'Bill To:\s*\n?(.*?)(?=Ship To:|$)', text, re.DOTALL)
    if bill_match:
        bill_to = bill_match.group(1).strip().replace('\n', ', ')
        if bill_to:
            metadata.append(f"Bill To: {bill_to}")

    # Extract Ship To (may span multiple lines)
    ship_match = re.search(r'Ship To:\s*\n?(.*?)(?=\n\n|Date:|Ship Mode:|$)', text, re.DOTALL)
    if ship_match:
        ship_to = ship_match.group(1).strip().replace('\n', ', ')
        if ship_to:
            metadata.append(f"Ship To: {ship_to}")

    if metadata:
        return "=== INVOICE METADATA ===\n" + "\n".join(metadata)
    return ""


# ---------------------------------------------------------------------------
# 6. LOAD PDF — extract text, tables, and metadata together
# ---------------------------------------------------------------------------

def load_pdf(pdf_path: str) -> list:
    """
    Load a PDF and extract content in THREE complementary ways:
      1. Plain text       → captures general content, notes, terms
      2. Table extraction → captures structured line-item data as Markdown
      3. Metadata parsing → captures invoice number, dates, addresses, totals

    All three are combined into LangChain Document objects.
    This gives the LLM the BEST possible context for answering any question.
    """
    print(f"📄 Loading PDF: {pdf_path}")
    documents = []

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):

            # --- Step A: Extract plain text ---
            plain_text = page.extract_text() or ""
            print(f"   Page {page_num}: Extracted {len(plain_text)} chars of text")

            # --- Step B: Extract and format tables as Markdown ---
            table_text = extract_tables_from_page(page)
            if table_text:
                print(f"   Page {page_num}: ✅ Found structured table data")

            # --- Step C: Parse invoice metadata (dates, totals, addresses) ---
            metadata_text = extract_invoice_metadata(plain_text)
            if metadata_text:
                print(f"   Page {page_num}: ✅ Extracted invoice metadata")

            # ---------------------------------------------------------------
            # PRINT EXTRACTED DATA — so you can see exactly what was captured
            # ---------------------------------------------------------------
            print()
            print("   " + "=" * 56)
            print(f"   📄 PAGE {page_num} — EXTRACTION RESULTS")
            print("   " + "=" * 56)

            # --- Print extracted METADATA ---
            if metadata_text:
                print()
                print("   ┌─────────────────────────────────────────────────┐")
                print("   │  📋 EXTRACTED METADATA (key-value pairs)        │")
                print("   └─────────────────────────────────────────────────┘")
                for line in metadata_text.split("\n"):
                    # Skip the section header "=== INVOICE METADATA ==="
                    if line.startswith("==="):
                        continue
                    print(f"   │  {line}")
                print()
            else:
                print("   ⚠️  No metadata fields found on this page.")
                print()

            # --- Print extracted TABLE data ---
            if table_text:
                print("   ┌─────────────────────────────────────────────────┐")
                print("   │  📊 EXTRACTED TABLE (Markdown format)           │")
                print("   └─────────────────────────────────────────────────┘")
                for line in table_text.split("\n"):
                    print(f"   │  {line}")
                print()
            else:
                print("   ⚠️  No table data extracted on this page.")
                print()

            # --- Print extracted PLAIN TEXT ---
            if plain_text:
                print("   ┌─────────────────────────────────────────────────┐")
                print("   │  📝 EXTRACTED PLAIN TEXT                        │")
                print("   └─────────────────────────────────────────────────┘")
                for line in plain_text.split("\n"):
                    print(f"   │  {line}")
                print()
            else:
                print("   ⚠️  No plain text extracted on this page.")
                print()

            print("   " + "=" * 56)
            print()

            # --- Step D: Combine all three into a labeled document ---
            combined_text = ""

            if metadata_text:
                combined_text += metadata_text + "\n\n"

            if table_text:
                combined_text += "=== LINE ITEMS TABLE ===\n"
                combined_text += table_text + "\n\n"

            if plain_text:
                combined_text += "=== FULL INVOICE TEXT ===\n"
                combined_text += plain_text + "\n"

            # Wrap in a LangChain Document (text + metadata about the source)
            doc = Document(
                page_content=combined_text,
                metadata={
                    "source": pdf_path,
                    "page": page_num,
                    "has_tables": bool(table_text),
                    "has_metadata": bool(metadata_text),
                }
            )
            documents.append(doc)

            # --- Print the LangChain Document metadata dict ---
            print(f"   📦 LangChain Document metadata:")
            print(f"      source      = {doc.metadata['source']}")
            print(f"      page        = {doc.metadata['page']}")
            print(f"      has_tables  = {doc.metadata['has_tables']}")
            print(f"      has_metadata= {doc.metadata['has_metadata']}")
            print(f"      content_len = {len(doc.page_content)} chars")
            print()

    print(f"   ✅ Loaded {len(documents)} page(s) with text + table extraction.")
    return documents


# ---------------------------------------------------------------------------
# 7. SPLIT TEXT — break documents into smaller chunks
# ---------------------------------------------------------------------------

def split_documents(documents: list) -> list:
    """
    Split documents into smaller chunks for better retrieval.

    We use a LARGER chunk size (1000 chars) than typical because we want
    to keep table data together in one chunk rather than splitting it
    mid-row (which would break the table structure for the LLM).
    """
    print(f"✂️  Splitting documents (chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        # Split at section boundaries first ("==="), then paragraphs, then lines
        separators=["\n===", "\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(documents)
    print(f"   ✅ Created {len(chunks)} text chunk(s).")
    print()

    # ---------------------------------------------------------------
    # PRINT EACH CHUNK — see exactly what goes into the vector store
    # ---------------------------------------------------------------
    print("   " + "=" * 56)
    print("   📦 CHUNK DETAILS (what gets embedded & stored)")
    print("   " + "=" * 56)

    for i, chunk in enumerate(chunks):
        print()
        print(f"   ┌── CHUNK {i+1} of {len(chunks)} ──────────────────────────┐")

        # Print chunk metadata
        print(f"   │  📌 Metadata:")
        for key, value in chunk.metadata.items():
            print(f"   │     {key}: {value}")

        # Print chunk content with line numbers
        print(f"   │  📝 Content ({len(chunk.page_content)} chars):")
        print(f"   │  {'─' * 45}")
        for line_num, line in enumerate(chunk.page_content.split("\n"), 1):
            # Truncate very long lines for readability
            display_line = line if len(line) <= 70 else line[:67] + "..."
            print(f"   │  {line_num:3d} | {display_line}")
        print(f"   │  {'─' * 45}")
        print(f"   └{'─' * 50}┘")

    print()

    return chunks


# ---------------------------------------------------------------------------
# 8. CREATE VECTOR STORE
# ---------------------------------------------------------------------------

def create_vector_store(chunks: list) -> FAISS:
    """
    Convert text chunks into embeddings and store them in a FAISS index.
    Each chunk becomes a searchable vector.
    """
    print("🧠 Creating embeddings and building vector store...")

    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(documents=chunks, embedding=embeddings)

    print("   ✅ Vector store ready!")
    return vector_store


# ---------------------------------------------------------------------------
# 9. BUILD THE RAG CHAIN — using modern LCEL (not deprecated RetrievalQA)
# ---------------------------------------------------------------------------

def build_rag_chain(vector_store: FAISS):
    """
    Create a RAG chain using LCEL (LangChain Expression Language).

    OLD way (deprecated, removed in v1.x):
        from langchain.chains import RetrievalQA
        chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    NEW way (LCEL — modern, composable, recommended):
        chain = (
            {"context": retriever, "question": passthrough}
            | prompt
            | llm
            | output_parser
        )

    LCEL uses the pipe (|) operator to chain components together,
    similar to Unix pipes. Data flows left → right through each step.
    """
    print("🔗 Building RAG chain (LCEL)...")

    # --- LLM setup ---
    llm = ChatOpenAI(model_name=LLM_MODEL, temperature=LLM_TEMPERATURE)

    # --- Retriever setup ---
    # k=4: retrieve top 4 chunks to capture metadata, table, AND text sections
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # --- Invoice-aware prompt template ---
    prompt_template = """You are a helpful assistant that answers questions about invoices.
Use ONLY the provided context to answer.

The context may include these clearly labeled sections:
- INVOICE METADATA: Key details like invoice number, date, addresses, totals
- LINE ITEMS TABLE: Structured Markdown table showing items, quantities,
  rates, and amounts. Use this for questions about specific products,
  quantities, or per-item pricing.
- FULL INVOICE TEXT: The complete raw text from the invoice

When answering about specific items, quantities, or prices, prioritize
the LINE ITEMS TABLE — it has the most accurate structured data.

If the answer is not in the context, say "I don't have that information
in the invoice."

Context:
{context}

Question: {question}

Answer clearly and concisely:"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    # --- Helper: format retrieved documents into a single string ---
    def format_docs(docs):
        """
        Join multiple retrieved Document objects into one string.
        This is passed to the prompt as {context}.
        """
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    # --- Build the LCEL chain ---
    # Data flows through the pipe like this:
    #   1. User question comes in
    #   2. "context" branch: question → retriever → format_docs → context string
    #      "question" branch: question passes through unchanged
    #   3. Both feed into the prompt template
    #   4. Prompt → LLM → output parser → final answer string
    rag_chain = (
        {
            "context": retriever | format_docs,         # retrieve chunks → format as text
            "question": RunnablePassthrough()            # pass question through unchanged
        }
        | prompt                                         # fill in the template
        | llm                                            # send to OpenAI
        | StrOutputParser()                              # extract plain text from response
    )

    # Also build a chain that returns source documents for debug mode
    # We keep the retriever separate so we can call it independently
    print("   ✅ RAG chain ready (LCEL)!")
    return rag_chain, retriever


# ---------------------------------------------------------------------------
# 10. CHAT LOOP — interactive Q&A
# ---------------------------------------------------------------------------

def chat(rag_chain, retriever):
    """
    Interactive chat loop.
      - Type questions about the invoice to get AI-powered answers
      - Type 'debug' to toggle showing which chunks were retrieved
      - Type 'quit' to exit
    """
    print()
    print("=" * 60)
    print("  📋 INVOICE RAG CHATBOT (with Table Extraction)")
    print("  Ask any question about the invoice.")
    print("  Commands: 'quit' to stop, 'debug' to show sources.")
    print("=" * 60)
    print()

    show_sources = False

    while True:
        question = input("You: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            print("\n👋 Goodbye!")
            break

        if question.lower() == "debug":
            show_sources = not show_sources
            print(f"   🔧 Source display: {'ON' if show_sources else 'OFF'}\n")
            continue

        if not question:
            print("   (Please type a question)\n")
            continue

        try:
            # Run the LCEL chain — returns a plain string answer
            answer = rag_chain.invoke(question)
            print(f"\n🤖 Assistant: {answer}\n")

            # Debug mode: separately retrieve and display source chunks
            if show_sources:
                source_docs = retriever.invoke(question)
                print("   📚 Retrieved chunks used for this answer:")
                print("   " + "-" * 50)
                for i, doc in enumerate(source_docs, 1):
                    preview = doc.page_content[:200].replace('\n', ' ')
                    has_table = doc.metadata.get("has_tables", False)
                    print(f"   [{i}] {'📊' if has_table else '📝'} {preview}...")
                print("   " + "-" * 50)
                print()

        except Exception as e:
            print(f"\n❌ Error: {e}\n")


# ---------------------------------------------------------------------------
# 11. MAIN — run the full pipeline
# ---------------------------------------------------------------------------

def main():
    """
    Full RAG pipeline:
      1. Check API key
      2. Load PDF with table extraction (pdfplumber)
      3. Split into chunks (keeping tables intact)
      4. Create vector store (FAISS + OpenAI embeddings)
      5. Build RAG chain (LCEL: retriever | prompt | LLM | parser)
      6. Start interactive chat!
    """
    print()
    print("🚀 Starting Invoice RAG Chatbot (with Table Extraction)...")
    print("-" * 50)

    check_api_key()
    documents = load_pdf(PDF_PATH)
    chunks = split_documents(documents)
    vector_store = create_vector_store(chunks)
    rag_chain, retriever = build_rag_chain(vector_store)
    chat(rag_chain, retriever)


if __name__ == "__main__":
    main()
