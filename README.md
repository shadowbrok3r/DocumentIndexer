# Document Indexer

A RAG (Retrieval-Augmented Generation) system for indexing PDFs and images, then asking questions about their contents using AI.
Built so I don't have to read the Epstein files manually.. 

## Features

- **PDF Text Extraction**: Extract text from PDF documents using `pdfvec`
- **Image OCR**: Extract text from images (JPG, PNG, TIFF, etc.) using Tesseract OCR
- **Local Embeddings**: Generate embeddings locally using `fastembed` (BGE-Small-EN-v1.5 by default)
- **Vector Storage**: Store and search embeddings using LanceDB
- **AI-Powered Q&A**: Ask questions about your documents using OpenAI's GPT models via `rig`
- **Interactive Chat**: Chat mode for continuous document exploration

## Prerequisites

- **Rust** (1.70+)
- **Tesseract OCR** (for image text extraction)
  ```bash
  # Ubuntu/Debian
  sudo apt install tesseract-ocr
  
  # Arch Linux
  sudo pacman -S tesseract
  
  # macOS
  brew install tesseract
  ```
- **OpenAI API Key** (for Q&A features)

## Installation

```bash
# Clone and build
git clone <repository>
cd document-indexer
cargo build --release

# The binary will be at ./target/release/document-indexer
```

## Usage

### 1. Index Documents

Index all PDFs and images in a directory:

```bash
# Basic indexing
./target/release/document-indexer index /path/to/documents

# With custom chunk size
./target/release/document-indexer index /path/to/documents --chunk-size 1500 --chunk-overlap 300

# Force re-index existing documents
./target/release/document-indexer index /path/to/documents --force
```

### 2. Ask Questions

Ask questions about the indexed documents (requires `OPENAI_API_KEY`):

```bash
export OPENAI_API_KEY='your-api-key'

# Ask a single question
./target/release/document-indexer ask "What are the main topics discussed in these documents?"

# With more context chunks
./target/release/document-indexer ask "Explain the technical architecture" -k 10

# Use a different model
./target/release/document-indexer ask "Summarize the key findings" -m gpt-4o
```

### 3. Interactive Chat

Start an interactive chat session:

```bash
./target/release/document-indexer chat
```

In chat mode, you can:
- Ask any question about your documents
- Type `topics` to explore document themes
- Type `summary` to get a document summary
- Type `help` for available commands
- Type `quit` to exit

### 4. Summarize Documents

```bash
# Summarize all indexed documents
./target/release/document-indexer summarize

# Summarize a specific document
./target/release/document-indexer summarize -d "/path/to/specific/document.pdf"
```

### 5. Explore Topics

Discover topics and themes in your documents:

```bash
./target/release/document-indexer topics
```

### 6. Vector Search (No LLM)

Search for similar content without using the LLM:

```bash
./target/release/document-indexer search "machine learning algorithms" -k 5
```

### 7. View Statistics

```bash
./target/release/document-indexer stats
```

## Configuration

### Database Location

By default, the vector database is stored in `.document-index/` in the current directory. You can specify a custom location:

```bash
./target/release/document-indexer -d /path/to/my-database index /path/to/docs
./target/release/document-indexer -d /path/to/my-database chat
```

### Environment Variables

- `OPENAI_API_KEY`: Required for Q&A features (ask, chat, summarize, topics)
- `OPENAI_BASE_URL`: Optional, for using OpenAI-compatible APIs

## Supported File Types

- **PDFs**: `.pdf`
- **Images**: `.jpg`, `.jpeg`, `.png`, `.tiff`, `.tif`, `.bmp`, `.gif`

## Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  PDF/Image      │────▶│  Text           │────▶│  Chunking       │
│  Extraction     │     │  Content        │     │  (overlapping)  │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  LLM Response   │◀────│  RAG Pipeline   │◀────│  Embeddings     │
│  (OpenAI)       │     │  (Rig)          │     │  (FastEmbed)    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                │
                                ▼
                        ┌─────────────────┐
                        │  Vector Store   │
                        │  (LanceDB)      │
                        └─────────────────┘
```

## Libraries Used

- **[pdfvec](https://docs.rs/pdfvec)**: Fast PDF text extraction
- **[fastembed](https://docs.rs/fastembed)**: Local embedding generation (ONNX-based)
- **[lancedb](https://docs.rs/lancedb)**: Embedded vector database
- **[rig-core](https://docs.rs/rig-core)**: LLM integration framework
- **[rusty-tesseract](https://docs.rs/rusty-tesseract)**: OCR for images

## License

MIT
