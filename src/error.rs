//! Error types for the document indexer.

use thiserror::Error;

#[derive(Error, Debug)]
pub enum IndexerError {
    #[error("PDF extraction failed: {0}")]
    PdfExtraction(String),

    #[error("Image OCR failed: {0}")]
    ImageOcr(String),

    #[error("Embedding generation failed: {0}")]
    Embedding(String),

    #[error("Database error: {0}")]
    Database(String),

    #[error("File not found: {0}")]
    FileNotFound(String),

    #[error("Unsupported file type: {0}")]
    UnsupportedFileType(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("LLM error: {0}")]
    Llm(String),

    #[error("Configuration error: {0}")]
    Config(String),
}

pub type Result<T> = std::result::Result<T, IndexerError>;
