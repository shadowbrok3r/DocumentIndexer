//! Document extraction module for PDFs and images.

mod pdf;
mod image;

pub use pdf::PdfExtractor;
pub use image::ImageExtractor;

use crate::error::{IndexerError, Result};
use std::path::Path;

/// Extracted document with metadata.
#[derive(Debug, Clone)]
pub struct ExtractedDocument {
    /// Unique identifier for the document
    pub id: String,
    /// Original file path
    pub source_path: String,
    /// Document title (if available)
    pub title: Option<String>,
    /// Extracted text content
    pub content: String,
    /// Number of pages (for PDFs) or 1 for images
    pub page_count: usize,
    /// File type
    pub file_type: FileType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    Pdf,
    Image,
}

impl std::fmt::Display for FileType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FileType::Pdf => write!(f, "PDF"),
            FileType::Image => write!(f, "Image"),
        }
    }
}

/// Universal document extractor that handles multiple file types.
pub struct DocumentExtractor {
    pdf_extractor: PdfExtractor,
    image_extractor: ImageExtractor,
}

impl DocumentExtractor {
    pub fn new() -> Result<Self> {
        Ok(Self {
            pdf_extractor: PdfExtractor::new(),
            image_extractor: ImageExtractor::new()?,
        })
    }

    /// Create a streaming document extractor.
    /// Uses page-by-page PDF extraction for constant memory usage.
    pub fn new_streaming() -> Result<Self> {
        Ok(Self {
            pdf_extractor: PdfExtractor::new_streaming(),
            image_extractor: ImageExtractor::new()?,
        })
    }

    /// Extract text from a file based on its extension.
    pub fn extract<P: AsRef<Path>>(&self, path: P) -> Result<ExtractedDocument> {
        let path = path.as_ref();
        
        if !path.exists() {
            return Err(IndexerError::FileNotFound(path.display().to_string()));
        }

        let extension = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase())
            .unwrap_or_default();

        match extension.as_str() {
            "pdf" => self.pdf_extractor.extract(path),
            "jpg" | "jpeg" | "png" | "tiff" | "tif" | "bmp" | "gif" => {
                self.image_extractor.extract(path)
            }
            _ => Err(IndexerError::UnsupportedFileType(extension)),
        }
    }

    /// Check if a file type is supported.
    pub fn is_supported<P: AsRef<Path>>(path: P) -> bool {
        let extension = path
            .as_ref()
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_lowercase())
            .unwrap_or_default();

        matches!(
            extension.as_str(),
            "pdf" | "jpg" | "jpeg" | "png" | "tiff" | "tif" | "bmp" | "gif"
        )
    }
}

impl Default for DocumentExtractor {
    fn default() -> Self {
        Self::new().expect("Failed to create document extractor")
    }
}
