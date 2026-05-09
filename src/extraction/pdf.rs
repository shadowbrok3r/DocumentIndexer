//! PDF text extraction using pdfvec.

use crate::error::{IndexerError, Result};
use crate::extraction::{ExtractedDocument, FileType};
use pdfvec::Extractor;
use std::path::Path;
use uuid::Uuid;

/// PDF text extractor using pdfvec.
pub struct PdfExtractor {
    extractor: Extractor,
    streaming: bool,
}

impl PdfExtractor {
    pub fn new() -> Self {
        Self {
            extractor: Extractor::new()
                .parallel(true)
                .normalize_whitespace(true)
                .page_separator("\n\n"),
            streaming: false,
        }
    }

    /// Create a streaming PDF extractor.
    /// Uses page-by-page extraction for constant memory usage regardless of PDF size.
    /// Note: Streaming extraction is always sequential (not parallel).
    pub fn new_streaming() -> Self {
        Self {
            extractor: Extractor::new()
                .parallel(false)
                .normalize_whitespace(true)
                .page_separator("\n\n"),
            streaming: true,
        }
    }

    /// Extract text from a PDF file.
    pub fn extract<P: AsRef<Path>>(&self, path: P) -> Result<ExtractedDocument> {
        let path = path.as_ref();
        let data = std::fs::read(path)?;

        if self.streaming {
            self.extract_streaming(&data, path)
        } else {
            self.extract_full(&data, path)
        }
    }

    /// Full extraction (faster, parallel processing).
    fn extract_full(&self, data: &[u8], path: &Path) -> Result<ExtractedDocument> {
        // Extract metadata
        let metadata = self
            .extractor
            .extract_metadata(data)
            .map_err(|e| IndexerError::PdfExtraction(e.to_string()))?;

        // Extract full text
        let content = self
            .extractor
            .extract(data)
            .map_err(|e| IndexerError::PdfExtraction(e.to_string()))?;

        let title = metadata.title().map(|s| s.to_string());
        let page_count = metadata.page_count() as usize;

        Ok(ExtractedDocument {
            id: Uuid::new_v4().to_string(),
            source_path: path.display().to_string(),
            title,
            content,
            page_count,
            file_type: FileType::Pdf,
        })
    }

    /// Streaming extraction - pages extracted on-demand for constant memory usage.
    fn extract_streaming(&self, data: &[u8], path: &Path) -> Result<ExtractedDocument> {
        // Extract metadata first
        let metadata = self
            .extractor
            .extract_metadata(data)
            .map_err(|e| IndexerError::PdfExtraction(e.to_string()))?;

        let title = metadata.title().map(|s| s.to_string());
        let page_count = metadata.page_count() as usize;

        // Use page iterator for streaming extraction
        let mut content = String::new();
        let mut first_page = true;

        for page_result in self.extractor.pages(data) {
            match page_result {
                Ok(page) => {
                    if !first_page {
                        content.push_str("\n\n");
                    }
                    content.push_str(page.text());
                    first_page = false;
                }
                Err(e) => {
                    tracing::warn!("Failed to extract page: {}", e);
                }
            }
        }

        Ok(ExtractedDocument {
            id: Uuid::new_v4().to_string(),
            source_path: path.display().to_string(),
            title,
            content,
            page_count,
            file_type: FileType::Pdf,
        })
    }
}

impl Default for PdfExtractor {
    fn default() -> Self {
        Self::new()
    }
}
