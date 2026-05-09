//! Image OCR extraction using Tesseract.

use crate::error::{IndexerError, Result};
use crate::extraction::{ExtractedDocument, FileType};
use rusty_tesseract::{Args, Image};
use std::path::Path;
use uuid::Uuid;

/// Image OCR extractor using Tesseract.
pub struct ImageExtractor {
    args: Args,
}

impl ImageExtractor {
    pub fn new() -> Result<Self> {
        Ok(Self {
            args: Args {
                lang: "eng".to_string(),
                config_variables: Default::default(),
                dpi: Some(300),
                psm: Some(3), // Fully automatic page segmentation
                oem: Some(3), // Default, based on what is available
            },
        })
    }

    /// Set the OCR language (e.g., "eng", "deu", "fra").
    pub fn with_language(mut self, lang: &str) -> Self {
        self.args.lang = lang.to_string();
        self
    }

    /// Extract text from an image file using OCR.
    pub fn extract<P: AsRef<Path>>(&self, path: P) -> Result<ExtractedDocument> {
        let path = path.as_ref();

        // Load the image
        let img = Image::from_path(path)
            .map_err(|e| IndexerError::ImageOcr(format!("Failed to load image: {}", e)))?;

        // Perform OCR
        let content = rusty_tesseract::image_to_string(&img, &self.args)
            .map_err(|e| IndexerError::ImageOcr(format!("OCR failed: {}", e)))?;

        // Clean up the extracted text
        let content = content.trim().to_string();

        // Try to extract a title from the filename
        let title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|s| s.to_string());

        Ok(ExtractedDocument {
            id: Uuid::new_v4().to_string(),
            source_path: path.display().to_string(),
            title,
            content,
            page_count: 1,
            file_type: FileType::Image,
        })
    }
}
