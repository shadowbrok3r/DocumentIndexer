//! Text chunking module for splitting documents into embeddable pieces.

use crate::extraction::ExtractedDocument;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// A chunk of text from a document.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    /// Unique identifier for the chunk
    pub id: String,
    /// ID of the source document
    pub document_id: String,
    /// Path to the source file
    pub source_path: String,
    /// Document title if available
    pub title: Option<String>,
    /// The text content of this chunk
    pub content: String,
    /// Index of this chunk within the document
    pub chunk_index: usize,
    /// Total number of chunks in the document
    pub total_chunks: usize,
    /// Character offset in the original document
    pub char_offset: usize,
}

/// Configuration for the text chunker.
#[derive(Debug, Clone)]
pub struct ChunkerConfig {
    /// Maximum number of characters per chunk
    pub chunk_size: usize,
    /// Number of characters to overlap between chunks
    pub chunk_overlap: usize,
    /// Minimum chunk size (chunks smaller than this are merged)
    pub min_chunk_size: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            chunk_size: 1000,
            chunk_overlap: 200,
            min_chunk_size: 100,
        }
    }
}

/// Text chunker that splits documents into overlapping chunks.
pub struct Chunker {
    config: ChunkerConfig,
}

impl Chunker {
    pub fn new(config: ChunkerConfig) -> Self {
        Self { config }
    }

    /// Split a document into chunks.
    pub fn chunk(&self, document: &ExtractedDocument) -> Vec<Chunk> {
        let text = &document.content;
        
        if text.is_empty() {
            return vec![];
        }

        // If the text is smaller than min_chunk_size, return as single chunk
        if text.len() <= self.config.min_chunk_size {
            return vec![Chunk {
                id: Uuid::new_v4().to_string(),
                document_id: document.id.clone(),
                source_path: document.source_path.clone(),
                title: document.title.clone(),
                content: text.clone(),
                chunk_index: 0,
                total_chunks: 1,
                char_offset: 0,
            }];
        }

        let mut chunks = Vec::new();
        let mut current_pos = 0;

        while current_pos < text.len() {
            // Ensure current_pos is always a valid boundary
            current_pos = snap_to_char_boundary(text, current_pos);

            // Calculate the end position for this chunk (byte-based, so may not be a boundary)
            let chunk_end = (current_pos + self.config.chunk_size).min(text.len());

            // Find a break point (may return non-boundary if it does byte math internally)
            let mut actual_end = self.find_break_point(text, current_pos, chunk_end);

            // Snap to valid UTF-8 boundaries before slicing
            actual_end = snap_to_char_boundary(text, actual_end);

            // Safety: ensure we always advance by at least one *character*
            if actual_end <= current_pos {
                actual_end = next_char_boundary(text, current_pos);
            }

            let chunk_text = &text[current_pos..actual_end];

            // Only add non-empty chunks
            if !chunk_text.trim().is_empty() {
                chunks.push(Chunk {
                    id: Uuid::new_v4().to_string(),
                    document_id: document.id.clone(),
                    source_path: document.source_path.clone(),
                    title: document.title.clone(),
                    content: chunk_text.trim().to_string(),
                    chunk_index: chunks.len(),
                    total_chunks: 0, // Will be updated after all chunks are created
                    char_offset: current_pos,
                });

                // Apply overlap only after successfully creating a chunk
                // Move back by overlap amount for the next chunk's start
                if actual_end < text.len() {
                    let overlap = self.config.chunk_overlap.min(actual_end - current_pos);
                    current_pos = actual_end.saturating_sub(overlap);
                    // But ensure we still make forward progress
                    if current_pos <= chunks.last().map(|c| c.char_offset).unwrap_or(0) {
                        current_pos = actual_end;
                    }
                } else {
                    break;
                }
            } else {
                // Empty chunk - just move forward
                current_pos = actual_end;
            }

            // Final safety check: if we haven't moved, force advance
            if current_pos == chunks.last().map(|c| c.char_offset).unwrap_or(0) && !chunks.is_empty() {
                current_pos = actual_end;
            }
        }

        // Update total_chunks for all chunks
        let total = chunks.len();
        for chunk in &mut chunks {
            chunk.total_chunks = total;
        }

        chunks
    }

    
    /// Find a good break point near the target position.
    fn find_break_point(&self, text: &str, start: usize, target_end: usize) -> usize {
        if text.is_empty() {
            return 0;
        }
    
        let mut start = start.min(text.len());
        let mut target_end = target_end.min(text.len());
    
        start = snap_to_char_boundary(text, start);
        target_end = snap_to_char_boundary(text, target_end);
    
        if start >= target_end {
            return target_end;
        }
    
        let search_range = &text[start..target_end];

        // Look for paragraph breaks first (double newline)
        if let Some(pos) = search_range.rfind("\n\n") {
            let break_pos = start + pos + 2;
            if break_pos > start + self.config.min_chunk_size {
                return break_pos;
            }
        }

        // Look for sentence endings
        for (i, c) in search_range.char_indices().rev() {
            if matches!(c, '.' | '!' | '?') {
                let char_end = start + i + c.len_utf8();
                // Make sure we're not breaking in the middle of an abbreviation
                if char_end < text.len() {
                    let next_char = text[char_end..].chars().next();
                    if next_char.map(|c| c.is_whitespace()).unwrap_or(true) {
                        if char_end > start + self.config.min_chunk_size {
                            return char_end;
                        }
                    }
                }
            }
        }

        // Look for any newline
        if let Some(pos) = search_range.rfind('\n') {
            let break_pos = start + pos + 1;
            if break_pos > start + self.config.min_chunk_size {
                return break_pos;
            }
        }

        // Fall back to word boundary
        if let Some(pos) = search_range.rfind(char::is_whitespace) {
            let break_pos = start + pos + 1;
            // Only use if it makes progress
            if break_pos > start {
                return break_pos;
            }
        }

        // Last resort: just use the target end
        target_end
    }
}

fn snap_to_char_boundary(s: &str, mut i: usize) -> usize {
    if i > s.len() {
        return s.len();
    }
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, i: usize) -> usize {
    // Returns the next boundary after i (or s.len()).
    let i = snap_to_char_boundary(s, i);
    if i >= s.len() {
        return s.len();
    }
    // Move at least one char forward
    let mut iter = s[i..].char_indices();
    iter.next(); // current char at offset 0
    match iter.next() {
        Some((off, _)) => i + off,
        None => s.len(),
    }
}



impl Default for Chunker {
    fn default() -> Self {
        Self::new(ChunkerConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunking_small_text() {
        let chunker = Chunker::default();
        let doc = ExtractedDocument {
            id: "test".to_string(),
            source_path: "/test.pdf".to_string(),
            title: Some("Test".to_string()),
            content: "Small text.".to_string(),
            page_count: 1,
            file_type: crate::extraction::FileType::Pdf,
        };

        let chunks = chunker.chunk(&doc);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "Small text.");
    }

    #[test]
    fn test_chunking_large_text() {
        let chunker = Chunker::new(ChunkerConfig {
            chunk_size: 100,
            chunk_overlap: 20,
            min_chunk_size: 10,
        });

        let content = "This is a test sentence. ".repeat(20);
        let doc = ExtractedDocument {
            id: "test".to_string(),
            source_path: "/test.pdf".to_string(),
            title: Some("Test".to_string()),
            content,
            page_count: 1,
            file_type: crate::extraction::FileType::Pdf,
        };

        let chunks = chunker.chunk(&doc);
        assert!(chunks.len() > 1);
        
        // Verify all chunks have content
        for chunk in &chunks {
            assert!(!chunk.content.is_empty());
        }
    }

    #[test]
    fn test_no_infinite_loop() {
        // Test case that previously caused infinite loop
        let chunker = Chunker::new(ChunkerConfig {
            chunk_size: 1000,
            chunk_overlap: 200,
            min_chunk_size: 50,
        });

        // Create text that might cause issues with break point finding
        let content = "x".repeat(5000);
        let doc = ExtractedDocument {
            id: "test".to_string(),
            source_path: "/test.pdf".to_string(),
            title: Some("Test".to_string()),
            content,
            page_count: 1,
            file_type: crate::extraction::FileType::Pdf,
        };

        // This should complete without hanging
        let chunks = chunker.chunk(&doc);
        assert!(!chunks.is_empty());
    }
}
