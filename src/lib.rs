//! Document Indexer - A RAG-based document Q&A system.
//!
//! This library provides tools for indexing PDF and image documents,
//! generating embeddings, storing them in a vector database, and
//! answering questions using retrieval-augmented generation.

pub mod chunking;
pub mod embedding;
pub mod error;
pub mod extraction;
pub mod rag;
pub mod storage;

pub use chunking::{Chunk, Chunker, ChunkerConfig};
pub use embedding::{EmbeddedChunk, Embedder};
pub use error::{IndexerError, Result};
pub use extraction::{DocumentExtractor, ExtractedDocument, FileType};
pub use rag::{Answer, RagPipeline, Source};
pub use storage::{SearchResult, VectorStore};

use std::path::Path;
use tracing::info;
use walkdir::WalkDir;

/// Default maximum number of chunks to process in a single embedding batch.
/// This limits memory usage during embedding generation.
pub const DEFAULT_EMBEDDING_BATCH_SIZE: usize = 50;

/// Index all supported documents in a directory.
/// 
/// Memory is explicitly managed to avoid accumulation:
/// - Documents are dropped immediately after chunking
/// - Chunks are processed in batches and dropped after embedding
/// - Embeddings are dropped immediately after storage
/// 
/// The `embedding_batch_size` parameter controls how many chunks are processed
/// at once. Lower values use less memory but may be slower.
/// Set to 1 for minimum memory usage (processes one chunk at a time).
pub async fn index_directory<P: AsRef<Path>>(
    dir_path: P,
    store: &mut VectorStore,
    extractor: &DocumentExtractor,
    chunker: &Chunker,
    embedder: &mut Embedder,
    skip_existing: bool,
    embedding_batch_size: usize,
) -> Result<IndexStats> {
    let mut stats = IndexStats::default();

    for entry in WalkDir::new(dir_path)
        .follow_links(true)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        let path = entry.path();

        if !path.is_file() {
            continue;
        }

        if !DocumentExtractor::is_supported(path) {
            continue;
        }

        stats.files_found += 1;
        let path_str = path.display().to_string();

        // Skip already indexed documents if requested
        if skip_existing && store.is_document_indexed(&path_str).await? {
            info!("Skipping already indexed: {}", path_str);
            stats.files_skipped += 1;
            continue;
        }

        info!("Processing: {}", path_str);

        // Process single file with explicit memory management
        match process_single_file(path, extractor, chunker, embedder, store, embedding_batch_size).await {
            Ok(chunk_count) => {
                if chunk_count > 0 {
                    stats.chunks_created += chunk_count;
                    stats.files_indexed += 1;
                    info!("  Successfully indexed ({} chunks)", chunk_count);
                } else {
                    stats.files_skipped += 1;
                    info!("  No content to index, skipping");
                }
            }
            Err(e) => {
                info!("  Failed: {}", e);
                stats.files_failed += 1;
            }
        }
    }

    Ok(stats)
}

/// Process a single file with explicit memory management.
/// Returns the number of chunks created, or 0 if no content.
async fn process_single_file(
    path: &Path,
    extractor: &DocumentExtractor,
    chunker: &Chunker,
    embedder: &mut Embedder,
    store: &mut VectorStore,
    batch_size: usize,
) -> Result<usize> {
    // Step 1: Extract document
    let doc = extractor.extract(path)?;
    
    // Early exit if no content
    if doc.content.trim().is_empty() {
        drop(doc);
        return Ok(0);
    }

    // Step 2: Chunk the document, then immediately drop the document
    let chunks = chunker.chunk(&doc);
    drop(doc); // Free the document content memory immediately
    
    if chunks.is_empty() {
        return Ok(0);
    }

    let total_chunks = chunks.len();
    info!("  Chunked into {} pieces, embedding...", total_chunks);
    
    // Step 3: Process chunks based on batch size
    let effective_batch_size = if batch_size > 0 { batch_size } else { DEFAULT_EMBEDDING_BATCH_SIZE };
    
    if effective_batch_size == 1 {
        // Ultra low memory mode: process one chunk at a time
        for (i, chunk) in chunks.iter().enumerate() {
            // Generate embedding for single chunk
            let embedded = embedder.embed_single(chunk)?;
            
            // Store immediately as a single-element slice
            store.add_chunks(&[embedded]).await?;
            
            // Log progress every 100 chunks
            if (i + 1) % 100 == 0 {
                info!("    Processed {}/{} chunks", i + 1, total_chunks);
            }
        }
    } else {
        // Batch mode: process multiple chunks at a time
        for (batch_idx, batch) in chunks.chunks(effective_batch_size).enumerate() {
            // Generate embeddings for this batch
            let embedded = embedder.embed_chunks(batch)?;
            
            // Store immediately
            store.add_chunks(&embedded).await?;
            
            // Log progress
            let processed = (batch_idx + 1) * effective_batch_size;
            if processed % 100 < effective_batch_size {
                info!("    Processed ~{}/{} chunks", processed.min(total_chunks), total_chunks);
            }
            
            // Embedded chunks are dropped here at end of loop iteration
        }
    }
    
    // All chunks are dropped here
    drop(chunks);
    
    Ok(total_chunks)
}

/// Index a single file.
pub async fn index_file<P: AsRef<Path>>(
    file_path: P,
    store: &mut VectorStore,
    extractor: &DocumentExtractor,
    chunker: &Chunker,
    embedder: &mut Embedder,
    batch_size: usize,
) -> Result<usize> {
    process_single_file(file_path.as_ref(), extractor, chunker, embedder, store, batch_size).await
}

/// Statistics from an indexing operation.
#[derive(Debug, Default)]
pub struct IndexStats {
    pub files_found: usize,
    pub files_indexed: usize,
    pub files_skipped: usize,
    pub files_failed: usize,
    pub chunks_created: usize,
}

impl std::fmt::Display for IndexStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "Indexing Statistics:")?;
        writeln!(f, "  Files found:   {}", self.files_found)?;
        writeln!(f, "  Files indexed: {}", self.files_indexed)?;
        writeln!(f, "  Files skipped: {}", self.files_skipped)?;
        writeln!(f, "  Files failed:  {}", self.files_failed)?;
        writeln!(f, "  Chunks created: {}", self.chunks_created)?;
        Ok(())
    }
}
