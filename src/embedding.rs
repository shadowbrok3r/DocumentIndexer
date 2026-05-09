//! Embedding generation using FastEmbed.

use crate::chunking::Chunk;
use crate::error::{IndexerError, Result};
use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};

/// Embedding dimension for the default model (BGE-Small-EN-v1.5).
pub const DEFAULT_EMBEDDING_DIM: usize = 384;

/// A chunk with its embedding vector.
#[derive(Debug, Clone)]
pub struct EmbeddedChunk {
    pub chunk: Chunk,
    pub embedding: Vec<f32>,
}

/// Embedding generator using FastEmbed.
pub struct Embedder {
    model: TextEmbedding,
    batch_size: usize,
}

impl Embedder {
    /// Create a new embedder with the default model (BGE-Small-EN-v1.5).
    pub fn new() -> Result<Self> {
        Self::with_model(EmbeddingModel::BGESmallENV15)
    }

    /// Create a new embedder with a quantized model for lower memory usage.
    pub fn new_quantized() -> Result<Self> {
        Self::with_model(EmbeddingModel::BGESmallENV15Q)
    }

    /// Create a new embedder with a specific model.
    pub fn with_model(model: EmbeddingModel) -> Result<Self> {
        let options = InitOptions::new(model).with_show_download_progress(true);

        let text_embedding = TextEmbedding::try_new(options)
            .map_err(|e| IndexerError::Embedding(format!("Failed to initialize model: {}", e)))?;

        Ok(Self {
            model: text_embedding,
            batch_size: 32,
        })
    }

    /// Set the batch size for embedding generation.
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Generate embeddings for a list of chunks.
    pub fn embed_chunks(&mut self, chunks: &[Chunk]) -> Result<Vec<EmbeddedChunk>> {
        if chunks.is_empty() {
            return Ok(vec![]);
        }

        // Extract text content from chunks
        let texts: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();

        // Generate embeddings in batches
        let embeddings = self
            .model
            .embed(texts, Some(self.batch_size))
            .map_err(|e| IndexerError::Embedding(format!("Embedding generation failed: {}", e)))?;

        // Combine chunks with their embeddings
        let embedded_chunks: Vec<EmbeddedChunk> = chunks
            .iter()
            .zip(embeddings.into_iter())
            .map(|(chunk, embedding)| EmbeddedChunk {
                chunk: chunk.clone(),
                embedding,
            })
            .collect();

        Ok(embedded_chunks)
    }

    /// Generate embedding for a single chunk - minimal memory footprint.
    /// Use this in extreme low-memory situations.
    pub fn embed_single(&mut self, chunk: &Chunk) -> Result<EmbeddedChunk> {
        let embeddings = self
            .model
            .embed(vec![chunk.content.as_str()], Some(1))
            .map_err(|e| IndexerError::Embedding(format!("Embedding generation failed: {}", e)))?;

        let embedding = embeddings
            .into_iter()
            .next()
            .ok_or_else(|| IndexerError::Embedding("No embedding generated".to_string()))?;

        Ok(EmbeddedChunk {
            chunk: chunk.clone(),
            embedding,
        })
    }

    /// Generate a single embedding for a query.
    pub fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let embeddings = self
            .model
            .embed(vec![query], None)
            .map_err(|e| IndexerError::Embedding(format!("Query embedding failed: {}", e)))?;

        embeddings
            .into_iter()
            .next()
            .ok_or_else(|| IndexerError::Embedding("No embedding generated".to_string()))
    }

    /// Get the embedding dimension for the current model.
    pub fn dimension(&self) -> usize {
        DEFAULT_EMBEDDING_DIM
    }
}

/// Get the embedding dimension for a specific model.
pub fn get_model_dimension(model: &EmbeddingModel) -> usize {
    match model {
        EmbeddingModel::AllMiniLML6V2 | EmbeddingModel::AllMiniLML6V2Q => 384,
        EmbeddingModel::AllMiniLML12V2 | EmbeddingModel::AllMiniLML12V2Q => 384,
        EmbeddingModel::BGESmallENV15 | EmbeddingModel::BGESmallENV15Q => 384,
        EmbeddingModel::BGEBaseENV15 | EmbeddingModel::BGEBaseENV15Q => 768,
        EmbeddingModel::BGELargeENV15 | EmbeddingModel::BGELargeENV15Q => 1024,
        EmbeddingModel::NomicEmbedTextV1 => 768,
        EmbeddingModel::NomicEmbedTextV15 | EmbeddingModel::NomicEmbedTextV15Q => 768,
        EmbeddingModel::MultilingualE5Small => 384,
        EmbeddingModel::MultilingualE5Base => 768,
        EmbeddingModel::MultilingualE5Large => 1024,
        EmbeddingModel::MxbaiEmbedLargeV1 | EmbeddingModel::MxbaiEmbedLargeV1Q => 1024,
        EmbeddingModel::GTEBaseENV15 | EmbeddingModel::GTEBaseENV15Q => 768,
        EmbeddingModel::GTELargeENV15 | EmbeddingModel::GTELargeENV15Q => 1024,
        _ => DEFAULT_EMBEDDING_DIM, // Default fallback
    }
}
