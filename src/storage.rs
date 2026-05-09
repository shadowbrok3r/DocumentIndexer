//! LanceDB vector storage module.

use crate::chunking::Chunk;
use crate::embedding::{EmbeddedChunk, DEFAULT_EMBEDDING_DIM};
use crate::error::{IndexerError, Result};
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator, StringArray,
    UInt32Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{connect, Connection, Table};
use std::path::Path;
use std::sync::Arc;

const TABLE_NAME: &str = "documents";

/// LanceDB vector store for document chunks.
pub struct VectorStore {
    connection: Connection,
    table: Option<Table>,
    embedding_dim: i32,
}

impl VectorStore {
    /// Open or create a vector store at the given path.
    pub async fn new<P: AsRef<Path>>(db_path: P) -> Result<Self> {
        Self::with_embedding_dim(db_path, DEFAULT_EMBEDDING_DIM as i32).await
    }

    /// Open or create a vector store with a specific embedding dimension.
    pub async fn with_embedding_dim<P: AsRef<Path>>(
        db_path: P,
        embedding_dim: i32,
    ) -> Result<Self> {
        let connection = connect(db_path.as_ref().to_str().unwrap())
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to connect to database: {}", e)))?;

        // Try to open existing table
        let table = match connection.open_table(TABLE_NAME).execute().await {
            Ok(t) => Some(t),
            Err(_) => None, // Table doesn't exist yet
        };

        Ok(Self {
            connection,
            table,
            embedding_dim,
        })
    }

    /// Get the schema for the documents table.
    fn schema(&self) -> Schema {
        Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("document_id", DataType::Utf8, false),
            Field::new("source_path", DataType::Utf8, false),
            Field::new("title", DataType::Utf8, true),
            Field::new("content", DataType::Utf8, false),
            Field::new("chunk_index", DataType::UInt32, false),
            Field::new("total_chunks", DataType::UInt32, false),
            Field::new("char_offset", DataType::UInt32, false),
            Field::new(
                "vector",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    self.embedding_dim,
                ),
                true,
            ),
        ])
    }

    /// Create the table if it doesn't exist.
    async fn ensure_table(&mut self) -> Result<()> {
        if self.table.is_some() {
            return Ok(());
        }

        let schema = Arc::new(self.schema());

        // Create an empty batch to initialize the table
        let empty_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(Vec::<String>::new())),
                Arc::new(StringArray::from(Vec::<String>::new())),
                Arc::new(StringArray::from(Vec::<String>::new())),
                Arc::new(StringArray::from(Vec::<Option<String>>::new())),
                Arc::new(StringArray::from(Vec::<String>::new())),
                Arc::new(UInt32Array::from(Vec::<u32>::new())),
                Arc::new(UInt32Array::from(Vec::<u32>::new())),
                Arc::new(UInt32Array::from(Vec::<u32>::new())),
                Arc::new(FixedSizeListArray::new(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    self.embedding_dim,
                    Arc::new(Float32Array::from(Vec::<f32>::new())),
                    None,
                )),
            ],
        )
        .map_err(|e| IndexerError::Database(format!("Failed to create schema: {}", e)))?;

        let batches = RecordBatchIterator::new(vec![Ok(empty_batch)], schema);

        let table = self
            .connection
            .create_table(TABLE_NAME, batches)
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to create table: {}", e)))?;

        self.table = Some(table);
        Ok(())
    }

    /// Add embedded chunks to the store.
    pub async fn add_chunks(&mut self, chunks: &[EmbeddedChunk]) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }

        self.ensure_table().await?;

        let schema = Arc::new(self.schema());

        // Build arrays for each field
        let ids: Vec<String> = chunks.iter().map(|c| c.chunk.id.clone()).collect();
        let doc_ids: Vec<String> = chunks.iter().map(|c| c.chunk.document_id.clone()).collect();
        let paths: Vec<String> = chunks.iter().map(|c| c.chunk.source_path.clone()).collect();
        let titles: Vec<Option<String>> = chunks.iter().map(|c| c.chunk.title.clone()).collect();
        let contents: Vec<String> = chunks.iter().map(|c| c.chunk.content.clone()).collect();
        let chunk_indices: Vec<u32> = chunks.iter().map(|c| c.chunk.chunk_index as u32).collect();
        let total_chunks: Vec<u32> = chunks.iter().map(|c| c.chunk.total_chunks as u32).collect();
        let char_offsets: Vec<u32> = chunks.iter().map(|c| c.chunk.char_offset as u32).collect();

        // Flatten embeddings into a single array
        let embeddings: Vec<f32> = chunks.iter().flat_map(|c| c.embedding.clone()).collect();
        let embedding_array = Float32Array::from(embeddings);

        let vector_array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            self.embedding_dim,
            Arc::new(embedding_array),
            None,
        );

        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(doc_ids)),
                Arc::new(StringArray::from(paths)),
                Arc::new(StringArray::from(titles)),
                Arc::new(StringArray::from(contents)),
                Arc::new(UInt32Array::from(chunk_indices)),
                Arc::new(UInt32Array::from(total_chunks)),
                Arc::new(UInt32Array::from(char_offsets)),
                Arc::new(vector_array),
            ],
        )
        .map_err(|e| IndexerError::Database(format!("Failed to create record batch: {}", e)))?;

        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);

        self.table
            .as_ref()
            .unwrap()
            .add(batches)
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to add chunks: {}", e)))?;

        Ok(())
    }

    /// Search for similar chunks using a query embedding.
    pub async fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        let table = self
            .table
            .as_ref()
            .ok_or_else(|| IndexerError::Database("Table not initialized".to_string()))?;

        let results = table
            .query()
            .nearest_to(query_embedding)
            .map_err(|e| IndexerError::Database(format!("Search query failed: {}", e)))?
            .limit(limit)
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Search execution failed: {}", e)))?;

        let batches: Vec<RecordBatch> = results
            .try_collect()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to collect results: {}", e)))?;

        let mut search_results = Vec::new();

        for batch in batches {
            let ids = batch
                .column_by_name("id")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| IndexerError::Database("Missing id column".to_string()))?;

            let doc_ids = batch
                .column_by_name("document_id")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| IndexerError::Database("Missing document_id column".to_string()))?;

            let paths = batch
                .column_by_name("source_path")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| IndexerError::Database("Missing source_path column".to_string()))?;

            let titles = batch
                .column_by_name("title")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| IndexerError::Database("Missing title column".to_string()))?;

            let contents = batch
                .column_by_name("content")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>())
                .ok_or_else(|| IndexerError::Database("Missing content column".to_string()))?;

            let distances = batch
                .column_by_name("_distance")
                .and_then(|c| c.as_any().downcast_ref::<Float32Array>());

            for i in 0..batch.num_rows() {
                let distance = distances.map(|d| d.value(i)).unwrap_or(0.0);

                search_results.push(SearchResult {
                    chunk: Chunk {
                        id: ids.value(i).to_string(),
                        document_id: doc_ids.value(i).to_string(),
                        source_path: paths.value(i).to_string(),
                        title: if titles.is_null(i) {
                            None
                        } else {
                            Some(titles.value(i).to_string())
                        },
                        content: contents.value(i).to_string(),
                        chunk_index: 0, // Not critical for search results
                        total_chunks: 0,
                        char_offset: 0,
                    },
                    distance,
                });
            }
        }

        Ok(search_results)
    }

    /// Get the number of chunks in the store.
    pub async fn count(&self) -> Result<usize> {
        let table = match &self.table {
            Some(t) => t,
            None => return Ok(0),
        };

        let count = table
            .count_rows(None)
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to count rows: {}", e)))?;

        Ok(count)
    }

    /// Check if a document has already been indexed.
    pub async fn is_document_indexed(&self, source_path: &str) -> Result<bool> {
        let table = match &self.table {
            Some(t) => t,
            None => return Ok(false),
        };

        let filter = format!("source_path = '{}'", source_path.replace("'", "''"));

        let results = table
            .query()
            .only_if(filter)
            .limit(1)
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Query failed: {}", e)))?;

        let batches: Vec<RecordBatch> = results
            .try_collect()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to collect results: {}", e)))?;

        Ok(batches.iter().map(|b| b.num_rows()).sum::<usize>() > 0)
    }

    /// Delete all chunks from a specific document.
    pub async fn delete_document(&mut self, source_path: &str) -> Result<()> {
        let table = match &mut self.table {
            Some(t) => t,
            None => return Ok(()),
        };

        let filter = format!("source_path = '{}'", source_path.replace("'", "''"));

        table
            .delete(&filter)
            .await
            .map_err(|e| IndexerError::Database(format!("Delete failed: {}", e)))?;

        Ok(())
    }

    /// Create a vector index for faster searches.
    pub async fn create_index(&self) -> Result<()> {
        let table = self
            .table
            .as_ref()
            .ok_or_else(|| IndexerError::Database("Table not initialized".to_string()))?;

        // Only create index if we have enough data
        let count = self.count().await?;
        if count < 256 {
            tracing::info!(
                "Skipping index creation: need at least 256 rows, have {}",
                count
            );
            return Ok(());
        }

        table
            .create_index(&["vector"], lancedb::index::Index::Auto)
            .execute()
            .await
            .map_err(|e| IndexerError::Database(format!("Failed to create index: {}", e)))?;

        Ok(())
    }
}

/// A search result with distance score.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub chunk: Chunk,
    pub distance: f32,
}

impl SearchResult {
    /// Convert distance to a similarity score (0-1 range, higher is better).
    pub fn similarity(&self) -> f32 {
        // For L2 distance, convert to similarity
        1.0 / (1.0 + self.distance)
    }
}
