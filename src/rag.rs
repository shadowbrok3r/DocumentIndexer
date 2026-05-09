//! RAG (Retrieval-Augmented Generation) pipeline using Rig.

use crate::embedding::Embedder;
use crate::error::{IndexerError, Result};
use crate::storage::{SearchResult, VectorStore};
use rig::client::{CompletionClient, ProviderClient};
use rig::completion::Prompt;
use rig::providers::gemini;
use std::sync::Mutex;

/// RAG pipeline for document Q&A.
pub struct RagPipeline {
    store: VectorStore,
    embedder: Mutex<Embedder>,
    gemini_client: gemini::Client,
    model: String,
    top_k: usize,
}

impl RagPipeline {
    /// Create a new RAG pipeline.
    pub fn new(store: VectorStore, embedder: Embedder) -> Self {
        let gemini_client = gemini::Client::from_env().expect("Failed to create Gemini client");

        Self {
            store,
            embedder: Mutex::new(embedder),
            gemini_client,
            model: "gemini-3-pro-preview".to_string(),
            top_k: 5,
        }
    }

    /// Set the OpenAI model to use.
    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_string();
        self
    }

    /// Set the number of chunks to retrieve.
    pub fn with_top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Ask a question about the indexed documents.
    pub async fn ask(&self, question: &str) -> Result<Answer> {
        // Generate embedding for the question
        let query_embedding = {
            let mut embedder = self.embedder.lock().unwrap();
            embedder.embed_query(question)?
        };

        // Search for relevant chunks
        let results = self.store.search(&query_embedding, self.top_k).await?;

        if results.is_empty() {
            return Ok(Answer {
                response: "I couldn't find any relevant information in the indexed documents."
                    .to_string(),
                sources: vec![],
            });
        }

        // Build context from retrieved chunks
        let context = self.build_context(&results);

        // Create the prompt
        let prompt = format!(
            r#"You are a helpful assistant that answers questions based on the provided document context.
Use ONLY the information from the context below to answer the question. If the answer cannot be found in the context, say so.
Be concise but thorough in your answer. Cite the source documents when possible.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"#
        );

        // Call the LLM
        let agent = self.gemini_client.agent(&self.model).build();

        let response: String = agent
            .prompt(&prompt)
            .await
            .map_err(|e| IndexerError::Llm(format!("LLM call failed: {}", e)))?;

        // Extract unique sources
        let sources: Vec<Source> = results
            .iter()
            .map(|r| Source {
                path: r.chunk.source_path.clone(),
                title: r.chunk.title.clone(),
                relevance: r.similarity(),
            })
            .fold(Vec::new(), |mut acc, source| {
                if !acc.iter().any(|s: &Source| s.path == source.path) {
                    acc.push(source);
                }
                acc
            });

        Ok(Answer { response, sources })
    }

    /// Summarize a specific document or all indexed documents.
    pub async fn summarize(&self, source_path: Option<&str>) -> Result<String> {
        // For document-specific summarization, we'd need to retrieve all chunks
        // For now, we'll use a general query approach
        let query = match source_path {
            Some(path) => format!(
                "Provide a comprehensive summary of the document: {}",
                path
            ),
            None => "Provide a comprehensive summary of all the indexed documents, highlighting the main topics and key information.".to_string(),
        };

        // Use a dummy embedding to get random sample if no specific query
        let query_embedding = {
            let mut embedder = self.embedder.lock().unwrap();
            embedder.embed_query(&query)?
        };
        let results = self.store.search(&query_embedding, 20).await?;

        if results.is_empty() {
            return Ok("No documents have been indexed yet.".to_string());
        }

        let context = self.build_context(&results);

        let prompt = format!(
            r#"You are a helpful assistant that summarizes documents.
Based on the following document excerpts, provide a comprehensive summary.
Identify the main topics, key points, and important details.

DOCUMENT EXCERPTS:
{context}

SUMMARY:"#
        );

        let agent = self.gemini_client.agent(&self.model).build();

        let response: String = agent
            .prompt(&prompt)
            .await
            .map_err(|e| IndexerError::Llm(format!("LLM call failed: {}", e)))?;

        Ok(response)
    }

    /// Get related topics or concepts from the indexed documents.
    pub async fn explore_topics(&self) -> Result<String> {
        let query_embedding = {
            let mut embedder = self.embedder.lock().unwrap();
            embedder.embed_query("main topics themes concepts subjects")?
        };
        let results = self.store.search(&query_embedding, 30).await?;

        if results.is_empty() {
            return Ok("No documents have been indexed yet.".to_string());
        }

        let context = self.build_context(&results);

        let prompt = format!(
            r#"You are a helpful assistant that analyzes documents.
Based on the following document excerpts, identify and list the main topics, themes, and concepts covered.
Organize them by category if possible.

DOCUMENT EXCERPTS:
{context}

TOPICS AND THEMES:"#
        );

        let agent = self.gemini_client.agent(&self.model).build();

        let response: String = agent
            .prompt(&prompt)
            .await
            .map_err(|e| IndexerError::Llm(format!("LLM call failed: {}", e)))?;

        Ok(response)
    }

    /// Build context string from search results.
    fn build_context(&self, results: &[SearchResult]) -> String {
        results
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let source = r
                    .chunk
                    .title
                    .as_ref()
                    .map(|t| t.as_str())
                    .unwrap_or(&r.chunk.source_path);
                format!(
                    "[{}] Source: {}\n{}\n",
                    i + 1,
                    source,
                    r.chunk.content
                )
            })
            .collect::<Vec<_>>()
            .join("\n---\n")
    }

    /// Get access to the underlying store for stats.
    pub fn store(&self) -> &VectorStore {
        &self.store
    }
}

/// An answer from the RAG pipeline.
#[derive(Debug)]
pub struct Answer {
    pub response: String,
    pub sources: Vec<Source>,
}

/// A source document reference.
#[derive(Debug)]
pub struct Source {
    pub path: String,
    pub title: Option<String>,
    pub relevance: f32,
}

impl std::fmt::Display for Answer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.response)?;

        if !self.sources.is_empty() {
            writeln!(f, "\nSources:")?;
            for source in &self.sources {
                let name = source.title.as_ref().map(|t| t.as_str()).unwrap_or(&source.path);
                writeln!(f, "  - {} (relevance: {:.2})", name, source.relevance)?;
            }
        }

        Ok(())
    }
}
