//! Document Indexer CLI - Index and query your documents using AI.

use clap::{Parser, Subcommand};
use document_indexer::{
    index_directory, Chunker, ChunkerConfig, DocumentExtractor, Embedder, RagPipeline, VectorStore,
};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use tracing_subscriber::EnvFilter;

const DEFAULT_DB_PATH: &str = ".document-index";

#[derive(Parser)]
#[command(name = "document-indexer")]
#[command(author, version, about = "Index documents and ask questions using AI", long_about = None)]
struct Cli {
    /// Path to the vector database
    #[arg(short, long, default_value = DEFAULT_DB_PATH)]
    database: PathBuf,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Index documents from a directory
    Index {
        /// Path to the directory containing documents
        path: PathBuf,

        /// Chunk size in characters
        #[arg(long, default_value = "1000")]
        chunk_size: usize,

        /// Overlap between chunks in characters
        #[arg(long, default_value = "200")]
        chunk_overlap: usize,

        /// Re-index documents that are already indexed
        #[arg(long)]
        force: bool,

        /// Embedding batch size (lower = less memory usage, use 1 for minimum)
        #[arg(long, default_value = "32")]
        batch_size: usize,

        /// Use streaming PDF extraction (constant memory, sequential)
        #[arg(long)]
        streaming: bool,
    },

    /// Ask a question about the indexed documents
    Ask {
        /// The question to ask
        question: String,

        /// Number of relevant chunks to retrieve
        #[arg(short = 'k', long, default_value = "5")]
        top_k: usize,

        /// OpenAI model to use
        #[arg(short, long, default_value = "gemini-3-pro-preview")]
        model: String,
    },

    /// Start an interactive chat session
    Chat {
        /// Number of relevant chunks to retrieve
        #[arg(short = 'k', long, default_value = "5")]
        top_k: usize,

        /// OpenAI model to use
        #[arg(short, long, default_value = "gemini-3-pro-preview")]
        model: String,
    },

    /// Summarize indexed documents
    Summarize {
        /// Specific document to summarize (optional)
        #[arg(short, long)]
        document: Option<String>,

        /// OpenAI model to use
        #[arg(short, long, default_value = "gemini-3-pro-preview")]
        model: String,
    },

    /// Explore topics and themes in the indexed documents
    Topics {
        /// OpenAI model to use
        #[arg(short, long, default_value = "gemini-3-pro-preview")]
        model: String,
    },

    /// Show statistics about the indexed documents
    Stats,

    /// Search for similar chunks (without LLM)
    Search {
        /// The search query
        query: String,

        /// Number of results to return
        #[arg(short = 'k', long, default_value = "10")]
        top_k: usize,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::from_default_env().add_directive("document_indexer=info".parse()?),
        )
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Index {
            path,
            chunk_size,
            chunk_overlap,
            force,
            batch_size,
            streaming,
        } => {
            cmd_index(&cli.database, &path, chunk_size, chunk_overlap, force, batch_size, streaming).await?;
        }

        Commands::Ask {
            question,
            top_k,
            model,
        } => {
            cmd_ask(&cli.database, &question, top_k, &model).await?;
        }

        Commands::Chat { top_k, model } => {
            cmd_chat(&cli.database, top_k, &model).await?;
        }

        Commands::Summarize { document, model } => {
            cmd_summarize(&cli.database, document.as_deref(), &model).await?;
        }

        Commands::Topics { model } => {
            cmd_topics(&cli.database, &model).await?;
        }

        Commands::Stats => {
            cmd_stats(&cli.database).await?;
        }

        Commands::Search { query, top_k } => {
            cmd_search(&cli.database, &query, top_k).await?;
        }
    }

    Ok(())
}

async fn cmd_index(
    db_path: &PathBuf,
    dir_path: &PathBuf,
    chunk_size: usize,
    chunk_overlap: usize,
    force: bool,
    batch_size: usize,
    streaming: bool,
) -> anyhow::Result<()> {
    println!("Initializing document indexer...");

    // Initialize components
    let extractor = if streaming {
        println!("  Using streaming PDF extraction (constant memory)");
        DocumentExtractor::new_streaming()
            .map_err(|e| anyhow::anyhow!("Failed to create extractor: {}", e))?
    } else {
        DocumentExtractor::new()
            .map_err(|e| anyhow::anyhow!("Failed to create extractor: {}", e))?
    };

    let chunker = Chunker::new(ChunkerConfig {
        chunk_size,
        chunk_overlap,
        min_chunk_size: 50,
    });

    println!("Loading embedding model (this may take a moment on first run)...");
    
    let mut embedder = Embedder::new()
        .map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?
        .with_batch_size(batch_size);

    println!("Opening vector database at: {}", db_path.display());
    let mut store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    println!("Indexing documents from: {}", dir_path.display());
    println!("Settings: chunk_size={}, overlap={}, batch_size={}, streaming={}",
             chunk_size, chunk_overlap, batch_size, streaming);
    println!();

    let stats = index_directory(dir_path, &mut store, &extractor, &chunker, &mut embedder, !force, batch_size)
        .await
        .map_err(|e| anyhow::anyhow!("Indexing failed: {}", e))?;

    println!();
    println!("{}", stats);

    // Try to create an index if we have enough data
    let total_chunks = store
        .count()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to count chunks: {}", e))?;

    println!("Total chunks in database: {}", total_chunks);

    if total_chunks >= 256 {
        println!("Creating vector index for faster searches...");
        if let Err(e) = store.create_index().await {
            println!("Warning: Could not create index: {}", e);
        } else {
            println!("Index created successfully.");
        }
    }

    Ok(())
}

async fn cmd_ask(db_path: &PathBuf, question: &str, top_k: usize, model: &str) -> anyhow::Result<()> {
    check_openai_key()?;

    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let embedder =
        Embedder::new().map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?;

    let pipeline = RagPipeline::new(store, embedder)
        .with_model(model)
        .with_top_k(top_k);

    println!("Searching for relevant information...\n");

    let answer = pipeline
        .ask(question)
        .await
        .map_err(|e| anyhow::anyhow!("Query failed: {}", e))?;

    println!("{}", answer);

    Ok(())
}

async fn cmd_chat(db_path: &PathBuf, top_k: usize, model: &str) -> anyhow::Result<()> {
    check_openai_key()?;

    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let chunk_count = store
        .count()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to count chunks: {}", e))?;

    if chunk_count == 0 {
        println!("No documents have been indexed yet. Use 'index' command first.");
        return Ok(());
    }

    let embedder =
        Embedder::new().map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?;

    let pipeline = RagPipeline::new(store, embedder)
        .with_model(model)
        .with_top_k(top_k);

    println!("Document Q&A Chat (type 'quit' to exit)");
    println!("Database: {} ({} chunks indexed)", db_path.display(), chunk_count);
    println!("Model: {}, Top-K: {}", model, top_k);
    println!();

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("> ");
        stdout.flush()?;

        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }

        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        if line.eq_ignore_ascii_case("quit") || line.eq_ignore_ascii_case("exit") {
            println!("Goodbye!");
            break;
        }

        if line.eq_ignore_ascii_case("help") {
            println!("Commands:");
            println!("  help     - Show this help");
            println!("  topics   - Explore topics in the documents");
            println!("  summary  - Get a summary of the documents");
            println!("  quit     - Exit the chat");
            println!("  <question> - Ask a question about the documents");
            println!();
            continue;
        }

        if line.eq_ignore_ascii_case("topics") {
            println!("\nExploring topics...\n");
            match pipeline.explore_topics().await {
                Ok(topics) => println!("{}\n", topics),
                Err(e) => println!("Error: {}\n", e),
            }
            continue;
        }

        if line.eq_ignore_ascii_case("summary") {
            println!("\nGenerating summary...\n");
            match pipeline.summarize(None).await {
                Ok(summary) => println!("{}\n", summary),
                Err(e) => println!("Error: {}\n", e),
            }
            continue;
        }

        println!("\nSearching...\n");
        match pipeline.ask(line).await {
            Ok(answer) => println!("{}\n", answer),
            Err(e) => println!("Error: {}\n", e),
        }
    }

    Ok(())
}

async fn cmd_summarize(
    db_path: &PathBuf,
    document: Option<&str>,
    model: &str,
) -> anyhow::Result<()> {
    check_openai_key()?;

    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let embedder =
        Embedder::new().map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?;

    let pipeline = RagPipeline::new(store, embedder).with_model(model);

    println!("Generating summary...\n");

    let summary = pipeline
        .summarize(document)
        .await
        .map_err(|e| anyhow::anyhow!("Summarization failed: {}", e))?;

    println!("{}", summary);

    Ok(())
}

async fn cmd_topics(db_path: &PathBuf, model: &str) -> anyhow::Result<()> {
    check_openai_key()?;

    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let embedder =
        Embedder::new().map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?;

    let pipeline = RagPipeline::new(store, embedder).with_model(model);

    println!("Exploring topics and themes...\n");

    let topics = pipeline
        .explore_topics()
        .await
        .map_err(|e| anyhow::anyhow!("Topic exploration failed: {}", e))?;

    println!("{}", topics);

    Ok(())
}

async fn cmd_stats(db_path: &PathBuf) -> anyhow::Result<()> {
    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let count = store
        .count()
        .await
        .map_err(|e| anyhow::anyhow!("Failed to count chunks: {}", e))?;

    println!("Database Statistics:");
    println!("  Path: {}", db_path.display());
    println!("  Total chunks: {}", count);

    if count == 0 {
        println!("\nNo documents have been indexed yet. Use 'index' command to add documents.");
    }

    Ok(())
}

async fn cmd_search(db_path: &PathBuf, query: &str, top_k: usize) -> anyhow::Result<()> {
    let store = VectorStore::new(db_path)
        .await
        .map_err(|e| anyhow::anyhow!("Failed to open database: {}", e))?;

    let mut embedder =
        Embedder::new().map_err(|e| anyhow::anyhow!("Failed to create embedder: {}", e))?;

    let query_embedding = embedder
        .embed_query(query)
        .map_err(|e| anyhow::anyhow!("Failed to embed query: {}", e))?;

    let results = store
        .search(&query_embedding, top_k)
        .await
        .map_err(|e| anyhow::anyhow!("Search failed: {}", e))?;

    if results.is_empty() {
        println!("No results found.");
        return Ok(());
    }

    println!("Search Results ({} matches):\n", results.len());

    for (i, result) in results.iter().enumerate() {
        let title = result
            .chunk
            .title
            .as_ref()
            .map(|t| t.as_str())
            .unwrap_or("Untitled");

        println!(
            "{}. {} (similarity: {:.3})",
            i + 1,
            title,
            result.similarity()
        );
        println!("   Source: {}", result.chunk.source_path);
        println!("   Content preview:");

        // Show first 200 chars of content
        let preview: String = result.chunk.content.chars().take(200).collect();
        for line in preview.lines().take(3) {
            println!("   > {}", line);
        }
        if result.chunk.content.len() > 200 {
            println!("   > ...");
        }
        println!();
    }

    Ok(())
}

fn check_openai_key() -> anyhow::Result<()> {
    if std::env::var("GEMINI_API_KEY").is_err() {
        anyhow::bail!(
            "GEMINI_API_KEY environment variable is not set.\n\
            Please set it to use AI-powered features:\n\
            export GEMINI_API_KEY='your-api-key'"
        );
    }
    Ok(())
}
