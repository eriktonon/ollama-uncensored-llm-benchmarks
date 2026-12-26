use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum BenchError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse/serialize error in {context}: {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("Schema v2 validation failed: {0}")]
    Schema(String),

    #[error("Registry digest gate failed: {0}")]
    Registry(String),

    #[error("VRAM residency gate failed: {0}")]
    Residency(String),

    #[error("Roofline physics gate failed: {0}")]
    Roofline(String),

    #[error("OPSEC / Anti-PII fail-closed gate blocked content: {0}")]
    Opsec(String),

    #[error("HTTP request failed ({url}): {message}")]
    Http { url: String, message: String },

    #[error("GGUF v3 binary patch error: {0}")]
    Gguf(String),

    #[error("Environment variable '{0}' is not set or empty")]
    MissingEnv(String),
}

pub type Result<T> = std::result::Result<T, BenchError>;
