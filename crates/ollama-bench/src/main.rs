use clap::{Parser, Subcommand};
use ollama_bench::compile::compile_repository;
use ollama_bench::error::{BenchError, Result};
use ollama_bench::gguf::patch_gguf_with_output;
use ollama_bench::migrate::migrate_v1_datasets;
use ollama_bench::runner::{execute_local_benchmark_to_dir, RunOptions};
use ollama_bench::schema::{CatalogFileV2, GpuSpecV2};
use ollama_bench::verify::verify_run_payload;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Debug, Parser)]
#[command(
    name = "ollama-bench",
    version,
    about = "Pure-Rust Schema v2 compiler, 5-gate CI verifier, Dual-Theme SVG engine, local runner & GGUF v3 THINK_LEN=0 patcher"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Migrate legacy v1 datasets into normalized Schema v2 files and purge duplicated master_benchmark_* snapshots
    MigrateV1 {
        #[arg(long, default_value = ".")]
        repo_root: PathBuf,

        #[arg(long, default_value_t = false)]
        keep_legacy: bool,
    },

    /// Deterministically compile CanonicalBundleV2 JSON, flat CSV, 8 Dual-Theme Camo-safe SVGs, and 1280x640 OG card
    Compile {
        #[arg(long, default_value = ".")]
        repo_root: PathBuf,

        /// Optional mirror copy to web/public/data/benchmarks.canonical.v2.json
        #[arg(long, default_value_t = false)]
        sync_web: bool,
    },

    /// Execute all 5 CI verification gates (Schema v2, Registry SHA-256, /api/ps Residency, Roofline 1.15x, Fail-Closed OPSEC)
    Verify {
        /// Path to BenchmarkRunV2 JSON file (optional if positional [FILES]... or --from-env is used)
        #[arg(long)]
        file: Option<PathBuf>,

        /// Positional BenchmarkRunV2 JSON file paths (e.g. `data/runs/community/*.json`)
        #[arg(value_name = "FILES")]
        files: Vec<PathBuf>,

        /// Read raw JSON or Markdown Issue payload from an environment variable
        #[arg(long, conflicts_with_all = ["file", "files"])]
        from_env: Option<String>,

        /// Repository root locating data/catalog/models.v2.json and data/schema/gpu_specs.v2.json
        #[arg(long, default_value = ".")]
        repo_root: PathBuf,

        /// Live-check verified_gguf_sha256 against https://registry.ollama.ai/v2/eriktonon/<repo>/manifests/<tag>
        #[arg(long, default_value_t = false)]
        check_registry: bool,

        /// Write verified run into content-addressed inbox <dir>/<sha256_12>.json
        #[arg(long)]
        write_inbox: Option<PathBuf>,
    },

    /// Benchmark an installed eriktonon/* model on local Ollama and print a pre-filled GitHub Issue submission URL
    Run {
        /// Model tag (`eriktonon/<repo>:<tag>`) passed via --model
        #[arg(long = "model", conflicts_with = "model_pos")]
        model: Option<String>,

        /// Positional model tag (`eriktonon/<repo>:<tag>`)
        #[arg(value_name = "MODEL")]
        model_pos: Option<String>,

        #[arg(long, default_value = "http://127.0.0.1:11434")]
        ollama_url: String,

        #[arg(long)]
        gpu_id: Option<String>,

        #[arg(long, default_value_t = 8192)]
        num_ctx: u32,

        /// Explicit output file path for the generated BenchmarkRunV2 JSON
        #[arg(long, conflicts_with = "out_dir")]
        output: Option<PathBuf>,

        /// Output directory where content-addressed `<sha256_12>.json` will be written
        #[arg(long)]
        out_dir: Option<PathBuf>,

        #[arg(long, default_value = ".")]
        repo_root: PathBuf,
    },

    /// Pure-Rust GGUF v3 binary header parser & byte-length-preserving THINK_LEN=0 patcher
    PatchGguf {
        /// Input GGUF v3 file path via --input
        #[arg(long = "input", conflicts_with = "input_pos")]
        input: Option<PathBuf>,

        /// Positional input GGUF v3 file path
        #[arg(value_name = "INPUT")]
        input_pos: Option<PathBuf>,

        /// Optional output GGUF file path (copies input to output before applying THINK_LEN=0 patch)
        #[arg(long, short = 'o', conflicts_with = "in_place")]
        output: Option<PathBuf>,

        /// Explicitly patch the input GGUF v3 header in-place
        #[arg(long, default_value_t = false, conflicts_with = "output")]
        in_place: bool,

        /// Audit GGUF v3 header and simulate THINK_LEN=0 patch without modifying bytes on disk
        #[arg(long, default_value_t = false)]
        dry_run: bool,
    },
}

fn main() -> ExitCode {
    match try_main() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("[ERROR] {err}");
            ExitCode::FAILURE
        }
    }
}

fn try_main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::MigrateV1 {
            repo_root,
            keep_legacy,
        } => {
            let rep = migrate_v1_datasets(&repo_root, keep_legacy)?;
            println!(
                "[OK] Migrated Schema v2: {} models ({} LLM/VLM + {} DiT), {} official runs, {} RouterBench entries, {} routing presets (removed {} legacy files)",
                rep.catalog_models,
                rep.llm_vlm_models,
                rep.dit_models,
                rep.official_runs,
                rep.routerbench_models,
                rep.routing_presets,
                rep.deleted_legacy_files.len()
            );
        }
        Commands::Compile {
            repo_root,
            sync_web,
        } => {
            let rep = compile_repository(&repo_root, sync_web)?;
            println!(
                "[OK] Compiled {} ({:.1} KB, {} models, {} runs) + {} & {} visual assets",
                rep.canonical_json_path.display(),
                rep.canonical_bytes as f64 / 1024.0,
                rep.total_models,
                rep.total_runs,
                rep.flat_csv_path.display(),
                rep.generated_assets.len()
            );
        }
        Commands::Verify {
            file,
            files,
            from_env,
            repo_root,
            check_registry,
            write_inbox,
        } => {
            // Fail closed if data/schema/gpu_specs.v2.json or data/catalog/models.v2.json is missing.
            let gpu_specs_path = repo_root.join("data/schema/gpu_specs.v2.json");
            let gpu_raw = fs::read_to_string(&gpu_specs_path).map_err(|source| BenchError::Io {
                path: gpu_specs_path,
                source,
            })?;
            let gpu_specs: Vec<GpuSpecV2> =
                serde_json::from_str(&gpu_raw).map_err(|source| BenchError::Json {
                    context: "gpu_specs.v2.json".to_string(),
                    source,
                })?;
            if gpu_specs.is_empty() {
                return Err(BenchError::Schema(
                    "data/schema/gpu_specs.v2.json cannot be empty".to_string(),
                ));
            }

            let catalog_path = repo_root.join("data/catalog/models.v2.json");
            let catalog_raw =
                fs::read_to_string(&catalog_path).map_err(|source| BenchError::Io {
                    path: catalog_path,
                    source,
                })?;
            let catalog: CatalogFileV2 =
                serde_json::from_str(&catalog_raw).map_err(|source| BenchError::Json {
                    context: "models.v2.json".to_string(),
                    source,
                })?;
            if catalog.models.is_empty() {
                return Err(BenchError::Schema(
                    "data/catalog/models.v2.json cannot be empty".to_string(),
                ));
            }

            let mut payloads: Vec<String> = Vec::new();
            if let Some(env_name) = from_env {
                let val = std::env::var(&env_name)
                    .ok()
                    .filter(|v| !v.trim().is_empty())
                    .ok_or(BenchError::MissingEnv(env_name))?;
                payloads.push(val);
            } else {
                let mut all_paths = Vec::with_capacity(files.len() + usize::from(file.is_some()));
                if let Some(single) = file {
                    all_paths.push(single);
                }
                all_paths.extend(files);
                if all_paths.is_empty() {
                    return Err(BenchError::Schema(
                        "Either --file <path>, positional <FILES>..., or --from-env <VAR> must be provided to `verify`"
                            .to_string(),
                    ));
                }
                for p in all_paths {
                    let raw = fs::read_to_string(&p)
                        .map_err(|source| BenchError::Io { path: p, source })?;
                    payloads.push(raw);
                }
            }

            for raw_payload in &payloads {
                let rep = verify_run_payload(
                    raw_payload,
                    Some(catalog.models.as_slice()),
                    &gpu_specs,
                    check_registry,
                    write_inbox.as_deref(),
                )?;

                println!(
                    "[VERIFY PASS] run_id={} model={} gpu={:?} ceiling_tok_s={:?} sha256_12={}",
                    rep.run_id,
                    rep.model_id,
                    rep.matched_gpu_id,
                    rep.ceiling_tok_s.map(|c| format!("{c:.1}")),
                    rep.content_sha256_12
                );
                if let Some(inbox_path) = rep.written_inbox_path {
                    println!("[INBOX WRITTEN] {}", inbox_path.display());
                }
            }
        }
        Commands::Run {
            model,
            model_pos,
            ollama_url,
            gpu_id,
            num_ctx,
            output,
            out_dir,
            repo_root,
        } => {
            let resolved_model = model.or(model_pos).ok_or_else(|| {
                BenchError::Schema(
                    "Model tag required: pass `ollama-bench run <MODEL>` or `ollama-bench run --model <MODEL>`"
                        .to_string(),
                )
            })?;
            let outcome = execute_local_benchmark_to_dir(
                &RunOptions {
                    repo_root: &repo_root,
                    model_id: &resolved_model,
                    ollama_url: &ollama_url,
                    gpu_id: gpu_id.as_deref(),
                    num_ctx,
                    output_path: output.as_deref(),
                },
                out_dir.as_deref(),
            )?;
            println!(
                "[BENCHMARK COMPLETE] {} on {} -> avg {:.2} tok/s (peak {:.2} tok/s, residency={}, probes={}/{})",
                outcome.run.model_id,
                outcome.run.gpu_sku,
                outcome.run.avg_decode_tok_s,
                outcome.run.peak_decode_tok_s,
                outcome.run.residency_mode.as_str(),
                outcome.probes_passed,
                outcome.probes_total
            );
            println!("[SAVED] {}", outcome.output_file.display());
            println!("[SUBMIT ISSUE URL]\n{}", outcome.issue_url);
        }
        Commands::PatchGguf {
            input,
            input_pos,
            output,
            in_place,
            dry_run,
        } => {
            let resolved_input = input.or(input_pos).ok_or_else(|| {
                BenchError::Gguf(
                    "Input GGUF path required: pass `ollama-bench patch-gguf --input <FILE>` or positional `<INPUT>`"
                        .to_string(),
                )
            })?;
            let target_display = if dry_run {
                resolved_input.display().to_string()
            } else {
                output
                    .as_deref()
                    .unwrap_or(&resolved_input)
                    .display()
                    .to_string()
            };
            let audit =
                patch_gguf_with_output(&resolved_input, output.as_deref(), in_place, dry_run)?;
            println!(
                "[GGUF v{} AUDIT] file={} tensors={} kvs={} offset={} slen={} pattern={} modified={} dry_run={}",
                audit.version,
                target_display,
                audit.tensor_count,
                audit.kv_count,
                audit.template_offset,
                audit.template_byte_len,
                audit.pattern_applied,
                audit.modified,
                audit.dry_run
            );
            println!("  before_sha256: {}", audit.before_sha256);
            println!("  after_sha256 : {}", audit.after_sha256);
        }
    }
    Ok(())
}
