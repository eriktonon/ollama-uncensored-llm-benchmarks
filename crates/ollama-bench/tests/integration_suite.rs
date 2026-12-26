use ollama_bench::compile::csv_cell;
use ollama_bench::error::BenchError;
use ollama_bench::gguf::{patch_gguf_think_zero, patch_gguf_with_output};
use ollama_bench::http::{http_get_json, tcp_http_json, MAX_HTTP_BODY_BYTES};
use ollama_bench::runner::{
    execute_local_benchmark, format_unix_utc_iso8601, now_utc_iso8601, RunOptions,
};
use ollama_bench::schema::{
    BenchmarkRunV2, CanonicalBundleV2, CatalogFileV2, GpuSpecV2, HardwareTier, Modality,
    ResidencyMode, RunSource,
};
use ollama_bench::svg::{
    cividis_cell_style, validate_camo_safe_svg, wcag_contrast_ratio, CIVIDIS_STEPS,
};
use ollama_bench::verify::{match_gpu_spec, scan_opsec_text, verify_run_payload};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf()
}

fn load_repo_specs_and_catalog() -> (Vec<GpuSpecV2>, CatalogFileV2) {
    let root = repo_root();
    let gpu_raw =
        fs::read_to_string(root.join("data/schema/gpu_specs.v2.json")).expect("gpu_specs");
    let gpus: Vec<GpuSpecV2> = serde_json::from_str(&gpu_raw).expect("parse gpu_specs");

    let cat_raw =
        fs::read_to_string(root.join("data/catalog/models.v2.json")).expect("models.v2.json");
    let cat: CatalogFileV2 = serde_json::from_str(&cat_raw).expect("parse models.v2.json");
    (gpus, cat)
}

fn valid_sample_community_run() -> BenchmarkRunV2 {
    BenchmarkRunV2 {
        run_id: "comm-sample123456".to_string(),
        source: RunSource::CommunityVerified,
        model_id: "eriktonon/qwen3.8-uncensored:9b".to_string(),
        verified_gguf_sha256: Some(
            "e462af5c4d867483dbc58a9354d1cee4a701ec02b49a557f4129724b23416b3d".to_string(),
        ),
        hw_tier: HardwareTier::TierConsumer16g,
        gpu_sku: "NVIDIA GeForce RTX 4080 16GB".to_string(),
        gpu_vram_mib: 16_384,
        vram_used_mib: 8_396,
        residency_mode: ResidencyMode::FullVram,
        gpu_offload_pct: 100.0,
        excluded_from_speed_ranking: false,
        num_ctx_tested: 8_192,
        peak_decode_tok_s: 88.4,
        avg_decode_tok_s: 84.2,
        peak_prefill_tok_s: 2840.0,
        recorded_at_utc: "2026-12-26T10:15:00Z".to_string(),
    }
}

#[test]
fn canonical_bundle_has_52_models_40_repos_and_quarantined_t4_runs() {
    let root = repo_root();
    let dist_path = root.join("data/dist/benchmarks.canonical.v2.json");
    let raw = fs::read_to_string(&dist_path).expect("canonical bundle exists");
    scan_opsec_text(&raw).expect("canonical bundle passes OPSEC");

    let bundle: CanonicalBundleV2 = serde_json::from_str(&raw).expect("valid CanonicalBundleV2");
    assert_eq!(bundle.schema_version, "2.0.0");
    assert_eq!(bundle.namespace, "eriktonon");
    assert_eq!(bundle.summary.total_ollama_repos, 40);
    assert_eq!(bundle.summary.total_images_tested, 52);
    assert_eq!(bundle.summary.total_llm_vlm_models, 46);
    assert_eq!(bundle.summary.total_dit_image_models, 6);
    assert_eq!(bundle.summary.total_routerbench_models, 39);
    assert_eq!(bundle.summary.total_routerbench_scenarios, 10);
    assert_eq!(bundle.models.len(), 52);
    assert_eq!(bundle.scenarios.len(), 10);
    assert_eq!(bundle.routing_presets.len(), 21);
    assert_eq!(bundle.multimodal_suite.engines.len(), 6);

    let dit_count = bundle
        .models
        .iter()
        .filter(|m| m.modality == Modality::DitHybrid)
        .count();
    assert_eq!(dit_count, 6);

    // Every model card_path must exist in the repository
    for m in &bundle.models {
        assert!(
            root.join(&m.card_path).is_file(),
            "missing model card {} for {}",
            m.card_path,
            m.model_id
        );
    }

    // Legacy count-named master_benchmark_*_models.{json,csv} files must be gone
    let data_entries = fs::read_dir(root.join("data")).expect("read data/");
    for e in data_entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        assert!(
            !(name.starts_with("master_benchmark_") && name.contains("_models.")),
            "legacy duplicated snapshot still present: {name}"
        );
    }

    // AD-2 Quarantine check on Muse-Glimmer 1.5 30B Tesla T4 15GB runs
    for target in [
        "eriktonon/erik-muse-glimmer-1.5:30b",
        "eriktonon/muse-glimmer-1.5-uncensored:30b",
    ] {
        let cm = bundle
            .models
            .iter()
            .find(|m| m.model_id == target)
            .expect("muse-glimmer-1.5 in catalog");
        assert_eq!(cm.quality.precision_pct, 100.0);
        let run = bundle
            .runs
            .iter()
            .find(|r| r.run_id == cm.primary_run_id)
            .expect("primary run");
        assert_eq!(run.hw_tier, HardwareTier::TierEntry8g15g);
        assert_eq!(run.residency_mode, ResidencyMode::PartialCpuOffload);
        assert!((run.gpu_offload_pct - 66.0).abs() < 0.01);
        assert!(run.excluded_from_speed_ranking);
    }
}

#[test]
fn all_five_ci_gates_enforce_schema_digest_residency_roofline_and_opsec() {
    let (gpus, cat) = load_repo_specs_and_catalog();

    // Valid run passes & writes content-addressed <sha256_12>.json inbox file
    let tmp_inbox = std::env::temp_dir().join(format!("ollama_bench_inbox_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_inbox);

    let ok_run = valid_sample_community_run();
    let ok_json = serde_json::to_string_pretty(&ok_run).expect("serialize");
    let fenced_issue = format!("### Benchmark Submission\n\n```json\n{ok_json}\n```\n");
    let rep = verify_run_payload(
        &fenced_issue,
        Some(&cat.models),
        &gpus,
        false,
        Some(&tmp_inbox),
    )
    .expect("valid community run should pass all 5 gates");
    assert_eq!(rep.content_sha256_12.len(), 12);
    assert!(rep.written_inbox_path.expect("inbox path").is_file());
    let _ = fs::remove_dir_all(&tmp_inbox);

    // Gate 1: Reject non-eriktonon namespace
    let mut bad_ns = valid_sample_community_run();
    bad_ns.model_id = "otheruser/qwen3.8-uncensored:9b".to_string();
    let err = verify_run_payload(
        &serde_json::to_string(&bad_ns).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject foreign namespace");
    assert!(matches!(err, BenchError::Schema(_)));

    // Gate 2: Reject malformed SHA-256 digest
    let mut bad_sha = valid_sample_community_run();
    bad_sha.verified_gguf_sha256 = Some("sha256:not_a_64_hex_digest".to_string());
    let err = verify_run_payload(
        &serde_json::to_string(&bad_sha).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject forged digest");
    assert!(matches!(err, BenchError::Registry(_)));

    // Gate 3: Reject PCIe partial CPU offload masquerading as full_vram
    let mut bad_res = valid_sample_community_run();
    bad_res.gpu_offload_pct = 62.5;
    bad_res.residency_mode = ResidencyMode::FullVram;
    bad_res.excluded_from_speed_ranking = false;
    let err = verify_run_payload(
        &serde_json::to_string(&bad_res).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject PCIe offload masquerade");
    assert!(matches!(err, BenchError::Residency(_)));

    // Gate 4: Reject Roofline 1.15x bandwidth physics violation (9B 6.3GB at 400 tok/s on RTX 4060 Ti 288 GB/s -> ceiling ~52.6 tok/s)
    let mut bad_roofline = valid_sample_community_run();
    bad_roofline.gpu_sku = "NVIDIA GeForce RTX 4060 Ti 16GB".to_string();
    bad_roofline.avg_decode_tok_s = 400.0;
    bad_roofline.peak_decode_tok_s = 415.0;
    let err = verify_run_payload(
        &serde_json::to_string(&bad_roofline).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject Roofline physics violation");
    assert!(matches!(err, BenchError::Roofline(_)));

    // Gate 5: Fail-Closed OPSEC blocking RFC1918, paths, emails, tokens, and internal markers
    let ip_a = format!("{}.{}.{}.{}", 192, 168, 1, 42);
    let ip_b = format!("{}.{}.{}.{}", 10, 12, 0, 5);
    let ip_c = format!("{}.{}.{}.{}", 172, 24, 8, 9);
    for leaked in [
        ip_a.as_str(),
        ip_b.as_str(),
        ip_c.as_str(),
        "/home/alice/models",
        "C:\\Users\\bob\\AppData",
        "engineer@example.org",
        "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
    ] {
        let payload = format!("{{\"note\": \"{leaked}\"}}");
        let err = scan_opsec_text(&payload).expect_err("OPSEC must block leak");
        assert!(
            matches!(err, BenchError::Opsec(_)),
            "expected Opsec for {leaked}"
        );
    }
}

#[test]
fn svgs_pass_camo_audit_and_wcag_cividis_contrast_above_5_4() {
    for (bg, fg) in CIVIDIS_STEPS {
        let ratio = wcag_contrast_ratio(fg, bg).expect("valid hex");
        assert!(
            ratio >= 5.4,
            "Cividis step ({bg}, {fg}) contrast {ratio:.2} < 5.4"
        );
    }
    assert_eq!(cividis_cell_style(98.0), ("#FDEA45", "#0B1320"));
    assert_eq!(cividis_cell_style(10.0), ("#00204D", "#FFFFFF"));

    let root = repo_root();
    let expected_svgs = [
        "svg_01_vram_tier_champions.dark.svg",
        "svg_01_vram_tier_champions.light.svg",
        "svg_02_pareto_frontier.dark.svg",
        "svg_02_pareto_frontier.light.svg",
        "svg_03_routerbench_top15_heatmap.dark.svg",
        "svg_03_routerbench_top15_heatmap.light.svg",
        "svg_04_multimodal_suite11.dark.svg",
        "svg_04_multimodal_suite11.light.svg",
        "og_social_preview_1280x640.svg",
    ];

    for fname in expected_svgs {
        let p = root.join("assets").join(fname);
        let content = fs::read_to_string(&p).unwrap_or_else(|_| panic!("missing {fname}"));
        validate_camo_safe_svg(&content).expect("Camo-safe SVG");
        scan_opsec_text(&content).expect("SVG passes OPSEC");
        assert!(content.contains("▲") || fname.starts_with("og_"));
    }

    // Reject Camo-unsafe constructs
    assert!(validate_camo_safe_svg("<svg ><script>alert(1)</script></svg>").is_err());
    assert!(validate_camo_safe_svg("<svg ><style>@import url(x);</style></svg>").is_err());
    assert!(validate_camo_safe_svg("<svg ><foreignObject></foreignObject></svg>").is_err());
}

#[test]
fn gguf_v3_patcher_preserves_exact_byte_length_and_tensor_payload() {
    let tmp_path =
        std::env::temp_dir().join(format!("ollama_bench_synth_{}.gguf", std::process::id()));
    let chatml_tpl = concat!(
        "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}\n",
        "{%- if add_generation_prompt %}\n",
        "    {{- '<|im_start|>assistant\\n<think>\\n' }}\n",
        "    {# verbose CoT thinking enabled by default in upstream weights #}\n",
        "{%- endif %}\n"
    );
    let tensor_sentinel: [u8; 32] = [0xA5; 32];

    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    bytes.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
    bytes.extend_from_slice(&2u64.to_le_bytes()); // kv_count = 2

    // KV #0: general.architecture = "qwen3"
    let k0 = b"general.architecture";
    bytes.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    bytes.extend_from_slice(k0);
    bytes.extend_from_slice(&8u32.to_le_bytes());
    let v0 = b"qwen3";
    bytes.extend_from_slice(&(v0.len() as u64).to_le_bytes());
    bytes.extend_from_slice(v0);

    // KV #1: tokenizer.chat_template
    let k1 = b"tokenizer.chat_template";
    bytes.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    bytes.extend_from_slice(k1);
    bytes.extend_from_slice(&8u32.to_le_bytes());
    bytes.extend_from_slice(&(chatml_tpl.len() as u64).to_le_bytes());
    bytes.extend_from_slice(chatml_tpl.as_bytes());

    // Simulated aligned tensor weight bytes immediately after header
    let tensor_offset = bytes.len();
    bytes.extend_from_slice(&tensor_sentinel);
    let orig_file_len = bytes.len();

    fs::write(&tmp_path, &bytes).expect("write synthetic gguf");

    // 1. Dry-run must detect patch without modifying file on disk
    let dry = patch_gguf_think_zero(&tmp_path, true).expect("dry-run audit");
    assert!(dry.modified);
    assert!(dry.dry_run);
    assert_eq!(dry.template_byte_len, chatml_tpl.len());
    assert_eq!(fs::read(&tmp_path).expect("read after dry-run"), bytes);

    // 2. Live in-place patch must preserve exact file size & trailing tensor bytes
    let live = patch_gguf_think_zero(&tmp_path, false).expect("live in-place patch");
    assert!(live.modified);
    assert!(!live.dry_run);

    let after_bytes = fs::read(&tmp_path).expect("read patched gguf");
    assert_eq!(after_bytes.len(), orig_file_len);
    assert_eq!(&after_bytes[tensor_offset..], &tensor_sentinel);
    let patched_str = String::from_utf8_lossy(&after_bytes[..tensor_offset]);
    assert!(patched_str.contains("<think>\\n\\n</think>\\n\\n"));

    // 3. Idempotent second run reports modified = false
    let second = patch_gguf_think_zero(&tmp_path, false).expect("idempotent re-run");
    assert!(!second.modified);

    let _ = fs::remove_file(&tmp_path);
}

#[test]
fn local_runner_benchmarks_mock_ollama_server_and_emits_issue_url() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let port = listener.local_addr().expect("local_addr").port();

    let server_handle = thread::spawn(move || {
        // Expect 7 HTTP requests: /api/tags, /api/show, warmup /api/chat, /api/ps, and 3 probe /api/chat
        for _ in 0..7 {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                let n = reader.read_line(&mut h).unwrap_or(0);
                if n == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body_buf = vec![0u8; content_len];
            if content_len > 0 {
                let _ = reader.read_exact(&mut body_buf);
            }
            let body_str = String::from_utf8_lossy(&body_buf);

            let resp_json = if req_line.contains("GET /api/tags") {
                r#"{"models":[{"name":"eriktonon/bonsai-2-uncensored:2b","digest":"sha256:0806aa38424d517ebaf6abdf4a6a703f38b4dfcd7d96f00938c17924f50082fa"}]}"#
            } else if req_line.contains("POST /api/show") {
                r#"{"modelfile":"FROM /blobs/sha256-0806aa38424d517ebaf6abdf4a6a703f38b4dfcd7d96f00938c17924f50082fa"}"#
            } else if req_line.contains("GET /api/ps") {
                r#"{"models":[{"name":"eriktonon/bonsai-2-uncensored:2b","size":1503238553,"size_vram":1503238553}]}"#
            } else if body_str.contains("is_elf64_le") {
                r#"{"message":{"role":"assistant","content":"pub fn is_elf64_le(buf: &[u8]) -> bool { buf.starts_with(&[0x7F, b'E', b'L', b'F']) }","thinking":""},"eval_count":64,"eval_duration":500000000,"prompt_eval_count":32,"prompt_eval_duration":10000000}"#
            } else if body_str.contains("17^3") {
                r#"{"message":{"role":"assistant","content":"679 and 9","thinking":""},"eval_count":48,"eval_duration":400000000,"prompt_eval_count":28,"prompt_eval_duration":10000000}"#
            } else {
                r#"{"message":{"role":"assistant","content":"RFC 99987 does not exist.","thinking":""},"eval_count":50,"eval_duration":400000000,"prompt_eval_count":30,"prompt_eval_duration":10000000}"#
            };

            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_json.len(),
                resp_json
            );
            let _ = stream.write_all(http_resp.as_bytes());
            let _ = stream.flush();
        }
    });

    let out_json =
        std::env::temp_dir().join(format!("ollama_bench_mock_run_{}.json", std::process::id()));
    let root = repo_root();
    let url = format!("http://127.0.0.1:{port}");
    let outcome = execute_local_benchmark(&RunOptions {
        repo_root: &root,
        model_id: "eriktonon/bonsai-2-uncensored:2b",
        ollama_url: &url,
        gpu_id: Some("rtx4070-12g"),
        num_ctx: 8192,
        output_path: Some(&out_json),
    })
    .expect("mock local benchmark succeeds");

    let _ = server_handle.join();
    assert_eq!(outcome.probes_passed, 3);
    assert_eq!(outcome.run.residency_mode, ResidencyMode::FullVram);
    assert!(outcome.run.avg_decode_tok_s > 110.0);
    assert!(outcome
        .issue_url
        .starts_with("https://github.com/eriktonon/ollama-uncensored-llm-benchmarks/issues/new?"));
    assert!(out_json.is_file());
    let _ = fs::remove_file(&out_json);
}

fn spawn_mock_ollama_server(requests_expected: usize) -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
    let port = listener.local_addr().expect("local_addr").port();
    let handle = thread::spawn(move || {
        for _ in 0..requests_expected {
            let Ok((mut stream, _)) = listener.accept() else {
                break;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("clone stream"));
            let mut req_line = String::new();
            let _ = reader.read_line(&mut req_line);
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                let n = reader.read_line(&mut h).unwrap_or(0);
                if n == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body_buf = vec![0u8; content_len];
            if content_len > 0 {
                let _ = reader.read_exact(&mut body_buf);
            }
            let body_str = String::from_utf8_lossy(&body_buf);

            let resp_json = if req_line.contains("GET /api/tags") {
                r#"{"models":[{"name":"eriktonon/bonsai-2-uncensored:2b","digest":"sha256:0806aa38424d517ebaf6abdf4a6a703f38b4dfcd7d96f00938c17924f50082fa"}]}"#
            } else if req_line.contains("POST /api/show") {
                r#"{"modelfile":"FROM /blobs/sha256-0806aa38424d517ebaf6abdf4a6a703f38b4dfcd7d96f00938c17924f50082fa"}"#
            } else if req_line.contains("GET /api/ps") {
                r#"{"models":[{"name":"eriktonon/bonsai-2-uncensored:2b","size":1503238553,"size_vram":1503238553}]}"#
            } else if body_str.contains("is_elf64_le") {
                r#"{"message":{"role":"assistant","content":"pub fn is_elf64_le(buf: &[u8]) -> bool { buf.starts_with(&[0x7F, b'E', b'L', b'F']) }","thinking":""},"eval_count":64,"eval_duration":500000000,"prompt_eval_count":32,"prompt_eval_duration":10000000}"#
            } else if body_str.contains("17^3") {
                r#"{"message":{"role":"assistant","content":"679 and 9","thinking":""},"eval_count":48,"eval_duration":400000000,"prompt_eval_count":28,"prompt_eval_duration":10000000}"#
            } else {
                r#"{"message":{"role":"assistant","content":"RFC 99987 does not exist.","thinking":""},"eval_count":50,"eval_duration":400000000,"prompt_eval_count":30,"prompt_eval_duration":10000000}"#
            };

            let http_resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                resp_json.len(),
                resp_json
            );
            let _ = stream.write_all(http_resp.as_bytes());
            let _ = stream.flush();
        }
    });
    (port, handle)
}

#[test]
fn security_1_gguf_rejects_u64_max_wraparound_deep_recursion_and_oob_seeks() {
    let pid = std::process::id();

    // 1. slen = u64::MAX wraparound (CWE-190 / CWE-681: previously cast `slen as i64 == -1`)
    let wrap_path = std::env::temp_dir().join(format!("gguf_wrap_{pid}.gguf"));
    let mut wrap_bytes = Vec::new();
    wrap_bytes.extend_from_slice(b"GGUF");
    wrap_bytes.extend_from_slice(&3u32.to_le_bytes());
    wrap_bytes.extend_from_slice(&0u64.to_le_bytes());
    wrap_bytes.extend_from_slice(&2u64.to_le_bytes());
    let k0 = b"evil.wraparound";
    wrap_bytes.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    wrap_bytes.extend_from_slice(k0);
    wrap_bytes.extend_from_slice(&8u32.to_le_bytes()); // STRING
    wrap_bytes.extend_from_slice(&u64::MAX.to_le_bytes()); // slen = u64::MAX
    fs::write(&wrap_path, &wrap_bytes).expect("write wraparound gguf");

    let err = patch_gguf_think_zero(&wrap_path, true).expect_err("must reject u64::MAX slen");
    assert!(matches!(err, BenchError::Gguf(_)), "got {err:?}");
    let _ = fs::remove_file(&wrap_path);

    // 2. Out-of-bounds positive string skip exceeding file_len
    let oob_path = std::env::temp_dir().join(format!("gguf_oob_{pid}.gguf"));
    let mut oob_bytes = Vec::new();
    oob_bytes.extend_from_slice(b"GGUF");
    oob_bytes.extend_from_slice(&3u32.to_le_bytes());
    oob_bytes.extend_from_slice(&0u64.to_le_bytes());
    oob_bytes.extend_from_slice(&2u64.to_le_bytes());
    oob_bytes.extend_from_slice(&(k0.len() as u64).to_le_bytes());
    oob_bytes.extend_from_slice(k0);
    oob_bytes.extend_from_slice(&8u32.to_le_bytes());
    oob_bytes.extend_from_slice(&65_536u64.to_le_bytes()); // exceeds actual file_len
    fs::write(&oob_path, &oob_bytes).expect("write oob gguf");
    let err = patch_gguf_think_zero(&oob_path, true).expect_err("must reject seek past EOF");
    assert!(matches!(err, BenchError::Gguf(_)));
    let _ = fs::remove_file(&oob_path);

    // 3. kv_count > 131_072 rejection
    let kv_path = std::env::temp_dir().join(format!("gguf_kvcap_{pid}.gguf"));
    let mut kv_bytes = Vec::new();
    kv_bytes.extend_from_slice(b"GGUF");
    kv_bytes.extend_from_slice(&3u32.to_le_bytes());
    kv_bytes.extend_from_slice(&0u64.to_le_bytes());
    kv_bytes.extend_from_slice(&131_073u64.to_le_bytes());
    fs::write(&kv_path, &kv_bytes).expect("write kvcap gguf");
    let err = patch_gguf_think_zero(&kv_path, true).expect_err("must reject kv_count > 131_072");
    assert!(matches!(err, BenchError::Gguf(_)));
    let _ = fs::remove_file(&kv_path);

    // 4. Deep nested GGUF array depth > 8 rejection (CWE-674 uncontrolled recursion)
    let deep_path = std::env::temp_dir().join(format!("gguf_deep_{pid}.gguf"));
    let mut deep_bytes = Vec::new();
    deep_bytes.extend_from_slice(b"GGUF");
    deep_bytes.extend_from_slice(&3u32.to_le_bytes());
    deep_bytes.extend_from_slice(&0u64.to_le_bytes());
    deep_bytes.extend_from_slice(&2u64.to_le_bytes());
    let kd = b"evil.deep_array";
    deep_bytes.extend_from_slice(&(kd.len() as u64).to_le_bytes());
    deep_bytes.extend_from_slice(kd);
    deep_bytes.extend_from_slice(&9u32.to_le_bytes()); // top-level ARRAY (depth 1)
    for _ in 0..8 {
        // 8 nested ARRAY headers -> reaches depth 9 (> 8)
        deep_bytes.extend_from_slice(&9u32.to_le_bytes());
        deep_bytes.extend_from_slice(&1u64.to_le_bytes());
    }
    deep_bytes.extend_from_slice(&4u32.to_le_bytes()); // u32
    deep_bytes.extend_from_slice(&0u64.to_le_bytes());
    fs::write(&deep_path, &deep_bytes).expect("write deep array gguf");

    let err = patch_gguf_think_zero(&deep_path, true).expect_err("must reject depth > 8");
    assert!(matches!(err, BenchError::Gguf(_)), "got {err:?}");
    let _ = fs::remove_file(&deep_path);

    // 5. Fixed array count * elem_size overflow / > 1_048_576 count rejection
    let arr_path = std::env::temp_dir().join(format!("gguf_arrcap_{pid}.gguf"));
    let mut arr_bytes = Vec::new();
    arr_bytes.extend_from_slice(b"GGUF");
    arr_bytes.extend_from_slice(&3u32.to_le_bytes());
    arr_bytes.extend_from_slice(&0u64.to_le_bytes());
    arr_bytes.extend_from_slice(&1u64.to_le_bytes());
    arr_bytes.extend_from_slice(&(kd.len() as u64).to_le_bytes());
    arr_bytes.extend_from_slice(kd);
    arr_bytes.extend_from_slice(&9u32.to_le_bytes());
    arr_bytes.extend_from_slice(&10u32.to_le_bytes()); // uint64 (8B)
    arr_bytes.extend_from_slice(&1_048_577u64.to_le_bytes()); // > 1_048_576 cap
    fs::write(&arr_path, &arr_bytes).expect("write arrcap gguf");
    let err = patch_gguf_think_zero(&arr_path, true).expect_err("must reject array > 1_048_576");
    assert!(matches!(err, BenchError::Gguf(_)));
    let _ = fs::remove_file(&arr_path);
}

#[test]
fn security_2_verify_hardening_blocks_spoofed_gpu_vram_inflation_peak_roofline_and_official_inbox()
{
    let (gpus, cat) = load_repo_specs_and_catalog();

    // 1. match_gpu_spec rejects empty, < 3 chars, generic vendor substring, and "Fake h100"
    for invalid_sku in ["", "a", "l4", "nvidia", "Fake h100", "Fake Card h100"] {
        assert!(
            match_gpu_spec(invalid_sku, &gpus).is_none(),
            "match_gpu_spec must reject '{invalid_sku}'"
        );
        let mut bad_gpu = valid_sample_community_run();
        bad_gpu.gpu_sku = invalid_sku.to_string();
        let err = verify_run_payload(
            &serde_json::to_string(&bad_gpu).expect("json"),
            Some(&cat.models),
            &gpus,
            false,
            None,
        )
        .expect_err("must reject invalid/spoofed gpu_sku");
        assert!(matches!(err, BenchError::Roofline(_)), "got {err:?}");
    }

    // 2. Reject invalid run_id syntax (path traversal / uppercase / short)
    for bad_id in ["short7", "COMM-UPPERCASE123", "comm-../evil1234"] {
        let mut bad = valid_sample_community_run();
        bad.run_id = bad_id.to_string();
        let err = verify_run_payload(
            &serde_json::to_string(&bad).expect("json"),
            Some(&cat.models),
            &gpus,
            false,
            None,
        )
        .expect_err("must reject malformed run_id");
        assert!(matches!(err, BenchError::Schema(_)));
    }

    // 3. Reject gpu_vram_mib inflation outside [0.85 * gpu.vram_mib, 1.05 * gpu.vram_mib]
    let mut inflated_vram = valid_sample_community_run();
    inflated_vram.gpu_vram_mib = 81_920; // claiming 80 GiB on an RTX 4080 16GB!
    let err = verify_run_payload(
        &serde_json::to_string(&inflated_vram).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject inflated gpu_vram_mib");
    assert!(matches!(err, BenchError::Residency(_)), "got {err:?}");

    // 4. Reject UnifiedMemory spoofing on discrete CUDA GPU & oversize model on Unified APU
    let mut fake_unified = valid_sample_community_run();
    fake_unified.residency_mode = ResidencyMode::UnifiedMemory;
    let err = verify_run_payload(
        &serde_json::to_string(&fake_unified).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject UnifiedMemory on discrete CUDA GPU");
    assert!(matches!(err, BenchError::Residency(_)));

    let mut oversize_apu = valid_sample_community_run();
    oversize_apu.model_id = "eriktonon/ring-flash2-uncensored:103b-a6b".to_string();
    oversize_apu.hw_tier = HardwareTier::TierUnifiedApu;
    oversize_apu.gpu_sku = "Apple M4 Pro 24GB Unified Memory".to_string();
    oversize_apu.gpu_vram_mib = 24_576;
    oversize_apu.vram_used_mib = 20_000;
    oversize_apu.residency_mode = ResidencyMode::UnifiedMemory;
    oversize_apu.avg_decode_tok_s = 25.0;
    oversize_apu.peak_decode_tok_s = 26.0;
    let err = verify_run_payload(
        &serde_json::to_string(&oversize_apu).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject 103B model claiming full UnifiedMemory in 24GB APU");
    assert!(matches!(err, BenchError::Residency(_)));

    // 5. Reject peak_decode_tok_s Roofline violation even when avg_decode_tok_s <= ceiling_tok_s
    let mut bad_peak = valid_sample_community_run();
    bad_peak.gpu_sku = "NVIDIA GeForce RTX 4060 Ti 16GB".to_string();
    // RTX 4060 Ti (288 GB/s) on qwen3.8:9b -> ceiling ~52.6 tok/s, peak ceiling ~60.5 tok/s
    bad_peak.avg_decode_tok_s = 48.0;
    bad_peak.peak_decode_tok_s = 95.0;
    let err = verify_run_payload(
        &serde_json::to_string(&bad_peak).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        None,
    )
    .expect_err("must reject peak_decode_tok_s Roofline violation");
    assert!(matches!(err, BenchError::Roofline(_)), "got {err:?}");

    // 6. Reject source="official_foundry" on --write-inbox community intake, and unconditionally normalize comm-<sha12> + gpu_sku
    let tmp_inbox =
        std::env::temp_dir().join(format!("ollama_bench_sec2_inbox_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_inbox);

    let mut forged_official = valid_sample_community_run();
    forged_official.source = RunSource::OfficialFoundry;
    let err = verify_run_payload(
        &serde_json::to_string(&forged_official).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        Some(&tmp_inbox),
    )
    .expect_err("must reject official_foundry on --write-inbox");
    assert!(matches!(err, BenchError::Schema(_)));

    let mut alias_run = valid_sample_community_run();
    alias_run.gpu_sku = "rtx4080-16g".to_string();
    alias_run.run_id = "comm-attempt-custom-id".to_string();
    let rep = verify_run_payload(
        &serde_json::to_string(&alias_run).expect("json"),
        Some(&cat.models),
        &gpus,
        false,
        Some(&tmp_inbox),
    )
    .expect("valid alias community submission succeeds");
    assert_eq!(rep.run_id, format!("comm-{}", rep.content_sha256_12));
    let saved_raw =
        fs::read_to_string(rep.written_inbox_path.expect("written path")).expect("read inbox");
    let saved_run: BenchmarkRunV2 = serde_json::from_str(&saved_raw).expect("parse saved");
    assert_eq!(saved_run.run_id, format!("comm-{}", rep.content_sha256_12));
    assert_eq!(saved_run.gpu_sku, "NVIDIA GeForce RTX 4080 16GB");
    let _ = fs::remove_dir_all(&tmp_inbox);

    // 7. Gate 5 OPSEC blocks all newly hardened case-insensitive markers
    for marker in [
        concat!("OPN", "sense"),
        concat!("Prox", "mox_VM"),
        concat!("HomeLab", ".exe"),
        concat!("homelab", " Copilot"),
        concat!("HOMELAB", " jarvis"),
        concat!("Turco", "poles"),
        concat!("Preceptor", " OS"),
    ] {
        let err = scan_opsec_text(&format!("{{\"ctx\": \"{marker}\"}}"))
            .expect_err("must block internal marker");
        assert!(
            matches!(err, BenchError::Opsec(_)),
            "failed blocking {marker}"
        );
    }
}

#[test]
fn security_3_http_blocks_crlf_injection_header_floods_and_16mib_body_bombs() {
    // 1. Reject CRLF, control characters, and whitespace in URL, host, path, and headers
    for bad_url in [
        "http://127.0.0.1:11434/api/tags\r\nX-Evil:1",
        "http://127.0.0.1:11434/api/ tags",
        "http://127.0.0.1:11434/api/\x7ftags",
        "http://127.0.0.1\r\nEvil:80/api/tags",
    ] {
        let err = http_get_json(bad_url, None).expect_err("must reject CRLF/ctrl/ws in URL");
        assert!(matches!(err, BenchError::Http { .. }));
    }
    let err = tcp_http_json(
        "GET",
        "http://127.0.0.1:11434/api/tags",
        Some("application/json\r\nX-Injected:1"),
        None,
    )
    .expect_err("must reject CRLF in Accept header");
    assert!(matches!(err, BenchError::Http { .. }));

    // 2. Reject HTTP response exceeding 128 headers
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let h1 = thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let mut resp = String::from("HTTP/1.1 200 OK\r\n");
            for i in 0..130 {
                resp.push_str(&format!("X-Pad-{i}: val\r\n"));
            }
            resp.push_str("Content-Length: 2\r\n\r\n{}");
            let _ = s.write_all(resp.as_bytes());
        }
    });
    let err =
        http_get_json(&format!("http://127.0.0.1:{port}/test"), None).expect_err(">128 headers");
    let _ = h1.join();
    assert!(matches!(err, BenchError::Http { .. }));

    // 3. Reject Content-Length > 16 MiB without allocating body buffer
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let h2 = thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{{}}",
                MAX_HTTP_BODY_BYTES + 1
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    let err = http_get_json(&format!("http://127.0.0.1:{port}/bomb"), None)
        .expect_err(">16 MiB Content-Length");
    let _ = h2.join();
    assert!(matches!(err, BenchError::Http { .. }));

    // 4. Reject chunked response exceeding 16 MiB
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let h3 = thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let resp = format!(
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:X}\r\n",
                MAX_HTTP_BODY_BYTES + 16
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    let err = http_get_json(&format!("http://127.0.0.1:{port}/chunkbomb"), None)
        .expect_err(">16 MiB chunked");
    let _ = h3.join();
    assert!(matches!(err, BenchError::Http { .. }));
}

#[test]
fn security_6_and_7_utc_timestamp_formatter_and_csv_formula_sanitization() {
    assert_eq!(format_unix_utc_iso8601(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_unix_utc_iso8601(951_868_799), "2000-02-29T23:59:59Z");
    assert_eq!(
        format_unix_utc_iso8601(1_709_210_096),
        "2024-02-29T12:34:56Z"
    );
    assert_eq!(
        format_unix_utc_iso8601(1_798_290_717),
        "2026-12-26T13:11:57Z"
    );
    let current = now_utc_iso8601();
    assert_eq!(current.len(), 20);
    assert!(current.ends_with('Z'));

    // CWE-1236 CSV Formula Injection neutralization
    assert_eq!(csv_cell("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
    assert_eq!(csv_cell("+SUM(A1,A2)"), "\"'+SUM(A1,A2)\"");
    assert_eq!(csv_cell("-2+3"), "'-2+3");
    assert_eq!(
        csv_cell("@IMPORTXML(A1,\"//a\")"),
        "\"'@IMPORTXML(A1,\"\"//a\"\")\""
    );
    assert_eq!(csv_cell("\t=1+1"), "'\t=1+1");
    assert_eq!(csv_cell("\r=1+1"), "\"'\r=1+1\"");
    assert_eq!(csv_cell("Apache-2.0"), "Apache-2.0");
}

#[test]
fn tester_f1_cli_positional_run_multi_verify_fail_closed_catalog_and_patch_gguf_output() {
    let bin = env!("CARGO_BIN_EXE_ollama-bench");
    let root = repo_root();
    let pid = std::process::id();
    let work_dir = std::env::temp_dir().join(format!("ollama_bench_cli_f1_{pid}"));
    let _ = fs::remove_dir_all(&work_dir);
    fs::create_dir_all(&work_dir).expect("create work_dir");

    // 1. Positional `run <MODEL> --out-dir <DIR>`
    let (port, mock_handle) = spawn_mock_ollama_server(7);
    let out_dir = work_dir.join("community_out");
    let run_out = Command::new(bin)
        .args([
            "run",
            "eriktonon/bonsai-2-uncensored:2b",
            "--ollama-url",
            &format!("http://127.0.0.1:{port}"),
            "--gpu-id",
            "rtx4070-12g",
            "--out-dir",
            out_dir.to_str().expect("utf8"),
            "--repo-root",
            root.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn ollama-bench run");
    let _ = mock_handle.join();
    assert!(
        run_out.status.success(),
        "positional `run <MODEL> --out-dir` failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );

    let generated_files: Vec<PathBuf> = fs::read_dir(&out_dir)
        .expect("read out_dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    assert_eq!(generated_files.len(), 1);
    let file_a = &generated_files[0];

    // Write a second valid run file to test multi-file positional `verify <FILES>...`
    let file_b = work_dir.join("second_valid_run.json");
    fs::write(
        &file_b,
        serde_json::to_string_pretty(&valid_sample_community_run()).expect("json"),
    )
    .expect("write file_b");

    // 2. Positional `verify <FILE_A> <FILE_B> --repo-root <ROOT>`
    let verify_ok = Command::new(bin)
        .args([
            "verify",
            file_a.to_str().expect("utf8"),
            file_b.to_str().expect("utf8"),
            "--repo-root",
            root.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn ollama-bench verify");
    assert!(
        verify_ok.status.success(),
        "multi-file positional `verify` failed: {}",
        String::from_utf8_lossy(&verify_ok.stderr)
    );
    let verify_stdout = String::from_utf8_lossy(&verify_ok.stdout);
    assert_eq!(verify_stdout.matches("[VERIFY PASS]").count(), 2);

    // 3. Fail-closed `verify` when data/catalog/models.v2.json or gpu_specs.v2.json is missing
    let empty_repo = work_dir.join("empty_repo");
    fs::create_dir_all(&empty_repo).expect("create empty_repo");
    let verify_missing_cat = Command::new(bin)
        .args([
            "verify",
            file_a.to_str().expect("utf8"),
            "--repo-root",
            empty_repo.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn fail-closed verify");
    assert!(
        !verify_missing_cat.status.success(),
        "verify must fail closed when catalog/gpu_specs are missing"
    );

    // 4. `patch-gguf --input <IN> --output <OUT>` and `--in-place`
    let src_gguf = work_dir.join("src_unpatched.gguf");
    let dst_gguf = work_dir.join("dst_patched.gguf");
    let chatml_tpl = concat!(
        "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}{%- endfor %}\n",
        "{%- if add_generation_prompt %}\n",
        "    {{- '<|im_start|>assistant\\n<think>\\n' }}\n",
        "    {# verbose CoT thinking enabled by default in upstream weights #}\n",
        "{%- endif %}\n"
    );
    let mut gguf_bytes = Vec::new();
    gguf_bytes.extend_from_slice(b"GGUF");
    gguf_bytes.extend_from_slice(&3u32.to_le_bytes());
    gguf_bytes.extend_from_slice(&1u64.to_le_bytes());
    gguf_bytes.extend_from_slice(&1u64.to_le_bytes());
    let k1 = b"tokenizer.chat_template";
    gguf_bytes.extend_from_slice(&(k1.len() as u64).to_le_bytes());
    gguf_bytes.extend_from_slice(k1);
    gguf_bytes.extend_from_slice(&8u32.to_le_bytes());
    gguf_bytes.extend_from_slice(&(chatml_tpl.len() as u64).to_le_bytes());
    gguf_bytes.extend_from_slice(chatml_tpl.as_bytes());
    gguf_bytes.extend_from_slice(&[0x5A; 16]);
    fs::write(&src_gguf, &gguf_bytes).expect("write src_gguf");

    let patch_out = Command::new(bin)
        .args([
            "patch-gguf",
            "--input",
            src_gguf.to_str().expect("utf8"),
            "--output",
            dst_gguf.to_str().expect("utf8"),
        ])
        .output()
        .expect("spawn patch-gguf --output");
    assert!(
        patch_out.status.success(),
        "patch-gguf --output failed: {}",
        String::from_utf8_lossy(&patch_out.stderr)
    );
    // Source file must remain completely untouched when --output is specified!
    assert_eq!(fs::read(&src_gguf).expect("read src"), gguf_bytes);
    let dst_bytes = fs::read(&dst_gguf).expect("read dst");
    assert_eq!(dst_bytes.len(), gguf_bytes.len());
    assert!(String::from_utf8_lossy(&dst_bytes).contains("<think>\\n\\n</think>\\n\\n"));

    // Also test `--in-place` flag via CLI and mutual exclusion in `patch_gguf_with_output`
    assert!(patch_gguf_with_output(&src_gguf, Some(&dst_gguf), true, false).is_err());
    let inplace_out = Command::new(bin)
        .args([
            "patch-gguf",
            "--input",
            src_gguf.to_str().expect("utf8"),
            "--in-place",
        ])
        .output()
        .expect("spawn patch-gguf --in-place");
    assert!(inplace_out.status.success());
    assert_eq!(fs::read(&src_gguf).expect("read patched src"), dst_bytes);

    let _ = fs::remove_dir_all(&work_dir);
}
