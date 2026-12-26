use crate::error::{BenchError, Result};
use sha2::{Digest, Sha256};
use std::fs::{self, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const GGUF_VERSION_V3: u32 = 3;
const MAX_GGUF_KV_COUNT: u64 = 131_072;
const MAX_GGUF_ARRAY_COUNT: u64 = 1_048_576;
const MAX_GGUF_SKIP_DEPTH: usize = 8;
const MAX_GGUF_KEY_LEN: u64 = 65_536;
const MAX_GGUF_TEMPLATE_LEN: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct GgufPatchAudit {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub template_offset: u64,
    pub template_byte_len: usize,
    pub pattern_applied: String,
    pub modified: bool,
    pub dry_run: bool,
    pub before_sha256: String,
    pub after_sha256: String,
}

/// Validates and patches a GGUF v3 file either in-place, in dry-run mode, or into a copied
/// `--output` path (validating the source header before touching `--output`).
pub fn patch_gguf_with_output(
    input: &Path,
    output: Option<&Path>,
    in_place: bool,
    dry_run: bool,
) -> Result<GgufPatchAudit> {
    if output.is_some() && in_place {
        return Err(BenchError::Gguf(
            "Cannot combine --output <FILE> with --in-place".to_string(),
        ));
    }

    if dry_run {
        return patch_gguf_think_zero(input, true);
    }

    if let Some(out_path) = output {
        if out_path != input {
            // Validate input header first so malformed GGUF files never clobber or create output.
            let _ = patch_gguf_think_zero(input, true)?;
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|source| BenchError::Io {
                        path: parent.to_path_buf(),
                        source,
                    })?;
                }
            }
            fs::copy(input, out_path).map_err(|source| BenchError::Io {
                path: out_path.to_path_buf(),
                source,
            })?;
        }
        return patch_gguf_think_zero(out_path, false);
    }

    patch_gguf_think_zero(input, false)
}

/// Parses a GGUF v3 binary header sequentially without touching tensor blocks, locates
/// `tokenizer.chat_template`, and applies an exact byte-length-preserving `THINK_LEN=0` patch.
pub fn patch_gguf_think_zero(path: &Path, dry_run: bool) -> Result<GgufPatchAudit> {
    let file = OpenOptions::new()
        .read(true)
        .write(!dry_run)
        .open(path)
        .map_err(|source| BenchError::Io {
            path: path.to_path_buf(),
            source,
        })?;

    let file_len = file
        .metadata()
        .map_err(|source| BenchError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();

    let mut reader = BufReader::new(&file);
    let mut magic = [0u8; 4];
    reader
        .read_exact(&mut magic)
        .map_err(|e| BenchError::Gguf(format!("Failed reading GGUF magic: {e}")))?;
    if magic != GGUF_MAGIC {
        return Err(BenchError::Gguf(format!(
            "Invalid GGUF magic {:?} (expected b\"GGUF\")",
            magic
        )));
    }

    let version = read_u32_le(&mut reader)?;
    if version != GGUF_VERSION_V3 {
        return Err(BenchError::Gguf(format!(
            "Unsupported GGUF version {version} (expected GGUF v3)"
        )));
    }

    let tensor_count = read_u64_le(&mut reader)?;
    let kv_count = read_u64_le(&mut reader)?;
    if kv_count > MAX_GGUF_KV_COUNT {
        return Err(BenchError::Gguf(format!(
            "GGUF kv_count {kv_count} exceeds safety cap {MAX_GGUF_KV_COUNT}"
        )));
    }

    let mut found_template: Option<(u64, Vec<u8>)> = None;

    for idx in 0..kv_count {
        let key_len = read_u64_le(&mut reader)?;
        if key_len > MAX_GGUF_KEY_LEN {
            return Err(BenchError::Gguf(format!(
                "Metadata KV #{idx} has implausible key length {key_len}"
            )));
        }
        let key_offset = reader.stream_position().map_err(|e| {
            BenchError::Gguf(format!("Failed reading KV #{idx} stream offset: {e}"))
        })?;
        match key_offset.checked_add(key_len) {
            Some(end) if end <= file_len => {}
            _ => {
                return Err(BenchError::Gguf(format!(
                    "Metadata KV #{idx} key length {key_len} at offset {key_offset} exceeds file length {file_len}"
                )));
            }
        }
        let key_usize = usize::try_from(key_len).map_err(|_| {
            BenchError::Gguf(format!(
                "Metadata KV #{idx} key length {key_len} overflows usize"
            ))
        })?;
        let mut key_buf = vec![0u8; key_usize];
        reader
            .read_exact(&mut key_buf)
            .map_err(|e| BenchError::Gguf(format!("Failed reading KV #{idx} key: {e}")))?;
        let key = std::str::from_utf8(&key_buf)
            .map_err(|e| BenchError::Gguf(format!("Invalid UTF-8 in KV #{idx} key: {e}")))?;

        let vtype = read_u32_le(&mut reader)?;
        if key == "tokenizer.chat_template" {
            if vtype != 8 {
                return Err(BenchError::Gguf(format!(
                    "tokenizer.chat_template has unexpected GGUF value type {vtype} (expected 8 = STRING)"
                )));
            }
            let slen = read_u64_le(&mut reader)?;
            if slen > MAX_GGUF_TEMPLATE_LEN {
                return Err(BenchError::Gguf(format!(
                    "tokenizer.chat_template string length {slen} exceeds 16 MiB safety cap"
                )));
            }
            let str_offset = reader
                .stream_position()
                .map_err(|e| BenchError::Gguf(format!("Failed reading stream offset: {e}")))?;
            match str_offset.checked_add(slen) {
                Some(end) if end <= file_len => {}
                _ => {
                    return Err(BenchError::Gguf(format!(
                        "tokenizer.chat_template length {slen} at offset {str_offset} exceeds file length {file_len}"
                    )));
                }
            }
            let slen_usize = usize::try_from(slen).map_err(|_| {
                BenchError::Gguf(format!(
                    "tokenizer.chat_template length {slen} overflows usize"
                ))
            })?;
            let mut tpl_bytes = vec![0u8; slen_usize];
            reader.read_exact(&mut tpl_bytes).map_err(|e| {
                BenchError::Gguf(format!("Failed reading chat_template bytes: {e}"))
            })?;
            found_template = Some((str_offset, tpl_bytes));
            break;
        } else {
            skip_gguf_value(&mut reader, vtype, file_len, 0)?;
        }
    }

    let (template_offset, orig_bytes) = found_template.ok_or_else(|| {
        BenchError::Gguf(
            "Metadata key 'tokenizer.chat_template' not found in GGUF v3 header".to_string(),
        )
    })?;

    let before_sha256 = sha256_hex(&orig_bytes);
    let (patched_bytes, pattern_applied, modified) = transform_template_bytes(&orig_bytes)?;

    if patched_bytes.len() != orig_bytes.len() {
        return Err(BenchError::Gguf(format!(
            "Byte-length invariant violated: patched {} != original {}",
            patched_bytes.len(),
            orig_bytes.len()
        )));
    }

    let after_sha256 = sha256_hex(&patched_bytes);
    drop(reader);

    if modified && !dry_run {
        let mut writer = file;
        writer
            .seek(SeekFrom::Start(template_offset))
            .map_err(|source| BenchError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        writer
            .write_all(&patched_bytes)
            .and_then(|()| writer.sync_data())
            .map_err(|source| BenchError::Io {
                path: path.to_path_buf(),
                source,
            })?;
    }

    Ok(GgufPatchAudit {
        version,
        tensor_count,
        kv_count,
        template_offset,
        template_byte_len: orig_bytes.len(),
        pattern_applied,
        modified,
        dry_run,
        before_sha256,
        after_sha256,
    })
}

/// Applies deterministic, byte-length-preserving `THINK_LEN=0` patches across Gemma 4,
/// Muse-Glimmer ATEM, Inkling-2, and ChatML/Qwen/DeepSeek Jinja templates.
pub fn transform_template_bytes(tpl_bytes: &[u8]) -> Result<(Vec<u8>, String, bool)> {
    let slen = tpl_bytes.len();

    // 1. Gemma 4 (`<|turn>model` + `<|channel>thought`)
    if contains_subslice(tpl_bytes, b"<|turn>model")
        && contains_subslice(tpl_bytes, b"<|channel>thought")
    {
        let mut out = tpl_bytes.to_vec();
        let mut changed = false;

        let t0 = b"(enable_thinking is defined and enable_thinking) or ";
        let r0 = vec![b' '; t0.len()];
        if replace_all_same_len(&mut out, t0, &r0) {
            changed = true;
        }

        let t1 = b"{%- if enable_thinking is defined and enable_thinking -%}";
        let mut r1 = b"{%- if false".to_vec();
        r1.extend(std::iter::repeat_n(b' ', t1.len() - 15));
        r1.extend_from_slice(b"-%}");
        if replace_all_same_len(&mut out, t1, &r1) {
            changed = true;
        }

        let t2 = b"{%- if not enable_thinking | default(false) -%}";
        let mut r2 = b"{%- if true".to_vec();
        r2.extend(std::iter::repeat_n(b' ', t2.len() - 14));
        r2.extend_from_slice(b"-%}");
        if replace_all_same_len(&mut out, t2, &r2) {
            changed = true;
        }

        return Ok((out, "gemma4_thought_channel_zero".to_string(), changed));
    }

    // 2. Muse-Glimmer ATEM (`Reasoning strength:`)
    if contains_subslice(tpl_bytes, b"Reasoning strength:") {
        let mut out = tpl_bytes.to_vec();
        let mut changed = false;
        if replace_all_same_len(&mut out, b"else 'high'", b"else 'none'") {
            changed = true;
        }
        if replace_all_same_len(
            &mut out,
            b"Reasoning strength: high",
            b"Reasoning strength: 0.  ",
        ) {
            changed = true;
        }
        return Ok((out, "muse_glimmer_atem_strength_zero".to_string(), changed));
    }

    // 3. Inkling-2 (`Thinking effort level:`)
    if contains_subslice(tpl_bytes, b"Thinking effort level:") {
        let mut out = tpl_bytes.to_vec();
        let mut changed = false;
        if replace_all_same_len(
            &mut out,
            b"Thinking effort level: high",
            b"Thinking effort level: 0   ",
        ) {
            changed = true;
        }
        if replace_all_same_len(&mut out, b"else 'high'", b"else '0'   ") {
            changed = true;
        }
        return Ok((out, "inkling2_effort_zero".to_string(), changed));
    }

    // 4. ChatML / Qwen 3 / Qwen 3.5 / Qwen 4 / DeepSeek (`add_generation_prompt` tail)
    let markers: [&[u8]; 3] = [
        b"{%- if add_generation_prompt %}",
        b"{%- if add_generation_prompt -%}",
        b"{% if add_generation_prompt %}",
    ];
    let mut found_idx: Option<usize> = None;
    for marker in markers {
        if let Some(pos) = rfind_subslice(tpl_bytes, marker) {
            found_idx = Some(pos);
            break;
        }
    }

    if let Some(m_idx) = found_idx {
        let tail = &tpl_bytes[m_idx..];
        if contains_subslice(tail, b"<think>\n\n</think>\n\n")
            || contains_subslice(tail, b"<think>\\n\\n</think>\\n\\n")
        {
            return Ok((
                tpl_bytes.to_vec(),
                "chatml_already_patched_think_zero".to_string(),
                false,
            ));
        }

        let old_len = slen - m_idx;
        let full_prefix =
            b"{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}\n{%- endif";
        let full_suffix = b" %}\n";
        let compact_prefix =
            b"{% if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{% endif";
        let compact_suffix = b" %}";

        let (prefix, suffix, pat_name): (&[u8], &[u8], &str) = if old_len
            >= full_prefix.len() + full_suffix.len()
        {
            (full_prefix, full_suffix, "chatml_preclosed_think_zero")
        } else if old_len >= compact_prefix.len() + compact_suffix.len() {
            (
                compact_prefix,
                compact_suffix,
                "chatml_direct_assistant_zero",
            )
        } else {
            return Err(BenchError::Gguf(format!(
                    "add_generation_prompt tail ({old_len} bytes) is shorter than minimal replacement ({} bytes)",
                    compact_prefix.len() + compact_suffix.len()
                )));
        };

        let pad_len = old_len - prefix.len() - suffix.len();
        let mut out = Vec::with_capacity(slen);
        out.extend_from_slice(&tpl_bytes[..m_idx]);
        out.extend_from_slice(prefix);
        out.extend(std::iter::repeat_n(b' ', pad_len));
        out.extend_from_slice(suffix);
        return Ok((out, pat_name.to_string(), true));
    }

    Err(BenchError::Gguf(
        "Unrecognized tokenizer.chat_template structure (no Gemma4, ATEM, Inkling2, or ChatML add_generation_prompt block found)"
            .to_string(),
    ))
}

fn checked_seek_forward<R: Read + Seek>(
    reader: &mut R,
    skip_bytes_u64: u64,
    skip_bytes_i64: i64,
    file_len: u64,
    context: &str,
) -> Result<()> {
    let current_pos = reader.stream_position().map_err(|e| {
        BenchError::Gguf(format!("Failed reading stream position ({context}): {e}"))
    })?;
    let end_pos = current_pos.checked_add(skip_bytes_u64).ok_or_else(|| {
        BenchError::Gguf(format!(
            "GGUF offset overflow skipping {skip_bytes_u64} bytes from offset {current_pos} ({context})"
        ))
    })?;
    if end_pos > file_len {
        return Err(BenchError::Gguf(format!(
            "GGUF skip of {skip_bytes_u64} bytes from offset {current_pos} exceeds file length {file_len} ({context})"
        )));
    }
    reader
        .seek(SeekFrom::Current(skip_bytes_i64))
        .map_err(|e| {
            BenchError::Gguf(format!(
                "Failed skipping {skip_bytes_u64} bytes ({context}): {e}"
            ))
        })?;
    Ok(())
}

fn skip_gguf_value<R: Read + Seek>(
    reader: &mut R,
    vtype: u32,
    file_len: u64,
    depth: usize,
) -> Result<()> {
    if depth > MAX_GGUF_SKIP_DEPTH {
        return Err(BenchError::Gguf(format!(
            "GGUF recursion depth {depth} exceeds maximum limit {MAX_GGUF_SKIP_DEPTH}"
        )));
    }

    let fixed_skip: Option<u64> = match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    };

    if let Some(n) = fixed_skip {
        let n_i64 = i64::try_from(n)
            .map_err(|_| BenchError::Gguf(format!("Fixed scalar size {n} overflows i64")))?;
        return checked_seek_forward(
            reader,
            n,
            n_i64,
            file_len,
            &format!("scalar value_type {vtype}"),
        );
    }

    match vtype {
        8 => {
            let slen = read_u64_le(reader)?;
            let slen_i64 = i64::try_from(slen).map_err(|_| {
                BenchError::Gguf(format!(
                    "GGUF string length {slen} overflows signed 64-bit seek offset"
                ))
            })?;
            checked_seek_forward(reader, slen, slen_i64, file_len, "string value")
        }
        9 => {
            let next_depth = depth.checked_add(1).ok_or_else(|| {
                BenchError::Gguf("GGUF nested array recursion depth overflow".to_string())
            })?;
            if next_depth > MAX_GGUF_SKIP_DEPTH {
                return Err(BenchError::Gguf(format!(
                    "GGUF nested array depth {next_depth} exceeds maximum limit {MAX_GGUF_SKIP_DEPTH}"
                )));
            }
            let elem_type = read_u32_le(reader)?;
            let count = read_u64_le(reader)?;
            if count > MAX_GGUF_ARRAY_COUNT {
                return Err(BenchError::Gguf(format!(
                    "GGUF array element count {count} exceeds safety cap {MAX_GGUF_ARRAY_COUNT}"
                )));
            }
            let elem_fixed: Option<u64> = match elem_type {
                0 | 1 | 7 => Some(1),
                2 | 3 => Some(2),
                4..=6 => Some(4),
                10..=12 => Some(8),
                _ => None,
            };
            if let Some(sz) = elem_fixed {
                let skip_i64 = count
                    .checked_mul(sz)
                    .and_then(|b| i64::try_from(b).ok())
                    .ok_or_else(|| {
                        BenchError::Gguf(format!(
                            "GGUF fixed array byte length overflow (count={count}, elem_size={sz})"
                        ))
                    })?;
                let skip_u64 = count.checked_mul(sz).ok_or_else(|| {
                    BenchError::Gguf(format!(
                        "GGUF fixed array byte length overflow (count={count}, elem_size={sz})"
                    ))
                })?;
                checked_seek_forward(reader, skip_u64, skip_i64, file_len, "fixed array")?;
            } else {
                for _ in 0..count {
                    skip_gguf_value(reader, elem_type, file_len, next_depth)?;
                }
            }
            Ok(())
        }
        other => Err(BenchError::Gguf(format!(
            "Unknown GGUF metadata value_type {other}"
        ))),
    }
}

fn read_u32_le<R: Read>(reader: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    reader
        .read_exact(&mut b)
        .map_err(|e| BenchError::Gguf(format!("Unexpected EOF reading u32: {e}")))?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(reader: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    reader
        .read_exact(&mut b)
        .map_err(|e| BenchError::Gguf(format!("Unexpected EOF reading u64: {e}")))?;
    Ok(u64::from_le_bytes(b))
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && haystack.windows(needle.len()).any(|w| w == needle)
}

fn rfind_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).rposition(|w| w == needle)
}

fn replace_all_same_len(buf: &mut [u8], target: &[u8], replacement: &[u8]) -> bool {
    debug_assert_eq!(target.len(), replacement.len());
    if target.is_empty() || buf.len() < target.len() {
        return false;
    }
    let mut changed = false;
    let mut i = 0;
    while i + target.len() <= buf.len() {
        if &buf[i..i + target.len()] == target {
            buf[i..i + target.len()].copy_from_slice(replacement);
            changed = true;
            i += target.len();
        } else {
            i += 1;
        }
    }
    changed
}

fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    hex::encode(h.finalize())
}
