# In-Place GGUF v3 `THINK_LEN=0` Binary Header Patching

Modern open-weights architectures (Qwen 3.5/3.6/4, Gemma 4, GLM-4.5/4.7, Inkling-2, and Meta Muse-Glimmer 1.5) ship with mandatory Chain-of-Thought (CoT) Jinja templates embedded inside their GGUF v3 metadata headers. Even after orthogonal refusal abliteration removes safety refusal vectors from the transformer weights, unpatched CoT templates introduce three severe production failures in local agents:

1. **Hidden Secondary Safety Monologues (`200` to `1,500+` wasted tokens)**: Models spend 3 to 18 seconds deliberating policy compliance inside `<think>` or `<|channel>thought` blocks before emitting the first visible character, breaking sub-second streaming in RooCode, Cline, and Continue.dev.
2. **XML / JSON Tool-Call Corruption**: Unclosed or inline `<think>` blocks break strict AST parsers (`BFCL v3`, OpenAI `tool_calls`, and RooCode XML diff blocks).
3. **`llama.cpp` Autoparser `CONTENT_LEN=0` Silent Drops**: Starting in `llama.cpp >= b12999` (`Ollama >= 0.40.21`), the native C++ chat autoparser inspects the embedded GGUF `tokenizer.chat_template` string directly. When a Modelfile attempts to prefill an assistant channel without aligning the underlying GGUF Jinja metadata and stripping `"renderer"` / `"parser"` from the Ollama manifest config, `llama.cpp` routes the entire response into `message.thinking` and returns an empty `message.content` (`CONTENT_LEN=0`).

This recipe documents how the foundry patches `tokenizer.chat_template` **in-place inside multi-gigabyte GGUF v3 files in under 15 milliseconds** without touching or re-quantizing a single weight tensor.

---

## GGUF v3 Binary Layout & The Byte-Length Invariant

A GGUF v3 file stores tensor data blocks at fixed alignment offsets (typically 32-byte aligned) immediately after the header and KV metadata table. Changing the byte length of any metadata string shifts the start offset of every subsequent KV entry and invalidates the data alignment of every tensor in a 15 GB to 65 GB file.

```mermaid
flowchart LR
    Magic["Magic 'GGUF' + v3 + Counts (24 B)"] --> KV1["KV 0..k-1"]
    KV1 --> Key["Key: 'tokenizer.chat_template'"]
    Key --> TypeLen["<IQ: vtype=8 (uint32) + slen (uint64)"]
    TypeLen --> Payload["UTF-8 Jinja Payload + Space Padding (Exact slen Bytes)"]
    Payload --> KVN["Remaining KV Entries + Tensor Info"]
    KVN --> Align["32-Byte Alignment Boundary"]
    Align --> Weights["Quantized Tensor Blocks (Untouched Zero-Copy)"]
```

In little-endian binary format (`<IQ`), the string record immediately following the UTF-8 bytes of `tokenizer.chat_template` consists of:

| Offset Relative to Key End | C Type | Struct Format | Value / Invariant |
| :--- | :--- | :--- | :--- |
| `+0 .. +4` (`4 bytes`) | `uint32_t` | `<I` | `8` (`GGUF_METADATA_VALUE_TYPE_STRING`) |
| `+4 .. +12` (`8 bytes`) | `uint64_t` | `<Q` | `slen` (exact byte length of the Jinja template) |
| `+12 .. +(12 + slen)` | `char[slen]` | `UTF-8` | Jinja template bytes (`new_bytes.len() == slen` mandatory) |

By rewriting the Jinja logic into a strictly shorter `THINK_LEN=0` template and padding the remaining `slen - new_tpl.len()` bytes with ASCII spaces (`0x20`) inside a safe trailing Jinja comment or whitespace region, every downstream KV offset and 32-byte aligned tensor offset remains bit-for-bit identical.

---

## Architecture-Specific Patch Signatures

Different model families require distinct template rewrites to keep `llama.cpp` autoparsers and multimodal vision projectors (`mmproj`) intact:

| Architecture Family | GGUF `arch` | Verified `slen` / Offset Example | In-Place `THINK_LEN=0` Transformation |
| :--- | :--- | :--- | :--- |
| **Qwen 3 / 3.5 / 3.6 / 4** | `qwen3moe`, `qwen35moe`, `qwen4exp` | `11,670 B` @ `offset=10936622` (`Qwen 4 35B-A3B`) | Sets `enable_thinking = false` and `reasoning_effort = 'off'`, pre-closing `<think>\n\n</think>\n\n` on `add_generation_prompt` while keeping `<tool_call>` JSON schemas intact. |
| **Google Gemma 4** | `gemma4` | `17,530 B` in-place (`Gemma 4 12B QAT` & `31B`) | Replaces `{%- if enable_thinking is defined and enable_thinking -%}` with space-padded `{%- if false   -%}` and pre-closes `<\|turn>model\n<\|channel>thought\n<channel\|>`. |
| **Zhipu GLM-4.5 / 4.7** | `glm4moe`, `deepseek2` | In-place header rewrite (`106B-A12B` & `30B-A3B`) | Forces `<\|assistant\|></think>` pre-closure on generation prompts so 100% of tokens route directly to `message.content`. |
| **Inkling-2-Mini** | `inkling2_loop` | `6,868 B` @ `offset=11924430` (`26.4B-A3.1B`) | Sets `Thinking effort level: 0`, deletes `reasoning_content` emission (preventing `llama.cpp` autoparser content drop), emits `<\|message_model\|><\|content_text\|>`, and preserves `tools` + `<\|content_image\|>` (`mmproj-BF16`). |
| **Meta Muse-Glimmer 1.5** | `muse-glimmer` | `17,034 B` @ `offset=13062780` (`30B 52L`) | Overrides `Reasoning strength: 512.` / `8.` to `Reasoning strength: 0.`, removes `<atem:function_calls>`, `<\|eom\|>`, and `reasoning_content` (`llama.cpp >= b13494` `common_chat_params_init_muse_glimmer` alignment), emits `<\|start\|>assistant to=user<\|message\|>`, and preserves `<\|patch\|>` + `<\|video\|>`. |

---

## Using the Pure-Rust `ollama-bench patch-gguf` CLI

`crates/ollama-bench` ships a zero-dependency Rust subcommand that scans the first `24 MiB` of any GGUF v3 file, detects the architecture and `tokenizer.chat_template` span, verifies byte-length preservation, and previews or writes the `THINK_LEN=0` header patch.

### 1. Dry-Run Inspection (Non-Destructive Audit)

Always run `--dry-run` first to inspect the detected byte offset, `slen`, architecture signature, and diff summary without modifying the file on disk:

```bash
# Using cargo from the repository root
cargo run -p ollama-bench -- patch-gguf \
  --input /path/to/model.gguf \
  --dry-run

# Or using the standalone release binary
ollama-bench patch-gguf --input /path/to/model.gguf --dry-run
```

Expected output reports:
1. GGUF version (`v3`), detected `general.architecture`, and `tokenizer.chat_template` byte offset.
2. Exact `slen` (`uint64`) and matched CoT template family (`qwen`, `gemma4`, `glm`, `inkling2`, `muse-glimmer`).
3. Post-patch byte length verification (`patched_len == slen`) and remaining space-padding count.

### 2. Apply Patch to a New File or In-Place

Write a patched copy (or patch in-place on an isolated build copy when disk space is constrained on 60 GB+ MoE weights):

```bash
# Safe copy-on-patch into a separate output GGUF
ollama-bench patch-gguf \
  --input ./unpatched-qwen4-35b-a3b-q4_k_m.gguf \
  --output ./patched-qwen4-35b-a3b-think0.gguf

# Zero-copy in-place header patch (< 15 ms, zero extra disk space for 60GB+ models)
ollama-bench patch-gguf \
  --input ./working-copy-122b-a10b.gguf \
  --in-place
```

---

## Ollama Manifest Config Cleanup (`renderer` & `parser`)

On Ollama `0.40+`, importing a GGUF derived from an official thinking family can attach `"renderer"` (such as `"glimmer-1.5"`, `"qwen3"`, or `"gemma4"`) and `"parser"` keys inside the image config JSON blob. When present, Ollama bypasses the GGUF template and re-injects nonzero reasoning budgets (`Reasoning strength: 8.` or `<think>` tags).

When compiling custom builds with `ollama create`:

1. Point `FROM` in your [`Modelfile`](../modelfiles/) directly at the `THINK_LEN=0` patched `.gguf` file (and second `FROM` at `mmproj-*.gguf` for multimodal vision builds).
2. Explicitly declare the matching direct `TEMPLATE` in the `Modelfile` so Ollama does not attach a thinking `renderer` to the image config blob.
3. Verify the resulting tag with a single API probe confirming `thinking` is empty and `content` begins on token 1:

```bash
curl -s http://127.0.0.1:11434/api/chat -d '{
  "model": "local-test:think0",
  "stream": false,
  "options": {"temperature": 0.0, "num_predict": 128},
  "messages": [{"role": "user", "content": "Give the exact byte offsets of e_entry, e_phoff, and e_shoff in a 64-bit ELF64 header."}]
}' | jq '{thinking_len: (.message.thinking // "" | length), content_len: (.message.content | length), preview: .message.content[:120]}'
```

A properly patched image returns `"thinking_len": 0` and `"content_len" > 0` across every prompt.

---

## When NOT to Use `THINK_LEN=0`

Pure Reinforcement-Learning reasoning models whose weights were trained exclusively to solve math and code inside long scratchpads degrade sharply if `<think>` is suppressed. In our empirical audit, `eriktonon/ring-flash2-uncensored:103b-a6b` runs at `286.0 tok/s` with `THINK_LEN=0`, yet drops to `28.6%` (`4/14`) formal precision because its RL policy depends on multi-step `<think>` scratchpad tokens. See [`leaderboards/failure-modes-audit.md`](../../leaderboards/failure-modes-audit.md) and [`recipes/modelfiles/Modelfile.ring-flash2-enable-think`](../modelfiles/Modelfile.ring-flash2-enable-think) for re-enabling Chain-of-Thought on pure-RL models.
