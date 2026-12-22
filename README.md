# `prompt-cache-xray`

**Zero-dependency KV prefix-cache diff proxy, paged-attention block ruler, and UTF-8 byte waterfall.**

[![MIT Licence](https://img.shields.io/badge/licence-MIT-22c55e)](LICENSE)
[![Python 3.9+ Stdlib Only](https://img.shields.io/badge/python-3.9%2B%20stdlib%20only-38bdf8)](xray.py)
[![Static HF Space](https://img.shields.io/badge/HF%20Space-KV%20Diff%20Inspector-ef4444)](https://huggingface.co/spaces/FreeholdLabs/kv-cache-diff-inspector)

When a 120K-token multi-turn session drops to `cached_tokens: 0`, server logs rarely tell you *which byte* invalidated the KV prefix. A single volatile ISO timestamp in `messages[0]`, a dynamic `<memory_context>` block appended by a chat UI, or non-deterministic `tools[]` ordering destroys every paged-attention block after the divergence point.

`xray.py` is a single-file Python 3 standard-library proxy (`0` `pip` packages) that sits transparently between any client (`Open WebUI`, `Claude Code`, `Antigravity`, `Cursor`, `Cline`) and any upstream inference endpoint:
- **OpenAI** (`usage.prompt_tokens_details.cached_tokens`)
- **Anthropic** (`/v1/messages` `usage.cache_read_input_tokens`)
- **Gemini** (`/v1beta/openai/` OpenAI-compatible payloads)
- **Local Engines** (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`, `Ollama`)

---

## Quick Start (Zero Dependencies)

```bash
curl -fsSLO https://raw.githubusercontent.com/FreeholdLabs/prompt-cache-xray/main/xray.py

# Proxy local port :8899 -> upstream :8888 and serve the Dark-Lab Inspector on :8799
python3 xray.py --target http://127.0.0.1:8888 --listen 8899 --ui 8799
```

Point your client's base URL to `http://127.0.0.1:8899/v1` (or `/v1beta/openai/`) and open **`http://127.0.0.1:8799`**.

---

## What `:8799` Shows Immediately

1. **16-Token / 64-Token Paged-Attention Block Ruler:** Toggle between `16-token` (`vLLM` / `llama.cpp`) and `64-token` (`SGLang` / `FlashInfer`) page granularity. Matched prefix blocks render in `#22c55e` green and snap to `#ef4444` red at the exact invalidated page boundary.
2. **Auto-Scrolled Turn `N-1` vs Turn `N` UTF-8 Byte Waterfall:** Jumps directly to the **First Divergent Byte**, resolving its exact **JSON AST path** (`messages[0].content@byte:52`, `tools[0].function.name@byte:0`, `system[0].text@byte:57`), **invalidated KV tokens**, and **wasted prefill seconds**.
3. **Read-Only `[Simulate Prefix Fix]` Toggle:** Previews how many KV blocks survive once volatile timestamps, `<memory_context>` mutations, and unsorted `tools[]` schemas are normalised — without modifying live wire traffic.
4. **`[Export Redacted Prefix-Diff SVG]`:** Exports a shareable dark-lab SVG receipt containing block-ruler geometry, AST path, byte offset, and wasted prefill telemetry while **stripping 100% of raw prompt text and auth headers**.

---

## Running Unit & Smoke Tests

```bash
python3 -m unittest discover -s tests -v
```

---

Built by **[FreeholdLabs](https://github.com/FreeholdLabs)** · MIT Licence · Companion to [`spark-1s-cache-kit`](https://github.com/FreeholdLabs/spark-1s-cache-kit) and [`served-model-biopsy`](https://github.com/FreeholdLabs/served-model-biopsy).

*Independent third-party air-gap attestation, custom MCP PII vault connectors, or sovereign enclave deployment: [freeholdlabs.org/advisory](https://freeholdlabs.org/advisory) · `advisory@freeholdlabs.org` (4-field zero-tracker scoping brief; optional PGP key).*
