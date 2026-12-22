---
title: KV Prefix-Cache Diff Inspector
emoji: 🩻
colorFrom: blue
colorTo: red
sdk: static
pinned: true
license: mit
short_description: Visual KV prefix-cache block ruler & UTF-8 byte diff
---

# KV Prefix-Cache Diff Inspector (`prompt-cache-xray`)

100% client-side static inspector for [`FreeholdLabs/prompt-cache-xray`](https://github.com/FreeholdLabs/prompt-cache-xray).

Paste or load any two consecutive OpenAI, Anthropic, Gemini-OpenAI, `vLLM`, `SGLang`, `llama.cpp`, or `TensorFold` JSON request payloads (`Turn N-1` vs `Turn N`) to inspect:
- **16-Token & 64-Token Paged-Attention Block Ruler** (`#22c55e` matched pages → `#ef4444` invalidation boundary)
- **Auto-Scrolled UTF-8 Byte Waterfall** + **Exact JSON AST Bust Path**
- **Read-Only `[Simulate Prefix Fix]`** previewing recovered KV blocks when volatile timestamps, `<memory_context>` system mutations, or tool-key ordering drift are normalised
- **`[Export Redacted Prefix-Diff SVG]`** generating a shareable dark-lab geometry receipt with **zero raw prompt text**
