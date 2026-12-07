# kiln

**An LLM inference engine written from scratch in Rust. Zero dependencies.**

kiln loads real Hugging Face checkpoints (Llama 3.2, Qwen2.5, SmolLM2) and
runs them on a CPU. Everything between the `.safetensors` file and the text on
your screen is hand-written: the JSON parser, the safetensors reader, the regex
engine and BPE tokenizer, the transformer forward pass, int8/int4 quantization,
the AVX2 SIMD kernels, the thread pool, and the sampler.

```
$ cargo build --release
$ scripts/download.sh smollm2
$ ./target/release/kiln chat models/SmolLM2-360M-Instruct
```

`Cargo.toml` has an empty `[dependencies]` section. There's no PyTorch, no
llama.cpp and no BLAS.

## Why it's interesting

| | |
|---|---|
| **Exact** | Golden tests show kiln reproduces the logits of Hugging Face `transformers` to within 1e-4 for three architectures. It also reproduces the reference `tokenizers` library's token ids on tricky Unicode, code, numbers and whitespace. |
| **Fast** | Generates tokens **1.8x faster than PyTorch** on Llama-3.2-1B-sized models, and 2.8x faster than PyTorch fp32 (benchmarks below). |
| **Small** | 4-bit weights shrink a 1.2B-parameter model from 4.9 GB to 0.77 GB. |
| **Readable** | About 3.5k lines of Rust. The whole forward pass is in one file ([`src/model.rs`](src/model.rs)). |

## Benchmarks

Four vCPUs (AVX2) on a cloud VM. Both engines get the same task: a 128-token
prompt, then 128 tokens of greedy generation with a KV cache. kiln runs
`kiln bench`, and PyTorch 2.x runs `transformers` with `inference_mode` (see
[`tools/make_bench_model.py`](tools/make_bench_model.py)). Speed doesn't depend
on the weight values, so the checkpoints have the exact shapes of the real
models.

**Llama-3.2-1B shape** (1.24B params, 16 layers, GQA 32/8, vocab 128k)

| engine | weights | memory | prompt tok/s | generate tok/s |
|---|---|---:|---:|---:|
| PyTorch | fp32 | 4.9 GB | 96.8 | 5.3 |
| PyTorch | bf16 | 2.5 GB | **237.5** | 8.4 |
| kiln | f32 | 4.9 GB | 45.9 | 5.2 |
| kiln | q8 | 1.4 GB | 53.2 | 13.4 |
| kiln | q4 | 0.77 GB | 52.1 | **15.0** |

**SmolLM2-360M shape** (362M params, 32 layers, GQA 15/5)

| engine | weights | memory | prompt tok/s | generate tok/s |
|---|---|---:|---:|---:|
| PyTorch | fp32 | 1.4 GB | 254.0 | 11.3 |
| PyTorch | bf16 | 0.7 GB | **520.4** | 10.2 |
| kiln | f32 | 1.4 GB | 105.0 | 13.9 |
| kiln | q8 | 0.41 GB | 134.8 | 31.8 |
| kiln | q4 | 0.23 GB | 110.7 | **37.0** |

To be clear about the trade-off: PyTorch is still faster at processing prompts
(it uses a vendor-tuned matrix-multiply library), and kiln is faster at
generating, which is the part you wait for. Generating one token is
memory-bound: every weight is read once per token. Quantized weights plus
integer SIMD dot products cut that traffic by 4 to 8 times.

## How it works

```
tokenizer.json ─► regex pre-tokenizer ─► byte-level BPE ─► token ids
                                                              │
model.safetensors ─► f32/bf16/f16 ─► quantize (q8/q4) ─► Transformer ◄─ KV cache
                                                              │
                              logits ─► repetition penalty / temperature / top-k / top-p ─► next token
```

| file | what it does |
|---|---|
| [`model.rs`](src/model.rs) | Llama-family decoder: RMSNorm, RoPE (including Llama 3 frequency scaling), grouped-query attention, SwiGLU MLP, a KV cache, batched prompt prefill, and Qwen2 QKV biases. |
| [`quant.rs`](src/quant.rs) | Q8_0 and Q4_0 block quantization, plus AVX2/FMA kernels. Activations are quantized to int8 so the inner loop is integer math (the `maddubs` sign trick). Batched kernels reuse each weight block across 4 tokens. Scalar fallbacks are tested against the SIMD versions. |
| [`pool.rs`](src/pool.rs) | A persistent spin-then-sleep thread pool. A token needs about 100 parallel matmuls, so wake-up latency matters more than throughput. |
| [`tokenizer.rs`](src/tokenizer.rs) | Byte-level BPE compatible with `tokenizer.json`: added/special tokens, `Split`/`ByteLevel`/`Digits` pre-tokenizers, `ignore_merges`, and streaming UTF-8 decoding. |
| [`regex.rs`](src/regex.rs) | A backtracking regex engine (leftmost-first alternation, lookahead, `\p{L}`/`\p{N}` from generated Unicode tables). It's needed because getting the split exactly right is the only way to match the reference token ids. |
| [`safetensors.rs`](src/safetensors.rs), [`json.rs`](src/json.rs) | The checkpoint format and the parser for its header, including sharded checkpoints and bf16/f16 conversion. |
| [`sampler.rs`](src/sampler.rs) | Greedy, temperature, top-k, nucleus and repetition penalty, with a seeded RNG for reproducible output. |
| [`chat.rs`](src/chat.rs) | ChatML and Llama 3 chat formats, detected from the special tokens. |

### Things that were subtle

* **RoPE pairing.** Hugging Face checkpoints rotate `(x[i], x[i + d/2])` ("rotate_half"), not the interleaved `(x[2i], x[2i+1])` from the paper. If you get it wrong, the model still runs and produces fluent-looking garbage.
* **Config drift.** Newer `transformers` versions nest `rope_theta` and the scaling settings inside `rope_parameters`. The golden tests caught this: positions after the first silently used the wrong frequencies.
* **Tokenizer splitting.** Token ids only match if the pre-tokenizer regex behaves exactly like Oniguruma's, including `\s+(?!\S)`, so that `"x   y"` splits as `"x", "  ", " y"`.
* **int8 overflow.** `_mm256_maddubs_epi16` multiplies unsigned by signed bytes, so kiln multiplies `|x|` by `w·sign(x)`. That's only safe because quantization clamps to ±127, never -128.

## Usage

```
kiln generate <model-dir> -p "Explain RoPE in one paragraph" [-q q4] [--temp 0]
kiln chat     <model-dir> [--system "You are a pirate."]
kiln bench    <model-dir> -q q8
kiln ppl      <model-dir> some.txt -n 1024      # perplexity, for comparing quantization levels
kiln tokenize <model-dir> "Hello, world!"
kiln info     <model-dir>
```

Supported models are Hugging Face `LlamaForCausalLM`, `Qwen2ForCausalLM` and
`MistralForCausalLM` checkpoints in safetensors format (f32, f16 or bf16). Use
`scripts/download.sh smollm2|qwen|llama` to fetch one.

In chat, the KV cache persists between turns, so each reply only processes the
new message.

## Testing

```
cargo test --release                  # unit + golden tests
KILN_NO_SIMD=1 cargo test --release   # same tests on the scalar kernels
```

* `tests/golden.rs` compares kiln against fixtures generated by
  [`tools/make_fixtures.py`](tools/make_fixtures.py):
  * Logits for a Llama model with GQA, a Llama 3 model with RoPE scaling, tied
    embeddings and bf16 storage, and a Qwen2 model with attention biases.
    The tolerance is 1e-4 at every position.
  * Q8/Q4 error bounds.
  * Batched prefill must equal token-by-token decoding.
  * Token ids from three tokenizer styles (GPT-2, Llama 3 regex, split digits)
    on 14 adversarial strings, plus decode round-trips.
* Unit tests cover the JSON parser, f16/bf16 conversion, regex features, the
  thread pool (2,000 rounds with exactly-once execution), the sampler's
  statistics and SIMD/scalar agreement.

## Limitations

* CPU only, with AVX2 on x86-64 and scalar code elsewhere. No GPU backend.
* Prompt processing is slower than PyTorch's BLAS-backed GEMM. A
  cache-blocked GEMM micro-kernel is the obvious next step.
* No tokenizer normalizers (NFC). Text is assumed to already be normalized.
* Weights are quantized at load time. There's no pre-quantized file format
  yet.

## License

MIT
