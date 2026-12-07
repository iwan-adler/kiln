"""Create randomly-initialised checkpoints with the exact shapes of real models,
for speed benchmarks (speed does not depend on the weight values), and time
PyTorch on the same checkpoint for comparison.

  python tools/make_bench_model.py smollm2-360m /tmp/bench-360m
  python tools/make_bench_model.py llama3.2-1b  /tmp/bench-1b
"""
import sys, os, time, shutil, torch
from transformers import LlamaConfig, LlamaForCausalLM

SHAPES = {
    "smollm2-360m": dict(vocab_size=49152, hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
                         num_attention_heads=15, num_key_value_heads=5, rope_theta=100000.0,
                         tie_word_embeddings=True, max_position_embeddings=8192),
    "llama3.2-1b": dict(vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
                        num_attention_heads=32, num_key_value_heads=8, rope_theta=500000.0, tie_word_embeddings=True,
                        max_position_embeddings=131072, head_dim=64,
                        rope_scaling={"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0,
                                      "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}),
}
name, out = sys.argv[1], sys.argv[2]
torch.manual_seed(0)
cfg = LlamaConfig(**SHAPES[name])
model = LlamaForCausalLM(cfg).eval()
if not os.path.exists(os.path.join(out, "model.safetensors")):
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    shutil.copy(os.path.join(os.path.dirname(__file__), "..", "tests/fixtures/tok_gpt2/tokenizer.json"), out)
    model.to(torch.float32)
print(f"{name}: {sum(p.numel() for p in model.parameters())/1e6:.0f}M params")

# PyTorch baseline: same protocol as `kiln bench` (128-token prompt, 128 greedy tokens, KV cache)
torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
for dtype in (torch.float32, torch.bfloat16):
    model.to(dtype)
    ids = torch.randint(0, cfg.vocab_size, (1, 128))
    with torch.inference_mode():
        t0 = time.time()
        out_ = model(ids, use_cache=True)
        pf = 128 / (time.time() - t0)
        past, tok = out_.past_key_values, out_.logits[:, -1:].argmax(-1)
        t1 = time.time()
        for _ in range(128):
            o = model(tok, past_key_values=past, use_cache=True)
            past, tok = o.past_key_values, o.logits[:, -1:].argmax(-1)
        dc = 128 / (time.time() - t1)
    print(f"pytorch {str(dtype):15s} threads={torch.get_num_threads()} prefill={pf:.1f} tok/s decode={dc:.1f} tok/s")
