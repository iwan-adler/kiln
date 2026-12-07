"""Build golden test fixtures from the reference implementations.

* Tiny randomly-initialised models in three architectures (Llama with GQA,
  Llama 3 RoPE scaling with tied embeddings stored as bf16, Qwen2 with QKV
  biases), saved as safetensors together with the logits Hugging Face
  transformers produces for a fixed token sequence.
* Byte-level BPE tokenizers in three pre-tokenizer styles, trained with the
  `tokenizers` library, with reference encodings for tricky strings.

kiln's integration tests load these and must reproduce the numbers.
Usage: python tools/make_fixtures.py   (needs torch, transformers, tokenizers)
"""
import json, os, glob, torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders, Regex

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures")
torch.manual_seed(0)
TOKENS = [1, 17, 300, 5, 5, 42, 511, 0, 77, 128, 256, 3, 99, 400, 12, 7, 64, 2, 310, 45]

def save_model(name, model, dtype):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    model = model.eval()
    # scale up weights a little so the test is sensitive to every component
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif "bias" in n:
                p.copy_(0.3 * torch.randn_like(p))
    model.to(dtype)
    model.save_pretrained(d, safe_serialization=True)
    model.to(torch.float32)
    with torch.no_grad():
        logits = model(torch.tensor([TOKENS])).logits[0]
    json.dump({"tokens": TOKENS,
               "argmax": logits.argmax(-1).tolist(),
               "last_logits": logits[-1].tolist(),
               "all_logits_sum": logits.sum(-1).tolist()},
              open(os.path.join(d, "expected.json"), "w"))
    for f in ("generation_config.json",):
        p = os.path.join(d, f)
        if os.path.exists(p):
            os.remove(p)
    print("model", name, sum(p.numel() for p in model.parameters()), "params")

common = dict(vocab_size=512, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
              rms_norm_eps=1e-5)
save_model("llama_gqa", LlamaForCausalLM(LlamaConfig(**common, rope_theta=10000.0, tie_word_embeddings=False)), torch.float32)
save_model("llama3_tied_bf16", LlamaForCausalLM(LlamaConfig(**common, rope_theta=500000.0, tie_word_embeddings=True,
    rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                  "original_max_position_embeddings": 32})), torch.bfloat16)
save_model("qwen2_bias", Qwen2ForCausalLM(Qwen2Config(**common, rope_theta=1000000.0, tie_word_embeddings=True)), torch.float32)

# ---------------------------------------------------------------- tokenizers
corpus = []
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py")))[:60]:
    corpus.append(open(f, encoding="utf-8", errors="ignore").read())
corpus += ["Ünïcödé façade naïve café — 日本語のテキスト、中文文本。 Ελληνικά русский текст 🙂🚀 2024-12-07 3.14159"] * 50

LLAMA3 = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
styles = {
    "gpt2": pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
    "llama3": pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(LLAMA3), behavior="isolated", invert=False),
                                       pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)]),
    "digits": pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                       pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)]),
}
SAMPLES = [
    "Hello, world! This is kiln.",
    "  leading spaces and trailing   ",
    "I'm sure they'll say we've DONE it, haven't we? YOU'LL see.",
    "def f(x):\n    return x**2  # square\n\n\nprint(f(12345678))",
    "Prices: $1,299.99 (or 1299,99 €) on 2024-12-07 at 23:59:60",
    "naïve café façade — Ünïcödé “quotes” ‘single’",
    "日本語のテキストと中文文本、한국어 텍스트",
    "emoji 🙂🚀👩‍💻 and combining é marks",
    "tabs\tand\r\nwindows\r\nnewlines\n\n\n  \n",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
    "a" * 300 + " " + "b" * 5,
    "",
    "   ",
    "x" + " " * 40 + "y",
]
for name, pre in styles.items():
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=3000, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"])
    tok.train_from_iterator(corpus, trainer)
    d = os.path.join(OUT, "tok_" + name)
    os.makedirs(d, exist_ok=True)
    tok.save(os.path.join(d, "tokenizer.json"))
    cases = [{"text": s, "ids": tok.encode(s).ids} for s in SAMPLES]
    json.dump(cases, open(os.path.join(d, "expected.json"), "w"), ensure_ascii=False, indent=0)
    print("tokenizer", name, tok.get_vocab_size())
