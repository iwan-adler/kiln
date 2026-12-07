//! The transformer itself: Llama-family decoder (Llama 2/3, SmolLM, Qwen2,
//! Mistral-style GQA), written as one explicit forward pass per token with a
//! key/value cache.
//!
//!   x = embed(token)
//!   for each layer:
//!       h  = rmsnorm(x)
//!       q,k,v = h @ Wqkv (+ bias for Qwen2);  rope(q), rope(k);  cache k,v
//!       x += Wo @ attention(q, cache)              (grouped-query attention)
//!       h  = rmsnorm(x)
//!       x += Wdown @ (silu(h @ Wgate) * (h @ Wup))  (SwiGLU)
//!   logits = lm_head(rmsnorm(x))

use crate::json::Json;
use crate::pool::Pool;
use crate::quant::{QVec, QuantKind, SendPtr, Weight};
use crate::safetensors::Checkpoint;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: String,
    pub dim: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: Option<Llama3Scaling>,
    pub max_pos: usize,
    pub tied: bool,
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Llama3Scaling {
    pub factor: f64,
    pub low_freq_factor: f64,
    pub high_freq_factor: f64,
    pub original_max: f64,
}

fn ids(j: Option<&Json>) -> Vec<u32> {
    match j {
        Some(Json::Num(n)) => vec![*n as u32],
        Some(Json::Arr(a)) => a
            .iter()
            .filter_map(|v| v.as_f64())
            .map(|v| v as u32)
            .collect(),
        _ => vec![],
    }
}

impl Config {
    pub fn from_json(j: &Json) -> Result<Config, String> {
        let u = |k: &str| {
            j.get(k)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| format!("config.json: missing {}", k))
        };
        let arch = j
            .get("architectures")
            .and_then(|a| a.as_arr())
            .and_then(|a| a.first())
            .and_then(|a| a.as_str())
            .unwrap_or("LlamaForCausalLM")
            .to_string();
        let supported = ["LlamaForCausalLM", "Qwen2ForCausalLM", "MistralForCausalLM"];
        if !supported.contains(&arch.as_str()) {
            return Err(format!(
                "unsupported architecture {} (supported: {:?})",
                arch, supported
            ));
        }
        let dim = u("hidden_size")?;
        let heads = u("num_attention_heads")?;
        // Older checkpoints use `rope_theta` + `rope_scaling`; newer ones nest
        // both inside `rope_parameters`.
        let rope_params = j.get("rope_parameters").filter(|r| !r.is_null());
        let rope_theta = j
            .get("rope_theta")
            .or(rope_params.and_then(|r| r.get("rope_theta")))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0);
        let rope_scaling = match j
            .get("rope_scaling")
            .filter(|r| !r.is_null())
            .or(rope_params)
        {
            Some(rs) => {
                let ty = rs
                    .get("rope_type")
                    .or(rs.get("type"))
                    .and_then(|t| t.as_str())
                    .unwrap_or("");
                if ty != "llama3" && ty != "default" {
                    return Err(format!("unsupported rope_scaling type {}", ty));
                }
                if ty == "llama3" {
                    let f = |k: &str| {
                        rs.get(k)
                            .and_then(|v| v.as_f64())
                            .ok_or(format!("rope_scaling missing {}", k))
                    };
                    Some(Llama3Scaling {
                        factor: f("factor")?,
                        low_freq_factor: f("low_freq_factor")?,
                        high_freq_factor: f("high_freq_factor")?,
                        original_max: f("original_max_position_embeddings")?,
                    })
                } else {
                    None
                }
            }
            _ => None,
        };
        Ok(Config {
            dim,
            hidden: u("intermediate_size")?,
            layers: u("num_hidden_layers")?,
            heads,
            kv_heads: j
                .get("num_key_value_heads")
                .and_then(|v| v.as_usize())
                .unwrap_or(heads),
            head_dim: j
                .get("head_dim")
                .and_then(|v| v.as_usize())
                .unwrap_or(dim / heads),
            vocab: u("vocab_size")?,
            eps: j
                .get("rms_norm_eps")
                .and_then(|v| v.as_f64())
                .unwrap_or(1e-5) as f32,
            rope_theta,
            rope_scaling,
            max_pos: j
                .get("max_position_embeddings")
                .and_then(|v| v.as_usize())
                .unwrap_or(4096),
            tied: j
                .get("tie_word_embeddings")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            bos: ids(j.get("bos_token_id")).first().copied(),
            eos: ids(j.get("eos_token_id")),
            arch,
        })
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    wqkv: Weight, // q, k, v projections stacked row-wise: one matmul instead of three
    bqkv: Option<Vec<f32>>,
    wo: Weight,
    w13: Weight, // gate and up projections stacked
    w2: Weight,
}

pub struct Model {
    pub cfg: Config,
    embed: Weight,
    lm_head: Option<Weight>, // None => tied to embed
    layers: Vec<Layer>,
    norm: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    pub ctx: usize,
}

pub struct State {
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    scores: Vec<f32>,
    ff: Vec<f32>,
    ff2: Vec<f32>,
    pub logits: Vec<f32>,
    k_cache: Vec<f32>, // [layer][pos][kv_heads*head_dim]
    v_cache: Vec<f32>,
    xq: QVec,
    pub pos: usize,
}

fn stack(parts: Vec<Vec<f32>>) -> Vec<f32> {
    parts.into_iter().flatten().collect()
}

impl Model {
    pub fn load(dir: &Path, quant: QuantKind, ctx: usize) -> Result<Model, String> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("config.json: {}", e))?;
        let cfg = Config::from_json(&Json::parse(&cfg_text)?)?;
        let ck = Checkpoint::open(dir)?;
        Model::from_checkpoint(cfg, &ck, quant, ctx)
    }

    pub fn from_checkpoint(
        cfg: Config,
        ck: &Checkpoint,
        quant: QuantKind,
        ctx: usize,
    ) -> Result<Model, String> {
        let (d, hd) = (cfg.dim, cfg.head_dim);
        let (qd, kvd) = (cfg.heads * hd, cfg.kv_heads * hd);
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |s: &str| format!("model.layers.{}.{}", l, s);
            let t = |s: &str| ck.f32(&p(s));
            let bqkv = if ck.has(&p("self_attn.q_proj.bias")) {
                let zeros = |n: usize, name: &str| {
                    if ck.has(&p(name)) {
                        t(name)
                    } else {
                        Ok(vec![0.0; n])
                    }
                };
                Some(stack(vec![
                    t("self_attn.q_proj.bias")?,
                    zeros(kvd, "self_attn.k_proj.bias")?,
                    zeros(kvd, "self_attn.v_proj.bias")?,
                ]))
            } else {
                None
            };
            layers.push(Layer {
                attn_norm: t("input_layernorm.weight")?,
                ffn_norm: t("post_attention_layernorm.weight")?,
                wqkv: Weight::new(
                    qd + 2 * kvd,
                    d,
                    stack(vec![
                        t("self_attn.q_proj.weight")?,
                        t("self_attn.k_proj.weight")?,
                        t("self_attn.v_proj.weight")?,
                    ]),
                    quant,
                ),
                bqkv,
                wo: Weight::new(d, qd, t("self_attn.o_proj.weight")?, quant),
                w13: Weight::new(
                    2 * cfg.hidden,
                    d,
                    stack(vec![t("mlp.gate_proj.weight")?, t("mlp.up_proj.weight")?]),
                    quant,
                ),
                w2: Weight::new(d, cfg.hidden, t("mlp.down_proj.weight")?, quant),
            });
        }
        let embed = Weight::new(cfg.vocab, d, ck.f32("model.embed_tokens.weight")?, quant);
        let lm_head = if ck.has("lm_head.weight") && !cfg.tied {
            Some(Weight::new(cfg.vocab, d, ck.f32("lm_head.weight")?, quant))
        } else {
            None
        };
        let ctx = ctx.min(cfg.max_pos).max(1);
        let (rope_cos, rope_sin) = rope_tables(&cfg, ctx);
        Ok(Model {
            norm: ck.f32("model.norm.weight")?,
            embed,
            lm_head,
            layers,
            rope_cos,
            rope_sin,
            ctx,
            cfg,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        let mut b = self.embed.bytes() + self.lm_head.as_ref().map_or(0, |w| w.bytes());
        for l in &self.layers {
            b += l.wqkv.bytes() + l.wo.bytes() + l.w13.bytes() + l.w2.bytes();
        }
        b
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let kvd = c.kv_heads * c.head_dim;
        State {
            x: vec![0.0; c.dim],
            h: vec![0.0; c.dim],
            qkv: vec![0.0; (c.heads + 2 * c.kv_heads) * c.head_dim],
            att: vec![0.0; c.heads * c.head_dim],
            scores: vec![0.0; c.heads * self.ctx],
            ff: vec![0.0; 2 * c.hidden],
            ff2: vec![0.0; c.hidden],
            logits: vec![0.0; c.vocab],
            k_cache: vec![0.0; c.layers * self.ctx * kvd],
            v_cache: vec![0.0; c.layers * self.ctx * kvd],
            xq: QVec {
                scales: vec![],
                q: vec![],
            },
            pos: 0,
        }
    }

    /// Feed one token at position `s.pos`; leaves next-token logits in `s.logits`.
    pub fn forward(&self, pool: &Pool, s: &mut State, token: u32) {
        self.forward_inner(pool, s, token, true)
    }

    /// Like `forward` but skips the (vocab-sized) output projection: used while
    /// ingesting a prompt, where only the last position's logits matter.
    pub fn ingest(&self, pool: &Pool, s: &mut State, token: u32) {
        self.forward_inner(pool, s, token, false)
    }

    /// Process a whole prompt in batches of up to 64 tokens: every weight
    /// matrix is read once per batch instead of once per token. Leaves the last
    /// token's logits in `s.logits`. Numerically identical to calling
    /// `forward` token by token.
    pub fn prefill(&self, pool: &Pool, s: &mut State, tokens: &[u32]) {
        for chunk in tokens.chunks(64) {
            self.prefill_chunk(pool, s, chunk);
        }
    }

    fn prefill_chunk(&self, pool: &Pool, s: &mut State, tokens: &[u32]) {
        let c = &self.cfg;
        let n = tokens.len();
        assert!(
            s.pos + n <= self.ctx,
            "context window of {} tokens is full",
            self.ctx
        );
        let (d, hd, nh, nkv) = (c.dim, c.head_dim, c.heads, c.kv_heads);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let qkv_w = qd + 2 * kvd;
        let p0 = s.pos;
        let mut x = vec![0.0f32; n * d];
        let mut h = vec![0.0f32; n * d];
        let mut qkv = vec![0.0f32; n * qkv_w];
        let mut att = vec![0.0f32; n * qd];
        let mut ff = vec![0.0f32; n * 2 * c.hidden];
        let mut ff2 = vec![0.0f32; n * c.hidden];
        for (b, &t) in tokens.iter().enumerate() {
            self.embed.row(t as usize, &mut x[b * d..(b + 1) * d]);
        }
        let half = hd / 2;
        for (li, l) in self.layers.iter().enumerate() {
            for b in 0..n {
                rmsnorm(
                    &mut h[b * d..(b + 1) * d],
                    &x[b * d..(b + 1) * d],
                    &l.attn_norm,
                    c.eps,
                );
            }
            l.wqkv.matmul(pool, &h, n, &mut qkv);
            let base = li * self.ctx * kvd;
            for b in 0..n {
                let row = &mut qkv[b * qkv_w..(b + 1) * qkv_w];
                if let Some(bias) = &l.bqkv {
                    row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
                }
                let pos = p0 + b;
                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                for hh in 0..nh + nkv {
                    rope(&mut row[hh * hd..(hh + 1) * hd], cos, sin);
                }
                s.k_cache[base + pos * kvd..base + (pos + 1) * kvd]
                    .copy_from_slice(&row[qd..qd + kvd]);
                s.v_cache[base + pos * kvd..base + (pos + 1) * kvd]
                    .copy_from_slice(&row[qd + kvd..]);
            }
            // causal attention: (token b, head) pairs in parallel
            let scale = 1.0 / (hd as f32).sqrt();
            let group = nh / nkv;
            let (kc, vc) = (&s.k_cache[base..], &s.v_cache[base..]);
            let qkv_r = &qkv;
            let att_p = SendPtr(att.as_mut_ptr());
            pool.run(n * nh, &|task| {
                let (b, hh) = (task / nh, task % nh);
                let pos = p0 + b;
                let q = &qkv_r[b * qkv_w + hh * hd..b * qkv_w + (hh + 1) * hd];
                let kvh = hh / group;
                let mut sc: Vec<f32> = (0..=pos)
                    .map(|t| {
                        crate::quant::dot_f32(q, &kc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd])
                            * scale
                    })
                    .collect();
                softmax(&mut sc);
                let out = unsafe {
                    std::slice::from_raw_parts_mut(att_p.get().add(b * qd + hh * hd), hd)
                };
                out.fill(0.0);
                for t in 0..=pos {
                    axpy(
                        out,
                        sc[t],
                        &vc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd],
                    );
                }
            });
            l.wo.matmul(pool, &att, n, &mut h);
            x.iter_mut().zip(&h).for_each(|(a, b)| *a += b);
            for b in 0..n {
                rmsnorm(
                    &mut h[b * d..(b + 1) * d],
                    &x[b * d..(b + 1) * d],
                    &l.ffn_norm,
                    c.eps,
                );
            }
            l.w13.matmul(pool, &h, n, &mut ff);
            for b in 0..n {
                let row = &ff[b * 2 * c.hidden..(b + 1) * 2 * c.hidden];
                for i in 0..c.hidden {
                    ff2[b * c.hidden + i] = silu(row[i]) * row[c.hidden + i];
                }
            }
            l.w2.matmul(pool, &ff2, n, &mut h);
            x.iter_mut().zip(&h).for_each(|(a, b)| *a += b);
        }
        s.pos += n;
        s.x.copy_from_slice(&x[(n - 1) * d..]);
        rmsnorm(&mut s.h, &s.x, &self.norm, c.eps);
        let head = self.lm_head.as_ref().unwrap_or(&self.embed);
        head.matvec(pool, &s.h, &mut s.xq, &mut s.logits);
    }

    fn forward_inner(&self, pool: &Pool, s: &mut State, token: u32, want_logits: bool) {
        let c = &self.cfg;
        assert!(
            s.pos < self.ctx,
            "context window of {} tokens is full",
            self.ctx
        );
        let (hd, nh, nkv) = (c.head_dim, c.heads, c.kv_heads);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let pos = s.pos;
        self.embed.row(token as usize, &mut s.x);

        for (li, l) in self.layers.iter().enumerate() {
            // ---- attention
            rmsnorm(&mut s.h, &s.x, &l.attn_norm, c.eps);
            l.wqkv.matvec(pool, &s.h, &mut s.xq, &mut s.qkv);
            if let Some(b) = &l.bqkv {
                s.qkv.iter_mut().zip(b).for_each(|(v, b)| *v += b);
            }
            let half = hd / 2;
            let cos = &self.rope_cos[pos * half..(pos + 1) * half];
            let sin = &self.rope_sin[pos * half..(pos + 1) * half];
            for h in 0..nh + nkv {
                rope(&mut s.qkv[h * hd..(h + 1) * hd], cos, sin);
            }
            let base = li * self.ctx * kvd;
            s.k_cache[base + pos * kvd..base + (pos + 1) * kvd]
                .copy_from_slice(&s.qkv[qd..qd + kvd]);
            s.v_cache[base + pos * kvd..base + (pos + 1) * kvd]
                .copy_from_slice(&s.qkv[qd + kvd..qd + 2 * kvd]);

            let scale = 1.0 / (hd as f32).sqrt();
            let group = nh / nkv;
            let (kc, vc) = (&s.k_cache[base..], &s.v_cache[base..]);
            let q_all = &s.qkv[..qd];
            let att_p = SendPtr(s.att.as_mut_ptr());
            let sc_p = SendPtr(s.scores.as_mut_ptr());
            let ctx = self.ctx;
            pool.run(nh, &|h| {
                let q = &q_all[h * hd..(h + 1) * hd];
                let kvh = h / group;
                let sc =
                    unsafe { std::slice::from_raw_parts_mut(sc_p.get().add(h * ctx), pos + 1) };
                for t in 0..=pos {
                    let k = &kc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    sc[t] = crate::quant::dot_f32(q, k) * scale;
                }
                softmax(sc);
                let out = unsafe { std::slice::from_raw_parts_mut(att_p.get().add(h * hd), hd) };
                out.fill(0.0);
                for t in 0..=pos {
                    let v = &vc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    axpy(out, sc[t], v);
                }
            });
            l.wo.matvec(pool, &s.att, &mut s.xq, &mut s.h);
            s.x.iter_mut().zip(&s.h).for_each(|(x, h)| *x += h);

            // ---- feed-forward (SwiGLU)
            rmsnorm(&mut s.h, &s.x, &l.ffn_norm, c.eps);
            l.w13.matvec(pool, &s.h, &mut s.xq, &mut s.ff);
            let (g, u) = s.ff.split_at(c.hidden);
            for i in 0..c.hidden {
                s.ff2[i] = silu(g[i]) * u[i];
            }
            l.w2.matvec(pool, &s.ff2, &mut s.xq, &mut s.h);
            s.x.iter_mut().zip(&s.h).for_each(|(x, h)| *x += h);
        }

        s.pos += 1;
        if want_logits {
            rmsnorm(&mut s.h, &s.x, &self.norm, c.eps);
            let head = self.lm_head.as_ref().unwrap_or(&self.embed);
            head.matvec(pool, &s.h, &mut s.xq, &mut s.logits);
        }
    }
}

fn rope_tables(c: &Config, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    let half = c.head_dim / 2;
    let mut inv: Vec<f64> = (0..half)
        .map(|i| 1.0 / c.rope_theta.powf((2 * i) as f64 / c.head_dim as f64))
        .collect();
    if let Some(sc) = &c.rope_scaling {
        let low_wl = sc.original_max / sc.low_freq_factor;
        let high_wl = sc.original_max / sc.high_freq_factor;
        for f in inv.iter_mut() {
            let wl = 2.0 * std::f64::consts::PI / *f;
            if wl < high_wl {
                // high frequency: unchanged
            } else if wl > low_wl {
                *f /= sc.factor;
            } else {
                let smooth = (sc.original_max / wl - sc.low_freq_factor)
                    / (sc.high_freq_factor - sc.low_freq_factor);
                *f = (1.0 - smooth) * *f / sc.factor + smooth * *f;
            }
        }
    }
    let (mut cos, mut sin) = (
        Vec::with_capacity(ctx * half),
        Vec::with_capacity(ctx * half),
    );
    for p in 0..ctx {
        for f in &inv {
            // match the reference implementation, which forms the angle in f32
            let a = (p as f32) * (*f as f32);
            cos.push(a.cos());
            sin.push(a.sin());
        }
    }
    (cos, sin)
}

/// Rotate pairs (x[i], x[i + d/2]) — the "rotate_half" convention used by
/// Hugging Face checkpoints (not the interleaved pairs of the original paper).
#[inline]
fn rope(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    for i in 0..half {
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * cos[i] - b * sin[i];
        x[i + half] = b * cos[i] + a * sin[i];
    }
}

pub fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let r = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = w[i] * (x[i] * r);
    }
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

#[inline]
fn axpy(out: &mut [f32], a: f32, x: &[f32]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o += a * v;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
