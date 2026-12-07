//! Golden tests: kiln must reproduce the reference implementation's logits and
//! token ids exactly (up to float rounding). Fixtures come from
//! tools/make_fixtures.py.

use kiln::json::Json;
use kiln::model::Model;
use kiln::pool::Pool;
use kiln::quant::QuantKind;
use kiln::tokenizer::Tokenizer;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn nums(j: &Json) -> Vec<f64> {
    j.as_arr()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect()
}

/// Returns (max abs error on last logits, fraction of positions whose argmax matches).
fn check_model(name: &str, quant: QuantKind, threads: usize) -> (f32, f32) {
    let dir = fixture(name);
    let exp = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let tokens: Vec<u32> = nums(exp.get("tokens").unwrap())
        .iter()
        .map(|&t| t as u32)
        .collect();
    let argmax: Vec<usize> = nums(exp.get("argmax").unwrap())
        .iter()
        .map(|&t| t as usize)
        .collect();
    let last: Vec<f64> = nums(exp.get("last_logits").unwrap());
    let sums: Vec<f64> = nums(exp.get("all_logits_sum").unwrap());

    let model = Model::load(&dir, quant, 256).unwrap();
    let pool = Pool::new(threads);
    let mut st = model.new_state();
    let mut hits = 0;
    for (i, &t) in tokens.iter().enumerate() {
        model.forward(&pool, &mut st, t);
        if kiln::sampler::argmax(&st.logits) == argmax[i] {
            hits += 1;
        }
        if quant == QuantKind::F32 {
            let s: f64 = st.logits.iter().map(|&v| v as f64).sum();
            assert!(
                (s - sums[i]).abs() < 1e-3 * (1.0 + sums[i].abs()),
                "{} pos {}: logit sum {} vs {}",
                name,
                i,
                s,
                sums[i]
            );
        }
    }
    let err = st
        .logits
        .iter()
        .zip(&last)
        .map(|(a, b)| (*a as f64 - b).abs() as f32)
        .fold(0.0, f32::max);
    (err, hits as f32 / tokens.len() as f32)
}

#[test]
fn llama_gqa_matches_reference() {
    let (err, acc) = check_model("llama_gqa", QuantKind::F32, 4);
    assert!(err < 1e-4, "max logit error {}", err);
    assert_eq!(acc, 1.0);
}

#[test]
fn llama3_rope_scaling_tied_bf16_matches_reference() {
    let (err, acc) = check_model("llama3_tied_bf16", QuantKind::F32, 3);
    assert!(err < 1e-4, "max logit error {}", err);
    assert_eq!(acc, 1.0);
}

#[test]
fn qwen2_biases_match_reference() {
    let (err, acc) = check_model("qwen2_bias", QuantKind::F32, 1);
    assert!(err < 1e-4, "max logit error {}", err);
    assert_eq!(acc, 1.0);
}

#[test]
fn quantized_models_stay_close() {
    for name in ["llama_gqa", "llama3_tied_bf16", "qwen2_bias"] {
        let (e8, a8) = check_model(name, QuantKind::Q8, 4);
        let (e4, a4) = check_model(name, QuantKind::Q4, 4);
        eprintln!("{name}: q8 err {e8:.4} argmax {a8:.2} | q4 err {e4:.4} argmax {a4:.2}");
        assert!(e8 < 0.05 && a8 >= 0.9, "{name} q8: err {e8} acc {a8}");
        assert!(e4 < 0.5 && a4 >= 0.5, "{name} q4: err {e4} acc {a4}");
    }
}

#[test]
fn tokenizers_match_reference() {
    for style in ["tok_gpt2", "tok_llama3", "tok_digits"] {
        let dir = fixture(style);
        let tok = Tokenizer::from_file(&dir.join("tokenizer.json")).unwrap();
        let cases =
            Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
        for c in cases.as_arr().unwrap() {
            let text = c.get("text").unwrap().as_str().unwrap();
            let want: Vec<u32> = nums(c.get("ids").unwrap())
                .iter()
                .map(|&v| v as u32)
                .collect();
            let got = tok.encode(text);
            assert_eq!(got, want, "{style}: {:?}", text);
            assert_eq!(tok.decode(&got), text, "{style}: round trip");
        }
    }
}

#[test]
fn batched_prefill_equals_token_by_token() {
    for (name, quant) in [
        ("llama_gqa", QuantKind::F32),
        ("qwen2_bias", QuantKind::Q8),
        ("llama3_tied_bf16", QuantKind::Q4),
    ] {
        let dir = fixture(name);
        let model = Model::load(&dir, quant, 256).unwrap();
        let pool = Pool::new(4);
        let tokens: Vec<u32> = (0..150).map(|i| (i * 37 % 500) as u32).collect();
        let mut a = model.new_state();
        for &t in &tokens {
            model.forward(&pool, &mut a, t);
        }
        let mut b = model.new_state();
        model.prefill(&pool, &mut b, &tokens[..149]);
        model.forward(&pool, &mut b, tokens[149]);
        let err = a
            .logits
            .iter()
            .zip(&b.logits)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(err < 1e-4, "{name}: prefill diverged by {err}");
    }
}
