use kiln::chat::Template;
use kiln::model::{Model, State};
use kiln::pool::Pool;
use kiln::quant::QuantKind;
use kiln::sampler::{Sampler, SamplerConfig};
use kiln::tokenizer::{StreamDecoder, Tokenizer};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const USAGE: &str = "kiln — run LLMs with code you can read

USAGE:
  kiln generate <model-dir> -p <prompt> [options]   complete a prompt
  kiln chat     <model-dir> [options]               interactive chat
  kiln bench    <model-dir> [options]               measure load / prefill / decode speed
  kiln ppl      <model-dir> <text-file> [options]   perplexity on a text file
  kiln tokenize <model-dir> <text>                  show token ids and pieces
  kiln info     <model-dir>                         print model architecture

OPTIONS:
  -q, --quant <f32|q8|q4>   weight format (default q8)
  -t, --threads <n>         worker threads (default: all cores)
  -n, --max-tokens <n>      tokens to generate (default 256)
      --temp <f>            temperature, 0 = greedy (default 0.7)
      --top-k <n>           (default 40)
      --top-p <f>           (default 0.9)
      --repeat-penalty <f>  (default 1.1)
      --seed <n>            RNG seed (default: time)
      --ctx <n>             context window to allocate (default 4096)
      --system <text>       system prompt for chat
      --raw                 generate: don't wrap the prompt in the chat template
";

struct Opts {
    positional: Vec<String>,
    prompt: Option<String>,
    quant: QuantKind,
    threads: usize,
    max_tokens: usize,
    sampler: SamplerConfig,
    seed: u64,
    ctx: usize,
    system: Option<String>,
    raw: bool,
}

fn parse_args(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        positional: vec![],
        prompt: None,
        quant: QuantKind::Q8,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        max_tokens: 256,
        sampler: SamplerConfig::default(),
        seed: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64,
        ctx: 4096,
        system: None,
        raw: false,
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut val = || -> Result<String, String> {
            i += 1;
            args.get(i).cloned().ok_or(format!("{} needs a value", a))
        };
        let num = |s: String| {
            s.parse::<f64>()
                .map_err(|_| format!("bad number for {}", a))
        };
        match a {
            "-p" | "--prompt" => o.prompt = Some(val()?),
            "-q" | "--quant" => {
                o.quant = QuantKind::parse(&val()?).ok_or("quant must be f32, q8 or q4")?
            }
            "-t" | "--threads" => o.threads = num(val()?)? as usize,
            "-n" | "--max-tokens" => o.max_tokens = num(val()?)? as usize,
            "--temp" => o.sampler.temperature = num(val()?)? as f32,
            "--top-k" => o.sampler.top_k = num(val()?)? as usize,
            "--top-p" => o.sampler.top_p = num(val()?)? as f32,
            "--repeat-penalty" => o.sampler.repeat_penalty = num(val()?)? as f32,
            "--seed" => o.seed = num(val()?)? as u64,
            "--ctx" => o.ctx = num(val()?)? as usize,
            "--system" => o.system = Some(val()?),
            "--raw" => o.raw = true,
            "-h" | "--help" => return Err(String::new()),
            _ if a.starts_with('-') && a.len() > 1 => return Err(format!("unknown option {}", a)),
            _ => o.positional.push(a.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{}", USAGE);
        std::process::exit(2);
    }
    let cmd = args[0].clone();
    let opts = match parse_args(&args[1..]) {
        Ok(o) => o,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("error: {}\n", e);
            }
            eprint!("{}", USAGE);
            std::process::exit(2);
        }
    };
    let res = match cmd.as_str() {
        "generate" => cmd_generate(&opts),
        "chat" => cmd_chat(&opts),
        "bench" => cmd_bench(&opts),
        "ppl" => cmd_ppl(&opts),
        "tokenize" => cmd_tokenize(&opts),
        "info" => cmd_info(&opts),
        _ => Err(format!("unknown command {}\n\n{}", cmd, USAGE)),
    };
    if let Err(e) = res {
        eprintln!("error: {}", e);
        std::process::exit(1);
    }
}

fn model_dir(o: &Opts) -> Result<PathBuf, String> {
    o.positional
        .first()
        .map(PathBuf::from)
        .ok_or_else(|| "missing <model-dir>".to_string())
}

struct Loaded {
    model: Model,
    tok: Tokenizer,
    pool: Pool,
    load_secs: f64,
}

fn load(o: &Opts) -> Result<Loaded, String> {
    let dir = model_dir(o)?;
    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&dir.join("tokenizer.json"))?;
    let model = Model::load(&dir, o.quant, o.ctx)?;
    let load_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[kiln] {} · {} layers · dim {} · {:?} weights {:.0} MB · {} threads · loaded in {:.2}s",
        model.cfg.arch,
        model.cfg.layers,
        model.cfg.dim,
        o.quant,
        model.weight_bytes() as f64 / 1e6,
        o.threads,
        load_secs
    );
    Ok(Loaded {
        model,
        tok,
        pool: Pool::new(o.threads),
        load_secs,
    })
}

fn stop_set(l: &Loaded, tmpl: Template, dir: &Path) -> Vec<u32> {
    let mut stops = tmpl.stop_tokens(&l.tok);
    stops.extend(&l.model.cfg.eos);
    // generation_config.json may list extra end-of-turn ids
    if let Ok(t) = std::fs::read_to_string(dir.join("generation_config.json")) {
        if let Ok(j) = kiln::json::Json::parse(&t) {
            match j.get("eos_token_id") {
                Some(kiln::json::Json::Num(n)) => stops.push(*n as u32),
                Some(kiln::json::Json::Arr(a)) => {
                    stops.extend(a.iter().filter_map(|v| v.as_f64()).map(|v| v as u32))
                }
                _ => {}
            }
        }
    }
    stops
}

/// Feed `tokens`, then sample until a stop token or `max` tokens, streaming text.
/// Returns (generated ids, prefill tok/s, decode tok/s).
#[allow(clippy::too_many_arguments)]
fn run(
    l: &Loaded,
    st: &mut State,
    sampler: &mut Sampler,
    history: &mut Vec<u32>,
    tokens: &[u32],
    max: usize,
    stops: &[u32],
    out: &mut dyn Write,
) -> (Vec<u32>, f64, f64) {
    let t0 = Instant::now();
    l.model.prefill(&l.pool, st, tokens);
    history.extend_from_slice(tokens);
    let prefill = tokens.len() as f64 / t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut dec = StreamDecoder::default();
    let mut gen = Vec::new();
    while gen.len() < max && st.pos < l.model.ctx {
        let next = sampler.sample(&mut st.logits, history);
        if stops.contains(&next) {
            break;
        }
        gen.push(next);
        history.push(next);
        let _ = write!(out, "{}", dec.push(&l.tok.token_bytes(next)));
        let _ = out.flush();
        if st.pos >= l.model.ctx {
            break;
        }
        l.model.forward(&l.pool, st, next);
    }
    let decode = gen.len() as f64 / t1.elapsed().as_secs_f64();
    (gen, prefill, decode)
}

fn cmd_generate(o: &Opts) -> Result<(), String> {
    let l = load(o)?;
    let dir = model_dir(o)?;
    let prompt = o.prompt.clone().ok_or("generate needs -p <prompt>")?;
    let tmpl = if o.raw {
        Template::Plain
    } else {
        Template::detect(&l.tok)
    };
    let text = if tmpl == Template::Plain {
        prompt.clone()
    } else {
        let mut s = String::new();
        if let Some(sys) = &o.system {
            s += &tmpl.message("system", sys, true);
        }
        s += &tmpl.message("user", &prompt, s.is_empty());
        s + tmpl.assistant_prefix()
    };
    let mut ids = l.tok.encode(&text);
    if tmpl == Template::Plain {
        if let Some(b) = l.model.cfg.bos {
            if l.tok.token_id("<|begin_of_text|>") == Some(b) {
                ids.insert(0, b);
            }
        }
        print!("{}", prompt);
    }
    let mut st = l.model.new_state();
    let mut sampler = Sampler::new(o.sampler.clone(), o.seed);
    let stops = stop_set(&l, tmpl, &dir);
    let mut hist = Vec::new();
    let (gen, pf, dc) = run(
        &l,
        &mut st,
        &mut sampler,
        &mut hist,
        &ids,
        o.max_tokens,
        &stops,
        &mut std::io::stdout(),
    );
    println!();
    eprintln!(
        "[kiln] prompt {} tok @ {:.1} tok/s · generated {} tok @ {:.1} tok/s",
        ids.len(),
        pf,
        gen.len(),
        dc
    );
    Ok(())
}

fn cmd_chat(o: &Opts) -> Result<(), String> {
    let l = load(o)?;
    let dir = model_dir(o)?;
    let tmpl = Template::detect(&l.tok);
    if tmpl == Template::Plain {
        return Err("this model has no chat template; use `kiln generate --raw`".into());
    }
    let stops = stop_set(&l, tmpl, &dir);
    let mut st = l.model.new_state();
    let mut sampler = Sampler::new(o.sampler.clone(), o.seed);
    let mut hist = Vec::new();
    let sys = o
        .system
        .clone()
        .unwrap_or_else(|| "You are a helpful assistant.".to_string());
    let mut pending = tmpl.message("system", &sys, true);
    eprintln!("[kiln] chat ready — type a message, /reset to clear, Ctrl-D to quit");
    let stdin = std::io::stdin();
    loop {
        eprint!("\n> ");
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            break;
        }
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg == "/reset" {
            st = l.model.new_state();
            hist.clear();
            pending = tmpl.message("system", &sys, true);
            eprintln!("[kiln] conversation cleared");
            continue;
        }
        // KV cache persists across turns: only the new text is processed
        let text = format!(
            "{}{}{}",
            pending,
            tmpl.message("user", msg, false),
            tmpl.assistant_prefix()
        );
        let ids = l.tok.encode(&text);
        if st.pos + ids.len() + 16 >= l.model.ctx {
            eprintln!("[kiln] context full — use /reset");
            continue;
        }
        let budget = o.max_tokens.min(l.model.ctx - st.pos - ids.len());
        let (gen, _, dc) = run(
            &l,
            &mut st,
            &mut sampler,
            &mut hist,
            &ids,
            budget,
            &stops,
            &mut std::io::stdout(),
        );
        // close the assistant turn so the next user message follows the template
        pending = match tmpl {
            Template::ChatMl => "<|im_end|>\n".into(),
            Template::Llama3 => "<|eot_id|>".into(),
            Template::Plain => String::new(),
        };
        eprintln!(
            "\n[kiln] {} tok @ {:.1} tok/s · context {}/{}",
            gen.len(),
            dc,
            st.pos,
            l.model.ctx
        );
    }
    Ok(())
}

fn cmd_bench(o: &Opts) -> Result<(), String> {
    let l = load(o)?;
    let prompt_len = 128.min(l.model.ctx / 2);
    let gen_len = o.max_tokens.min(128);
    let mut rng = kiln::sampler::Rng::new(7);
    let vocab = l.model.cfg.vocab as u64;
    let prompt: Vec<u32> = (0..prompt_len)
        .map(|_| (rng.next_u64() % vocab) as u32)
        .collect();
    let mut st = l.model.new_state();
    let t0 = Instant::now();
    l.model.prefill(&l.pool, &mut st, &prompt);
    let pf = prompt_len as f64 / t0.elapsed().as_secs_f64();
    let t1 = Instant::now();
    let mut tok = prompt[prompt_len - 1];
    for _ in 0..gen_len {
        l.model.forward(&l.pool, &mut st, tok);
        tok = kiln::sampler::argmax(&st.logits) as u32;
    }
    let dc = gen_len as f64 / t1.elapsed().as_secs_f64();
    println!(
        "quant={:?} threads={} load={:.2}s weights={:.0}MB prefill={:.1} tok/s decode={:.1} tok/s",
        o.quant,
        o.threads,
        l.load_secs,
        l.model.weight_bytes() as f64 / 1e6,
        pf,
        dc
    );
    Ok(())
}

fn cmd_ppl(o: &Opts) -> Result<(), String> {
    let l = load(o)?;
    let file = o.positional.get(1).ok_or("ppl needs a text file")?;
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    let mut ids = l.tok.encode(&text);
    ids.truncate(o.max_tokens.max(2).min(l.model.ctx));
    let mut st = l.model.new_state();
    let mut nll = 0.0f64;
    for i in 0..ids.len() - 1 {
        l.model.forward(&l.pool, &mut st, ids[i]);
        let lg = &st.logits;
        let m = lg.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let lse = m as f64 + lg.iter().map(|&v| ((v - m) as f64).exp()).sum::<f64>().ln();
        nll += lse - lg[ids[i + 1] as usize] as f64;
    }
    let n = (ids.len() - 1) as f64;
    println!(
        "tokens={} nll={:.4} perplexity={:.3}",
        ids.len() - 1,
        nll / n,
        (nll / n).exp()
    );
    Ok(())
}

fn cmd_tokenize(o: &Opts) -> Result<(), String> {
    let dir = model_dir(o)?;
    let tok = Tokenizer::from_file(&dir.join("tokenizer.json"))?;
    let text = o.positional.get(1).ok_or("tokenize needs text")?;
    let ids = tok.encode(text);
    for id in &ids {
        println!(
            "{:>7}  {:?}",
            id,
            String::from_utf8_lossy(&tok.token_bytes(*id))
        );
    }
    eprintln!("{} tokens", ids.len());
    Ok(())
}

fn cmd_info(o: &Opts) -> Result<(), String> {
    let dir = model_dir(o)?;
    let cfg = kiln::model::Config::from_json(&kiln::json::Json::parse(
        &std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?,
    )?)?;
    println!("{:#?}", cfg);
    Ok(())
}
