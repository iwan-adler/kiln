//! Byte-level BPE tokenizer that reads Hugging Face `tokenizer.json` files
//! (GPT-2, Llama 3, Qwen2, SmolLM style).
//!
//! Pipeline, mirroring the reference implementation:
//!   1. split out added/special tokens (e.g. `<|im_start|>`) verbatim
//!   2. pre-tokenize with the configured regex / digit splitters
//!   3. map each piece's UTF-8 bytes to printable "byte-level" characters
//!   4. apply BPE merges in rank order, look up ids

use crate::json::Json;
use crate::regex::Regex;
use std::cell::RefCell;
use std::collections::HashMap;

const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

enum PreTok {
    /// Split on regex matches; matches and gaps both become pieces ("Isolated").
    Split(Regex),
    /// Isolate digits, either one by one or as runs.
    Digits { individual: bool },
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    added: Vec<(String, u32, bool)>, // content, id, special; sorted longest-first
    pre: Vec<PreTok>,
    add_prefix_space: bool,
    ignore_merges: bool,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    cache: RefCell<HashMap<String, Vec<u32>>>,
}

/// GPT-2's reversible byte -> printable-unicode map.
fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut out = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        out[*b as usize] = char::from_u32(c).unwrap();
    }
    out
}

impl Tokenizer {
    pub fn from_file(path: &std::path::Path) -> Result<Tokenizer, String> {
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path.display(), e))?;
        Tokenizer::from_json(&Json::parse(&text)?)
    }

    pub fn from_json(j: &Json) -> Result<Tokenizer, String> {
        let model = j.get("model").ok_or("tokenizer.json: no model")?;
        if model.get("type").and_then(|t| t.as_str()) != Some("BPE") {
            return Err("only BPE tokenizers are supported".into());
        }
        let mut vocab = HashMap::new();
        for (k, v) in model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("no vocab")?
        {
            vocab.insert(k.clone(), v.as_usize().unwrap() as u32);
        }
        let mut ranks = HashMap::new();
        for (r, mg) in model
            .get("merges")
            .and_then(|m| m.as_arr())
            .ok_or("no merges")?
            .iter()
            .enumerate()
        {
            let pair = match mg {
                Json::Str(s) => {
                    let (a, b) = s.split_once(' ').ok_or("bad merge")?;
                    (a.to_string(), b.to_string())
                }
                Json::Arr(a) if a.len() == 2 => (
                    a[0].as_str().unwrap().to_string(),
                    a[1].as_str().unwrap().to_string(),
                ),
                _ => return Err("bad merge entry".into()),
            };
            ranks.insert(pair, r);
        }
        let mut added = Vec::new();
        if let Some(arr) = j.get("added_tokens").and_then(|a| a.as_arr()) {
            for t in arr {
                let content = t
                    .get("content")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let id = t.get("id").and_then(|i| i.as_usize()).unwrap() as u32;
                let special = t.get("special").and_then(|s| s.as_bool()).unwrap_or(false);
                vocab.insert(content.clone(), id);
                added.push((content, id, special));
            }
        }
        added.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let mut pre = Vec::new();
        let mut add_prefix_space = false;
        let mut stack: Vec<&Json> = j
            .get("pre_tokenizer")
            .into_iter()
            .filter(|p| !p.is_null())
            .collect();
        let mut flat = Vec::new();
        while let Some(p) = stack.pop() {
            if p.get("type").and_then(|t| t.as_str()) == Some("Sequence") {
                for q in p
                    .get("pretokenizers")
                    .and_then(|a| a.as_arr())
                    .unwrap_or(&[])
                    .iter()
                    .rev()
                {
                    stack.push(q);
                }
            } else {
                flat.push(p);
            }
        }
        for p in flat {
            match p.get("type").and_then(|t| t.as_str()) {
                Some("ByteLevel") => {
                    add_prefix_space = p
                        .get("add_prefix_space")
                        .and_then(|b| b.as_bool())
                        .unwrap_or(false);
                    if p.get("use_regex").and_then(|b| b.as_bool()).unwrap_or(true) {
                        pre.push(PreTok::Split(Regex::new(GPT2_PATTERN)?));
                    }
                }
                Some("Split") => {
                    let pat = p.get("pattern").ok_or("Split without pattern")?;
                    let behavior = p
                        .get("behavior")
                        .and_then(|b| b.as_str())
                        .unwrap_or("Isolated");
                    if behavior != "Isolated"
                        || p.get("invert").and_then(|b| b.as_bool()).unwrap_or(false)
                    {
                        return Err(format!("unsupported Split behavior {}", behavior));
                    }
                    let re = if let Some(r) = pat.get("Regex").and_then(|r| r.as_str()) {
                        Regex::new(r)?
                    } else {
                        let s = pat
                            .get("String")
                            .and_then(|r| r.as_str())
                            .ok_or("bad Split pattern")?;
                        Regex::new(&s.chars().map(|c| format!("\\{}", c)).collect::<String>())?
                    };
                    pre.push(PreTok::Split(re));
                }
                Some("Digits") => pre.push(PreTok::Digits {
                    individual: p
                        .get("individual_digits")
                        .and_then(|b| b.as_bool())
                        .unwrap_or(false),
                }),
                other => return Err(format!("unsupported pre-tokenizer {:?}", other)),
            }
        }

        let size = vocab.values().copied().max().map_or(0, |m| m as usize + 1);
        let mut id_to_token = vec![String::new(); size];
        for (k, v) in &vocab {
            id_to_token[*v as usize] = k.clone();
        }
        let byte_enc = bytes_to_unicode();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, c)| (*c, b as u8))
            .collect();
        Ok(Tokenizer {
            vocab,
            id_to_token,
            ranks,
            added,
            pre,
            add_prefix_space,
            ignore_merges: model
                .get("ignore_merges")
                .and_then(|b| b.as_bool())
                .unwrap_or(false),
            byte_enc,
            byte_dec,
            cache: RefCell::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.vocab.get(s).copied()
    }

    /// Encode text. Added tokens (like `<|im_start|>`) are always recognised,
    /// matching the reference tokenizer's default behaviour.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        let mut first = true;
        'outer: while !rest.is_empty() {
            // find the earliest added token occurrence
            let mut best: Option<(usize, &(String, u32, bool))> = None;
            for a in &self.added {
                if a.0.is_empty() {
                    continue;
                }
                if let Some(p) = rest.find(a.0.as_str()) {
                    if best.is_none_or(|(bp, _)| p < bp) {
                        best = Some((p, a));
                    }
                }
            }
            match best {
                Some((p, a)) => {
                    self.encode_plain(&rest[..p], first, &mut out);
                    out.push(a.1);
                    rest = &rest[p + a.0.len()..];
                    first = false;
                }
                None => {
                    self.encode_plain(rest, first, &mut out);
                    break 'outer;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, first: bool, out: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let owned;
        let text = if self.add_prefix_space && first && !text.starts_with(' ') {
            owned = format!(" {}", text);
            owned.as_str()
        } else {
            text
        };
        let mut pieces: Vec<String> = vec![text.to_string()];
        for p in &self.pre {
            let mut next = Vec::new();
            for piece in pieces {
                let chars: Vec<char> = piece.chars().collect();
                let spans: Vec<(usize, usize)> = match p {
                    PreTok::Split(re) => re.find_all(&chars),
                    PreTok::Digits { individual } => digit_spans(&chars, *individual),
                };
                let mut last = 0;
                for (a, b) in spans {
                    if a > last {
                        next.push(chars[last..a].iter().collect());
                    }
                    next.push(chars[a..b].iter().collect());
                    last = b;
                }
                if last < chars.len() {
                    next.push(chars[last..].iter().collect());
                }
            }
            pieces = next;
        }
        for piece in pieces {
            let mapped: String = piece.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if let Some(ids) = self.cache.borrow().get(&mapped) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.bpe(&mapped);
            out.extend_from_slice(&ids);
            self.cache.borrow_mut().insert(mapped, ids);
        }
    }

    fn bpe(&self, word: &str) -> Vec<u32> {
        if self.ignore_merges {
            if let Some(&id) = self.vocab.get(word) {
                return vec![id];
            }
        }
        let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        loop {
            let mut best: Option<(usize, usize)> = None; // (rank, index)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.ranks.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms[i] = merged;
            syms.remove(i + 1);
        }
        syms.iter()
            .flat_map(|s| match self.vocab.get(s) {
                Some(&id) => vec![id],
                // unknown symbol: fall back to its individual byte characters
                None => s
                    .chars()
                    .filter_map(|c| self.vocab.get(&c.to_string()).copied())
                    .collect(),
            })
            .collect()
    }

    /// Raw bytes for one token (special tokens decode to their literal text).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return vec![];
        };
        if self.added.iter().any(|a| a.1 == id) {
            return tok.as_bytes().to_vec();
        }
        tok.chars()
            .map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?'))
            .collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.added.iter().any(|a| a.1 == id && a.2)
    }
}

fn digit_spans(chars: &[char], individual: bool) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_numeric() {
            let mut j = i + 1;
            if !individual {
                while j < chars.len() && chars[j].is_numeric() {
                    j += 1;
                }
            }
            v.push((i, j));
            i = j;
        } else {
            i += 1;
        }
    }
    v
}

/// Incremental UTF-8 decoder for streaming output: tokens can end in the middle
/// of a multi-byte character, so hold bytes back until they form valid text.
#[derive(Default)]
pub struct StreamDecoder {
    buf: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.buf.extend_from_slice(bytes);
        match std::str::from_utf8(&self.buf) {
            Ok(s) => {
                let s = s.to_string();
                self.buf.clear();
                s
            }
            Err(e) => {
                let good = e.valid_up_to();
                // an invalid (not merely incomplete) sequence: emit lossily
                if e.error_len().is_some() || self.buf.len() - good > 4 {
                    let s = String::from_utf8_lossy(&self.buf).into_owned();
                    self.buf.clear();
                    return s;
                }
                let s = std::str::from_utf8(&self.buf[..good]).unwrap().to_string();
                self.buf.drain(..good);
                s
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_map_is_a_bijection() {
        let enc = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for c in enc {
            assert!(seen.insert(c));
        }
        assert_eq!(enc[b' ' as usize], 'Ġ');
        assert_eq!(enc[b'\n' as usize], 'Ċ');
    }

    #[test]
    fn stream_decoder_waits_for_whole_chars() {
        let mut d = StreamDecoder::default();
        let e = "é😀".as_bytes();
        assert_eq!(d.push(&e[..1]), "");
        assert_eq!(d.push(&e[1..3]), "é");
        assert_eq!(d.push(&e[3..]), "😀");
    }
}
