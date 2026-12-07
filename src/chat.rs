//! Chat prompt formats. Instead of a Jinja interpreter, kiln recognises the two
//! formats that cover the supported model families by their special tokens.

use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Template {
    /// `<|im_start|>role\n...<|im_end|>` (Qwen2, SmolLM2)
    ChatMl,
    /// `<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>` (Llama 3)
    Llama3,
    /// No chat tokens: plain text continuation.
    Plain,
}

impl Template {
    pub fn detect(tok: &Tokenizer) -> Template {
        if tok.token_id("<|start_header_id|>").is_some() && tok.token_id("<|eot_id|>").is_some() {
            Template::Llama3
        } else if tok.token_id("<|im_start|>").is_some() && tok.token_id("<|im_end|>").is_some() {
            Template::ChatMl
        } else {
            Template::Plain
        }
    }

    /// Text for one message. `first` adds the begin-of-text marker where needed.
    pub fn message(&self, role: &str, content: &str, first: bool) -> String {
        match self {
            Template::ChatMl => format!("<|im_start|>{}\n{}<|im_end|>\n", role, content),
            Template::Llama3 => format!(
                "{}<|start_header_id|>{}<|end_header_id|>\n\n{}<|eot_id|>",
                if first { "<|begin_of_text|>" } else { "" },
                role,
                content.trim()
            ),
            Template::Plain => format!("{}\n", content),
        }
    }

    /// Text that cues the model to answer.
    pub fn assistant_prefix(&self) -> &'static str {
        match self {
            Template::ChatMl => "<|im_start|>assistant\n",
            Template::Llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            Template::Plain => "",
        }
    }

    pub fn stop_tokens(&self, tok: &Tokenizer) -> Vec<u32> {
        let names: &[&str] = match self {
            Template::ChatMl => &["<|im_end|>", "<|endoftext|>"],
            Template::Llama3 => &["<|eot_id|>", "<|end_of_text|>"],
            Template::Plain => &["<|endoftext|>", "</s>", "<|end_of_text|>"],
        };
        names.iter().filter_map(|n| tok.token_id(n)).collect()
    }
}
