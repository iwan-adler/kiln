//! A small backtracking regex engine with Perl semantics (leftmost-first
//! alternation, greedy quantifiers, lookahead). It exists because tokenizers
//! split text with patterns like
//!
//!   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
//!
//! and getting the split exactly right is what makes token ids match the
//! reference tokenizer. Supported: literals, `.`, escapes (`\s \S \d \D \w \W
//! \r \n \t \p{L} \p{N} \P{..}` and escaped punctuation), classes with ranges
//! and negation, `(?: )`, `(?i: )`, `( )`, `|`, `? * + {n} {n,} {n,m}` (plus
//! lazy `?` suffix), and lookahead `(?= )` / `(?! )`.

use crate::unicode::{LETTER, NUMBER};

fn in_table(t: &[(u32, u32)], c: char) -> bool {
    let c = c as u32;
    t.binary_search_by(|&(a, b)| {
        if c < a {
            std::cmp::Ordering::Greater
        } else if c > b {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

pub fn is_letter(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    in_table(&LETTER, c)
}

pub fn is_number(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_table(&NUMBER, c)
}

#[derive(Debug, Clone)]
enum Item {
    Ch(char),
    Range(char, char),
    Space,
    Digit,
    Word,
    Letter,
    Number,
    Not(Box<Item>),
}

impl Item {
    fn hit(&self, c: char) -> bool {
        match self {
            Item::Ch(x) => *x == c,
            Item::Range(a, b) => *a <= c && c <= *b,
            Item::Space => c.is_whitespace(),
            Item::Digit => c.is_ascii_digit() || (!c.is_ascii() && is_number(c) && c.is_numeric()),
            Item::Word => c == '_' || is_letter(c) || is_number(c),
            Item::Letter => is_letter(c),
            Item::Number => is_number(c),
            Item::Not(i) => !i.hit(c),
        }
    }
}

#[derive(Debug, Clone)]
enum Node {
    Class(Vec<Item>, bool), // items, negated
    Any,
    Seq(Vec<Node>),
    Alt(Vec<Node>),
    Repeat {
        node: Box<Node>,
        min: usize,
        max: usize,
        greedy: bool,
    },
    Look {
        node: Box<Node>,
        negate: bool,
    },
}

impl Node {
    fn single(&self, c: char) -> Option<bool> {
        match self {
            Node::Class(items, neg) => Some(items.iter().any(|i| i.hit(c)) != *neg),
            Node::Any => Some(c != '\n'),
            _ => None,
        }
    }
}

pub struct Regex {
    root: Node,
}

struct P<'a> {
    s: &'a [char],
    i: usize,
    icase: bool,
}

impl Regex {
    pub fn new(pattern: &str) -> Result<Regex, String> {
        let chars: Vec<char> = pattern.chars().collect();
        let mut p = P {
            s: &chars,
            i: 0,
            icase: false,
        };
        let root = p.alt()?;
        if p.i != chars.len() {
            return Err(format!("unexpected '{}' at {}", chars[p.i], p.i));
        }
        Ok(Regex { root })
    }

    /// Leftmost match at or after `start`: returns (begin, end) in char indices.
    pub fn find_at(&self, text: &[char], start: usize) -> Option<(usize, usize)> {
        for b in start..=text.len() {
            let mut end = None;
            if m(&self.root, text, b, &mut |e| {
                end = Some(e);
                true
            }) {
                return Some((b, end.unwrap()));
            }
        }
        None
    }

    /// All non-overlapping matches, like `re.finditer`.
    pub fn find_all(&self, text: &[char]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut i = 0;
        while i <= text.len() {
            match self.find_at(text, i) {
                Some((b, e)) => {
                    if e == b {
                        i = e + 1; // empty match: step past it
                        continue;
                    }
                    out.push((b, e));
                    i = e;
                }
                None => break,
            }
        }
        out
    }
}

/// Continuation-passing backtracking matcher. `k` is called with each candidate
/// end position in priority order and returns true to accept.
fn m(n: &Node, t: &[char], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match n {
        Node::Class(..) | Node::Any => i < t.len() && n.single(t[i]).unwrap() && k(i + 1),
        Node::Seq(v) => seq(v, t, i, k),
        Node::Alt(v) => v.iter().any(|a| m(a, t, i, k)),
        Node::Look { node, negate } => {
            let found = m(node, t, i, &mut |_| true);
            if found != *negate {
                k(i)
            } else {
                false
            }
        }
        Node::Repeat {
            node,
            min,
            max,
            greedy,
        } => {
            if let Some(_) = node.single('\0') {
                // fast path: count how far the single-char item can run, no recursion
                let mut n = 0;
                while n < *max && i + n < t.len() && node.single(t[i + n]).unwrap() {
                    n += 1;
                }
                if n < *min {
                    return false;
                }
                if *greedy {
                    (*min..=n).rev().any(|c| k(i + c))
                } else {
                    (*min..=n).any(|c| k(i + c))
                }
            } else {
                rep(node, *min, *max, *greedy, t, i, 0, k)
            }
        }
    }
}

fn seq(v: &[Node], t: &[char], i: usize, k: &mut dyn FnMut(usize) -> bool) -> bool {
    match v.split_first() {
        None => k(i),
        Some((first, rest)) => m(first, t, i, &mut |j| seq(rest, t, j, k)),
    }
}

#[allow(clippy::too_many_arguments)]
fn rep(
    n: &Node,
    min: usize,
    max: usize,
    greedy: bool,
    t: &[char],
    i: usize,
    count: usize,
    k: &mut dyn FnMut(usize) -> bool,
) -> bool {
    let more = |k: &mut dyn FnMut(usize) -> bool| {
        count < max
            && m(n, t, i, &mut |j| {
                j != i && rep(n, min, max, greedy, t, j, count + 1, k)
            })
    };
    if count < min {
        return more(k);
    }
    if greedy {
        more(k) || k(i)
    } else {
        k(i) || more(k)
    }
}

impl<'a> P<'a> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: char) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn alt(&mut self) -> Result<Node, String> {
        let mut branches = vec![self.seq()?];
        while self.eat('|') {
            branches.push(self.seq()?);
        }
        Ok(if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::Alt(branches)
        })
    }
    fn seq(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quant(atom)?);
        }
        Ok(if items.len() == 1 {
            items.pop().unwrap()
        } else {
            Node::Seq(items)
        })
    }
    fn number(&mut self) -> Option<usize> {
        let st = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        self.s[st..self.i].iter().collect::<String>().parse().ok()
    }
    fn quant(&mut self, atom: Node) -> Result<Node, String> {
        let (min, max) = match self.peek() {
            Some('?') => (0, 1),
            Some('*') => (0, usize::MAX),
            Some('+') => (1, usize::MAX),
            Some('{') => {
                let save = self.i;
                self.i += 1;
                let Some(lo) = self.number() else {
                    self.i = save;
                    return Ok(atom);
                };
                let hi = if self.eat(',') {
                    self.number().unwrap_or(usize::MAX)
                } else {
                    lo
                };
                if !self.eat('}') {
                    return Err("unterminated {}".into());
                }
                self.i -= 1; // leave '}' to be consumed below
                (lo, hi)
            }
            _ => return Ok(atom),
        };
        self.i += 1;
        let greedy = !self.eat('?');
        self.eat('+'); // possessive treated as greedy
        Ok(Node::Repeat {
            node: Box::new(atom),
            min,
            max,
            greedy,
        })
    }
    fn lit(&self, c: char) -> Node {
        if self.icase && c.is_alphabetic() {
            let mut items: Vec<Item> = c.to_lowercase().map(Item::Ch).collect();
            items.extend(c.to_uppercase().map(Item::Ch));
            Node::Class(items, false)
        } else {
            Node::Class(vec![Item::Ch(c)], false)
        }
    }
    fn atom(&mut self) -> Result<Node, String> {
        let c = self.peek().ok_or("unexpected end")?;
        self.i += 1;
        match c {
            '(' => {
                let saved = self.icase;
                let node = if self.eat('?') {
                    match self.peek() {
                        Some(':') => {
                            self.i += 1;
                            self.alt()?
                        }
                        Some('=') | Some('!') => {
                            let negate = self.peek() == Some('!');
                            self.i += 1;
                            Node::Look {
                                node: Box::new(self.alt()?),
                                negate,
                            }
                        }
                        Some('i') => {
                            self.i += 1;
                            if !self.eat(':') {
                                return Err("only (?i: ...) flag groups are supported".into());
                            }
                            self.icase = true;
                            self.alt()?
                        }
                        other => return Err(format!("unsupported group (?{:?}", other)),
                    }
                } else {
                    self.alt()?
                };
                self.icase = saved;
                if !self.eat(')') {
                    return Err("missing )".into());
                }
                Ok(node)
            }
            '[' => self.class(),
            '.' => Ok(Node::Any),
            '\\' => {
                let it = self.escape()?;
                Ok(match it {
                    Item::Ch(ch) => self.lit(ch),
                    other => Node::Class(vec![other], false),
                })
            }
            '^' | '$' => Err("anchors are not supported".into()),
            _ => Ok(self.lit(c)),
        }
    }
    fn escape(&mut self) -> Result<Item, String> {
        let c = self.peek().ok_or("dangling backslash")?;
        self.i += 1;
        Ok(match c {
            's' => Item::Space,
            'S' => Item::Not(Box::new(Item::Space)),
            'd' => Item::Digit,
            'D' => Item::Not(Box::new(Item::Digit)),
            'w' => Item::Word,
            'W' => Item::Not(Box::new(Item::Word)),
            'n' => Item::Ch('\n'),
            'r' => Item::Ch('\r'),
            't' => Item::Ch('\t'),
            'f' => Item::Ch('\x0c'),
            'v' => Item::Ch('\x0b'),
            'p' | 'P' => {
                let name: String = if self.eat('{') {
                    let st = self.i;
                    while self.peek().is_some_and(|c| c != '}') {
                        self.i += 1;
                    }
                    let n = self.s[st..self.i].iter().collect();
                    self.i += 1;
                    n
                } else {
                    let n = self.peek().ok_or("bad \\p")?.to_string();
                    self.i += 1;
                    n
                };
                let it = match name.as_str() {
                    "L" | "Letter" => Item::Letter,
                    "N" | "Number" => Item::Number,
                    other => return Err(format!("unsupported property \\p{{{}}}", other)),
                };
                if c == 'P' {
                    Item::Not(Box::new(it))
                } else {
                    it
                }
            }
            other => Item::Ch(other),
        })
    }
    fn class(&mut self) -> Result<Node, String> {
        let neg = self.eat('^');
        let mut items = Vec::new();
        let mut first = true;
        loop {
            let c = self.peek().ok_or("unterminated class")?;
            if c == ']' && !first {
                self.i += 1;
                break;
            }
            first = false;
            self.i += 1;
            let it = if c == '\\' {
                self.escape()?
            } else {
                Item::Ch(c)
            };
            if let Item::Ch(lo) = it {
                if self.peek() == Some('-') && self.s.get(self.i + 1).is_some_and(|&n| n != ']') {
                    self.i += 1;
                    let hc = self.peek().unwrap();
                    self.i += 1;
                    let hi = if hc == '\\' {
                        match self.escape()? {
                            Item::Ch(h) => h,
                            _ => return Err("bad class range".into()),
                        }
                    } else {
                        hc
                    };
                    items.push(Item::Range(lo, hi));
                    continue;
                }
                if self.icase && lo.is_alphabetic() {
                    items.extend(lo.to_lowercase().map(Item::Ch));
                    items.extend(lo.to_uppercase().map(Item::Ch));
                    continue;
                }
            }
            items.push(it);
        }
        Ok(Node::Class(items, neg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(re: &str, s: &str) -> Vec<String> {
        let r = Regex::new(re).unwrap();
        let t: Vec<char> = s.chars().collect();
        r.find_all(&t)
            .into_iter()
            .map(|(a, b)| t[a..b].iter().collect())
            .collect()
    }

    #[test]
    fn gpt2_pattern() {
        let p = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        assert_eq!(
            split(p, "Hello world's  big\n\n  test!!"),
            ["Hello", " world", "'s", " ", " big", "\n\n ", " test", "!!"]
        );
    }

    #[test]
    fn llama3_pattern() {
        let p = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        assert_eq!(
            split(p, "I'LL pay 123456 dollars"),
            ["I", "'LL", " pay", " ", "123", "456", " dollars"]
        );
    }

    #[test]
    fn misc_features() {
        assert_eq!(split("a{2,3}?", "aaaa"), ["aa", "aa"]);
        assert_eq!(split("(ab)+c", "ababcabc"), ["ababc", "abc"]);
        assert_eq!(split("[a-c]+(?=d)", "abcd abce"), ["abc"]);
        assert_eq!(split(r"\w+", "héllo wörld_1"), ["héllo", "wörld_1"]);
        assert!(is_letter('日') && is_number('٣') && !is_letter('3'));
    }
}
