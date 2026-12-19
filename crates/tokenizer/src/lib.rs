//! Tokenizer: GGUF `tokenizer.ggml.model = gpt2`, `pre = qwen4` (Qwen4-35B-A3B) or `pre =
//! tekken-num3` (Mistral 5 Nano / NemoChonk).
//!
//! Port of llama.cpp's behaviour (MIT): the pre-tokenizer (`unicode_regex_split_custom_qwen35` in
//! src/unicode.cpp for qwen4, the `llama-vocab-regex.cpp` engine for tekken-num3, see `tekken.rs`),
//! `llm_tokenizer_bpe_session::tokenize` (src/llama-vocab.cpp) for the merges, with
//! `ignore_merges = true` (a pre-token that is itself a vocabulary entry is emitted directly), and
//! `tokenizer_st_partition` for special tokens. Unicode tables are generated from llama.cpp's
//! unicode-data.cpp so that character classes match exactly.

use std::collections::HashMap;

mod bpe;
mod qwen35;
mod tekken;
mod tekken_build;
mod tekken_matcher;
mod unicode_data;

use qwen35::split_qwen35;

const UNDEFINED: u16 = 0x0001;
const NUMBER: u16 = 0x0002;
const LETTER: u16 = 0x0004;
const ACCENT_MARK: u16 = 0x0010;
const WHITESPACE: u16 = 0x0100;

/// Category flags of a codepoint as llama.cpp computes them (`unicode_cpt_flags_from_cpt`).
pub fn cpt_flags(c: u32) -> u16 {
    if c >= 0x110000 {
        return UNDEFINED;
    }
    let r = &unicode_data::RANGES_FLAGS;
    let i = r.partition_point(|&(start, _)| start <= c) - 1;
    let mut f = r[i].1;
    if unicode_data::WHITESPACE.binary_search(&c).is_ok() {
        f |= WHITESPACE;
    }
    f
}

/// GPT-2 byte → printable codepoint table (`unicode_byte_to_utf8_map`).
fn byte_table() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut set = [false; 256];
    for ch in (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff) {
        map[ch] = char::from_u32(ch as u32).unwrap();
        set[ch] = true;
    }
    let mut n = 0;
    for ch in 0..256 {
        if !set[ch] {
            map[ch] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenType {
    Normal,
    Unknown,
    Control,
    UserDefined,
    Unused,
    Byte,
}

/// Pre-tokenizer selected by `tokenizer.ggml.pre`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pre {
    Qwen4,
    TekkenNum3,
}

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub types: Vec<TokenType>,
    pub pre: Pre,
    /// BOS token to prepend on `encode(text, true)` when the model has `add_bos_token` (llama.cpp's
    /// `append_bos` for BPE models).
    pub bos: Option<u32>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<String, HashMap<String, u32>>,
    /// special tokens for partitioning, longest text first
    specials: Vec<(String, u32)>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pub eos: u32,
    pub pad: u32,
}

impl Tokenizer {
    pub fn from_gguf(m: &gguf::Model) -> Result<Tokenizer, String> {
        if m.kv_str("tokenizer.ggml.model").ok() != Some("gpt2") {
            return Err("tokenizer model must be gpt2".into());
        }
        let pre = match m.kv_str("tokenizer.ggml.pre").ok() {
            Some("qwen4") => Pre::Qwen4,
            Some("tekken-num3") => Pre::TekkenNum3,
            _ => return Err("tokenizer pre must be qwen4 or tekken-num3".into()),
        };
        let bos = match m
            .kv("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
        {
            Some(true) => Some(
                m.kv_u64("tokenizer.ggml.bos_token_id")
                    .map_err(|e| e.to_string())? as u32,
            ),
            _ => None,
        };
        let arr = |k: &str| {
            m.kv(k)
                .and_then(|v| v.as_array())
                .ok_or(format!("missing {k}"))
        };
        let tokens: Vec<String> = arr("tokenizer.ggml.tokens")?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let types: Vec<TokenType> = arr("tokenizer.ggml.token_type")?
            .iter()
            .map(|v| match v.as_i64().unwrap_or(1) {
                2 => TokenType::Unknown,
                3 => TokenType::Control,
                4 => TokenType::UserDefined,
                5 => TokenType::Unused,
                6 => TokenType::Byte,
                _ => TokenType::Normal,
            })
            .collect();
        let mut merges = HashMap::new();
        for (rank, v) in arr("tokenizer.ggml.merges")?.iter().enumerate() {
            let s = v.as_str().ok_or("merge not a string")?;
            let (a, b) = s.split_once(' ').ok_or(format!("bad merge {s:?}"))?;
            merges
                .entry(a.to_string())
                .or_insert_with(HashMap::new)
                .insert(b.to_string(), rank as u32);
        }
        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        let mut specials: Vec<(String, u32)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| {
                matches!(
                    t,
                    TokenType::Control | TokenType::UserDefined | TokenType::Unknown
                )
            })
            .map(|(i, _)| (tokens[i].clone(), i as u32))
            .collect();
        // llama.cpp sorts by text length, longest first (stable on id for equal lengths)
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let byte_enc = byte_table();
        let byte_dec = byte_enc
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();
        Ok(Tokenizer {
            tokens,
            types,
            pre,
            bos,
            token_to_id,
            merges,
            specials,
            byte_enc,
            byte_dec,
            eos: m
                .kv_u64("tokenizer.ggml.eos_token_id")
                .map_err(|e| e.to_string())? as u32,
            pad: m
                .kv_u64("tokenizer.ggml.padding_token_id")
                .map_err(|e| e.to_string())? as u32,
        })
    }

    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }

    /// Tokenize `text`. With `parse_special`, occurrences of control-token texts become those tokens,
    /// and the model's BOS is prepended when it has `add_bos_token` (llama.cpp's `append_bos`).
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.encode_ex(text, parse_special, parse_special)
    }

    /// [`Tokenizer::encode`] with an explicit `add_bos` (llama.cpp's `add_special`): a rendered chat
    /// prompt already starts with the BOS token text, so it is tokenized with `add_bos = false`.
    pub fn encode_ex(&self, text: &str, parse_special: bool, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.extend(self.bos);
        }
        // fragments: Ok(text slice) or Err(special id)
        let mut frags: Vec<Result<&str, u32>> = vec![Ok(text)];
        if parse_special {
            for (st, id) in &self.specials {
                let mut next = Vec::with_capacity(frags.len());
                for f in frags {
                    match f {
                        Ok(s) => {
                            let mut rest = s;
                            while let Some(i) = rest.find(st.as_str()) {
                                if i > 0 {
                                    next.push(Ok(&rest[..i]));
                                }
                                next.push(Err(*id));
                                rest = &rest[i + st.len()..];
                            }
                            if !rest.is_empty() {
                                next.push(Ok(rest));
                            }
                        }
                        e => next.push(e),
                    }
                }
                frags = next;
            }
        }
        for f in frags {
            match f {
                Err(id) => out.push(id),
                Ok(s) => self.encode_fragment(s, &mut out),
            }
        }
        out
    }

    fn encode_fragment(&self, s: &str, out: &mut Vec<u32>) {
        let chars: Vec<char> = s.chars().collect();
        let cpts: Vec<u32> = chars.iter().map(|&c| c as u32).collect();
        let pieces = match self.pre {
            Pre::Qwen4 => split_qwen35(&cpts),
            Pre::TekkenNum3 => tekken::split_tekken_num3(&cpts),
        };
        for (a, b) in pieces {
            let piece: String = chars[a..b].iter().collect();
            let mut enc = String::with_capacity(piece.len() * 2);
            for &byte in piece.as_bytes() {
                enc.push(self.byte_enc[byte as usize]);
            }
            self.bpe_word(&enc, out);
        }
    }

    fn bpe_word(&self, word: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.token_to_id.get(word) {
            out.push(id); // ignore_merges
            return;
        }
        for s in bpe::symbols(word, &self.merges) {
            match self.token_to_id.get(s) {
                Some(&id) => out.push(id),
                None => {
                    // byte fallback: each character of the encoded symbol is one byte token
                    for c in s.chars() {
                        if let Some(&id) = self.token_to_id.get(&c.to_string()) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    /// Ids of the control / user-defined tokens (chat, thinking and tool tags, …), ascending, without
    /// the `[PAD…]` fillers at the end of the vocabulary.
    pub fn special_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .specials
            .iter()
            .filter(|(t, _)| !t.starts_with("[PAD"))
            .map(|(_, id)| *id)
            .collect();
        v.sort_unstable();
        v
    }

    /// Bytes of one token (control tokens yield their text, normal tokens are byte-decoded).
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let t = &self.tokens[id as usize];
        match self.types[id as usize] {
            TokenType::Normal | TokenType::Byte => t
                .chars()
                .map(|c| self.byte_dec.get(&c).copied().unwrap_or(b'?'))
                .collect(),
            _ => t.as_bytes().to_vec(),
        }
    }

    /// Ids of all 256 single-byte tokens (0x00..=0xFF), ascending.
    pub fn byte_token_ids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self
            .byte_enc
            .iter()
            .filter_map(|c| self.token_to_id.get(&c.to_string()).copied())
            .collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// BPE merge rank per token id: 0 for single-byte tokens, 1 + merge index for merged tokens,
    /// `u32::MAX` for tokens without a BPE merge entry (e.g. special/unused tokens).
    pub fn bpe_ranks(&self, m: &gguf::Model) -> Result<Vec<u32>, String> {
        let arr = m
            .kv("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing tokenizer.ggml.merges".to_string())?;
        let mut ranks = vec![u32::MAX; self.tokens.len()];
        for id in self.byte_token_ids() {
            ranks[id as usize] = 0;
        }
        for (rank, v) in arr.iter().enumerate() {
            let s = v.as_str().ok_or("merge not a string")?;
            let (a, b) = s
                .split_once(' ')
                .ok_or_else(|| format!("bad merge {s:?}"))?;
            let merged = format!("{a}{b}");
            if let Some(&id) = self.token_to_id.get(&merged) {
                let r = (rank as u32).saturating_add(1);
                if r < ranks[id as usize] {
                    ranks[id as usize] = r;
                }
            }
        }
        Ok(ranks)
    }

    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter().flat_map(|&i| self.token_bytes(i)).collect()
    }
}
