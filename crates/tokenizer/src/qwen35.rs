//! Pre-tokenizer for `tokenizer.ggml.pre = qwen4`: port of llama.cpp's
//! `unicode_regex_split_custom_qwen35` (src/unicode.cpp), including its quirks.

use super::{ACCENT_MARK, LETTER, NUMBER, WHITESPACE, cpt_flags, unicode_data};

fn tolower(c: u32) -> u32 {
    match unicode_data::LOWERCASE.binary_search_by_key(&c, |&(a, _)| a) {
        Ok(i) => unicode_data::LOWERCASE[i].1,
        Err(_) => c,
    }
}

/// Pre-tokenize one fragment (codepoints) into [start, end) codepoint ranges.
/// Mirrors `unicode_regex_split_custom_qwen35`, including its quirks.
pub fn split_qwen35(cpts: &[u32]) -> Vec<(usize, usize)> {
    const OOR: u32 = 0xFFFF_FFFF;
    let end = cpts.len();
    let get = |p: usize| if p < end { cpts[p] } else { OOR };
    let fl = |p: usize| if p < end { cpt_flags(cpts[p]) } else { 0 };
    let mut out = Vec::new();
    let mut prev = 0usize;
    let mut add = |e: usize, prev: &mut usize| -> usize {
        let len = e - *prev;
        if len > 0 {
            out.push((*prev, e));
        }
        *prev = e;
        len
    };
    let is = |f: u16, m: u16| f & m != 0;
    let mut pos = 0usize;
    while pos < end {
        let cpt = get(pos);
        let flags = fl(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if cpt == '\'' as u32 && pos + 1 < end {
            let n1 = tolower(get(pos + 1));
            if n1 == 's' as u32 || n1 == 't' as u32 || n1 == 'm' as u32 || n1 == 'd' as u32 {
                pos += add(pos + 2, &mut prev);
                continue;
            }
            if pos + 2 < end {
                let n2 = tolower(get(pos + 2));
                if (n1 == 'r' as u32 && n2 == 'e' as u32)
                    || (n1 == 'v' as u32 && n2 == 'e' as u32)
                    || (n1 == 'l' as u32 && n2 == 'l' as u32)
                {
                    pos += add(pos + 3, &mut prev);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(cpt == '\r' as u32 || cpt == '\n' as u32 || is(flags, NUMBER))
            && (is(flags, LETTER)
                || is(flags, ACCENT_MARK)
                || is(fl(pos + 1), ACCENT_MARK)
                || is(fl(pos + 1), LETTER))
        {
            pos += 1;
            while is(fl(pos), LETTER | ACCENT_MARK) {
                pos += 1;
            }
            add(pos, &mut prev);
            continue;
        }

        // \p{N}
        if is(flags, NUMBER) {
            pos += 1;
            add(pos, &mut prev);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let mut flags2 = if cpt == ' ' as u32 {
            fl(pos + 1)
        } else {
            flags
        };
        let cls = WHITESPACE | LETTER | ACCENT_MARK | NUMBER;
        if !is(flags2, cls) && flags != 0 {
            if cpt == ' ' as u32 {
                pos += 1;
            }
            while !is(flags2, cls) && flags2 != 0 {
                pos += 1;
                flags2 = fl(pos);
            }
            let mut c2 = get(pos);
            while c2 == '\r' as u32 || c2 == '\n' as u32 {
                pos += 1;
                c2 = get(pos);
            }
            add(pos, &mut prev);
            continue;
        }

        let mut nws = 0usize;
        let mut last_rn = 0usize;
        while is(fl(pos + nws), WHITESPACE) {
            let c2 = get(pos + nws);
            if c2 == '\r' as u32 || c2 == '\n' as u32 {
                last_rn = pos + nws + 1;
            }
            nws += 1;
        }
        // \s*[\r\n]+
        if last_rn > 0 {
            pos = last_rn;
            add(pos, &mut prev);
            continue;
        }
        // \s+(?!\S)
        if nws > 1 && get(pos + nws) != OOR {
            pos += nws - 1;
            add(pos, &mut prev);
            continue;
        }
        // \s+
        if nws > 0 {
            pos += nws;
            add(pos, &mut prev);
            continue;
        }
        // no match
        pos += 1;
        add(pos, &mut prev);
    }
    out
}
