//! Token bytes -> Nano (Mistral / NemoChonk) answer parts: reasoning, content, tool calls.
//!
//! Markers are the template's control tokens: `[THINK]` ... `[/THINK]` reasoning (a `[TOOL_CALLS]`
//! or the end of generation also ends it), then content, and `[TOOL_CALLS]NAME[ARGS]{json}` tool
//! calls (each ends at the next `[TOOL_CALLS]` or the end of generation; one whose arguments are
//! not a JSON object stays content). Stop strings apply to the content only; text that could still
//! become a marker or a stop string is held back until it is decided.

use crate::call::Call;
use server::text::{Delta, ToolCall};
use tokenizer::Tokenizer;

const THINK_START: &str = "[THINK]";
const THINK_END: &str = "[/THINK]";
const TOOL_START: &str = "[TOOL_CALLS]";
const TOOL_ARGS: &str = "[ARGS]";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Start,
    Think,
    Content,
    Tool,
}

pub struct NanoTextStream {
    /// Bytes that do not end a UTF-8 character yet.
    bytes: Vec<u8>,
    /// Text not yet given out (may be a marker or stop string prefix, or a tool call so far).
    hold: String,
    mode: Mode,
    stops: Vec<String>,
    /// Parse `[TOOL_CALLS]` markers (the request has tools); otherwise they are content.
    tools: bool,
    /// Give tool calls out in pieces as they arrive (streaming answers).
    incremental: bool,
    /// The open call (`incremental`) and, until its name is out, its text so far.
    call: Option<Call>,
    call_raw: String,
    stopped: bool,
    n_calls: usize,
}

impl NanoTextStream {
    pub fn new(stops: Vec<String>, tools: bool) -> NanoTextStream {
        NanoTextStream {
            bytes: Vec::new(),
            hold: String::new(),
            mode: Mode::Start,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            tools,
            incremental: false,
            call: None,
            call_raw: String::new(),
            stopped: false,
            n_calls: 0,
        }
    }

    /// Tool calls come out as [`Delta::call_parts`] while they are written: the name as soon as
    /// `[ARGS]` arrives, then the text of the arguments. A call that the generation cuts short
    /// after its name stays unfinished.
    pub fn incremental(mut self, on: bool) -> NanoTextStream {
        self.incremental = on;
        self
    }

    /// A stop string was found: nothing more comes out.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Tool calls given out so far.
    pub fn tool_calls(&self) -> usize {
        self.n_calls
    }

    pub fn push_tokens(&mut self, tok: &Tokenizer, ids: impl IntoIterator<Item = u32>) -> Delta {
        let mut out = Delta::default();
        for id in ids {
            if self.stopped {
                break;
            }
            self.append(&tok.token_bytes(id));
            self.scan(false, &mut out);
        }
        out
    }

    /// Feed raw bytes (tests, or a byte stream without token ids).
    #[cfg(test)]
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Delta {
        let mut out = Delta::default();
        if !self.stopped {
            self.append(bytes);
            self.scan(false, &mut out);
        }
        out
    }

    /// The generation ended: gives out what was held back (an unfinished call stays content).
    pub fn finish(&mut self) -> Delta {
        let mut out = Delta::default();
        if !self.stopped {
            self.bytes.clear();
            self.scan(true, &mut out);
        }
        out
    }

    fn append(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
        loop {
            match std::str::from_utf8(&self.bytes) {
                Ok(s) => {
                    self.hold.push_str(s);
                    self.bytes.clear();
                    break;
                }
                Err(e) => {
                    let n = e.valid_up_to();
                    self.hold
                        .push_str(std::str::from_utf8(&self.bytes[..n]).unwrap());
                    match e.error_len() {
                        Some(bad) => {
                            self.hold.push('\u{fffd}');
                            self.bytes.drain(..n + bad);
                        }
                        None => {
                            self.bytes.drain(..n);
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Markers recognized in the current mode.
    fn markers(&self) -> &'static [&'static str] {
        match (self.mode, self.tools) {
            (Mode::Start, true) => &[THINK_START, TOOL_START],
            (Mode::Start, false) => &[THINK_START],
            (Mode::Think, true) => &[THINK_END, TOOL_START],
            (Mode::Think, false) => &[THINK_END],
            (Mode::Content, true) => &[TOOL_START],
            (Mode::Content, false) => &[],
            (Mode::Tool, _) => &[TOOL_START],
        }
    }

    fn scan(&mut self, end: bool, out: &mut Delta) {
        loop {
            match self.mode {
                Mode::Start => {
                    if self.hold.is_empty() {
                        return;
                    }
                    if self.hold.starts_with(THINK_START) {
                        self.hold.drain(..THINK_START.len());
                        self.mode = Mode::Think;
                        continue;
                    }
                    if self.tools && self.hold.starts_with(TOOL_START) {
                        self.hold.drain(..TOOL_START.len());
                        self.mode = Mode::Tool;
                        continue;
                    }
                    let wait = !end
                        && self
                            .markers()
                            .iter()
                            .any(|m| m.starts_with(self.hold.as_str()));
                    if wait {
                        return;
                    }
                    self.mode = Mode::Content;
                }
                Mode::Think => {
                    if let Some((i, len, mi)) = self.find_marker() {
                        out.reasoning.push_str(&self.hold[..i]);
                        self.hold.drain(..i + len);
                        self.mode = if self.markers()[mi] == THINK_END {
                            Mode::Content
                        } else {
                            Mode::Tool
                        };
                        continue;
                    }
                    if end {
                        out.reasoning.push_str(&self.hold);
                        self.hold.clear();
                        return;
                    }
                    let keep = self.marker_prefix_len();
                    let n = self.hold.len() - keep;
                    out.reasoning.push_str(&self.hold[..n]);
                    self.hold.drain(..n);
                    return;
                }
                Mode::Content => {
                    let marker = self.find_marker();
                    let stop = self.find_stop();
                    match (marker, stop) {
                        (Some((mi, _, _)), Some((si, _))) if si < mi => {
                            out.content.push_str(&self.hold[..si]);
                            self.hold.clear();
                            self.stopped = true;
                            return;
                        }
                        (Some((mi, ml, _)), _) => {
                            out.content.push_str(&self.hold[..mi]);
                            self.hold.drain(..mi + ml);
                            self.mode = Mode::Tool;
                            continue;
                        }
                        (None, Some((si, _))) => {
                            out.content.push_str(&self.hold[..si]);
                            self.hold.clear();
                            self.stopped = true;
                            return;
                        }
                        (None, None) => {
                            if end {
                                out.content.push_str(&self.hold);
                                self.hold.clear();
                                return;
                            }
                            let keep = self.marker_prefix_len();
                            let n = self.hold.len() - keep;
                            out.content.push_str(&self.hold[..n]);
                            self.hold.drain(..n);
                            return;
                        }
                    }
                }
                Mode::Tool => {
                    if let Some((i, len, _)) = self.find_marker() {
                        let text: String = self.hold.drain(..i).collect();
                        self.hold.drain(..len);
                        if self.incremental {
                            self.feed_call(&text, true, out);
                        } else {
                            self.finish_call(&text, out);
                        }
                        continue;
                    }
                    if end {
                        let text = std::mem::take(&mut self.hold);
                        if self.incremental {
                            self.feed_call(&text, true, out);
                        } else {
                            self.finish_call(&text, out);
                        }
                        return;
                    }
                    if self.incremental {
                        let keep = self.marker_prefix_len();
                        let n = self.hold.len() - keep;
                        let head: String = self.hold.drain(..n).collect();
                        if !head.is_empty() {
                            self.feed_call(&head, false, out);
                        }
                    }
                    return;
                }
            }
        }
    }

    fn find_marker(&self) -> Option<(usize, usize, usize)> {
        let mut best: Option<(usize, usize, usize)> = None;
        for (mi, m) in self.markers().iter().enumerate() {
            if let Some(i) = self.hold.find(m)
                && best.is_none_or(|b| i < b.0)
            {
                best = Some((i, m.len(), mi));
            }
        }
        best
    }

    fn find_stop(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for s in &self.stops {
            if let Some(i) = self.hold.find(s.as_str())
                && best.is_none_or(|b| i < b.0)
            {
                best = Some((i, s.len()));
            }
        }
        best
    }

    /// Longest suffix of `hold` that is a prefix of a marker or stop string.
    fn marker_prefix_len(&self) -> usize {
        let h = self.hold.as_bytes();
        let mut keep = 0usize;
        let pats = self
            .markers()
            .iter()
            .map(|s| s.as_bytes())
            .chain(self.stops.iter().map(|s| s.as_bytes()));
        for m in pats {
            let max = m.len().saturating_sub(1).min(h.len());
            for k in (keep + 1..=max).rev() {
                if h[h.len() - k..] == m[..k] {
                    keep = k;
                    break;
                }
            }
        }
        keep
    }

    /// More of the open call's body (`last`: all of it). `false`: it is no call so far, its text is
    /// in `call_raw`.
    fn feed_call(&mut self, text: &str, last: bool, out: &mut Delta) {
        let mut call = self.call.take().unwrap_or_else(|| {
            self.call_raw.clear();
            Call::new()
        });
        let was = call.committed();
        if !was {
            self.call_raw.push_str(text);
        }
        call.feed(text, last, &mut out.call_parts);
        let now = call.committed();
        if now && !was {
            self.n_calls += 1;
            self.call_raw.clear();
        }
        if last {
            if !now {
                let raw = std::mem::take(&mut self.call_raw);
                out.content.push_str(TOOL_START);
                out.content.push_str(&raw);
            }
            self.call = None;
        } else {
            self.call = Some(call);
        }
    }

    fn finish_call(&mut self, text: &str, out: &mut Delta) {
        let parsed = text.split_once(TOOL_ARGS).and_then(|(name, args)| {
            let name = name.trim();
            let args = args.trim();
            (!name.is_empty()).then_some((name, args))
        });
        if let Some((name, args)) = parsed
            && matches!(
                serde_json::from_str::<serde_json::Value>(args),
                Ok(serde_json::Value::Object(_))
            )
        {
            out.tool_calls.push(ToolCall {
                name: name.to_string(),
                arguments: args.to_string(),
            });
            self.n_calls += 1;
            return;
        }
        out.content.push_str(TOOL_START);
        out.content.push_str(text);
    }
}
