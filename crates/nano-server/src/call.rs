//! Incremental reader for Nano tool calls.
//!
//! After `[TOOL_CALLS]` comes `NAME[ARGS]` followed by the arguments text up to the next
//! `[TOOL_CALLS]` or the end of generation. The name is given out as soon as `[ARGS]` arrives;
//! the arguments then stream as pieces of their trimmed text. A body without a non-empty name
//! and `[ARGS]` stays raw for the caller to keep as content.

use server::text::CallPart;

const ARGS: &str = "[ARGS]";

#[derive(Default)]
pub struct Call {
    buf: String,
    committed: bool,
    args_started: bool,
    broken: bool,
}

fn args(out: &mut Vec<CallPart>, s: &str) {
    if s.is_empty() {
        return;
    }
    match out.last_mut() {
        Some(CallPart::Args(a)) => a.push_str(s),
        _ => out.push(CallPart::Args(s.to_string())),
    }
}

impl Call {
    pub fn new() -> Call {
        Call::default()
    }

    pub fn committed(&self) -> bool {
        self.committed
    }

    /// More of the body; `last`: it ends here (next `[TOOL_CALLS]` or the end of generation).
    pub fn feed(&mut self, text: &str, last: bool, out: &mut Vec<CallPart>) {
        if self.broken {
            self.buf.clear();
            return;
        }
        self.buf.push_str(text);
        if !self.committed {
            let Some(i) = self.buf.find(ARGS) else {
                if last {
                    self.broken = true;
                    self.buf.clear();
                }
                return;
            };
            let name = self.buf[..i].trim().to_string();
            if name.is_empty() {
                self.broken = true;
                self.buf.clear();
                return;
            }
            self.buf.drain(..i + ARGS.len());
            self.committed = true;
            out.push(CallPart::Start(name));
        }
        if !self.args_started {
            let trimmed = self.buf.trim_start().to_string();
            self.buf = trimmed;
            if self.buf.is_empty() {
                return;
            }
            self.args_started = true;
        }
        if last {
            args(out, self.buf.trim_end());
            self.buf.clear();
        } else {
            let cut = self.buf.trim_end().len();
            if cut > 0 {
                let rest = self.buf.split_off(cut);
                args(out, &self.buf);
                self.buf = rest;
            }
        }
    }
}
