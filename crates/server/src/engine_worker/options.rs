//! How the engine thread is set up.

use super::DraftVocab;
use crate::tower::VisionOptions;
use engine::spec;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::time::Duration;

pub struct Options {
    /// Prefill chunk and expert batch of the resident decoder (`/v1/models` reports them).
    pub chunk: Arc<AtomicU32>,
    pub batch: Arc<AtomicU32>,
    /// Multiple of 4096 in 16384..=524288; 262144 by default.
    pub ctx: u32,
    /// Q8_0 K/V cells (the serving format at 262144) instead of F16.
    pub kv_q8: bool,
    /// MTP drafts per round (0 = no speculation) and the margin gate of the second draft.
    pub depth: spec::Depth,
    /// Suffix drafts (TODO C3 / C4); `None` = off.
    pub suffix: Option<spec::suffix::SuffixPolicy>,
    /// Static draft-head shortlist size (0 = full head) on top of a ring of 8,192 recent tokens.
    pub shortlist: usize,
    /// Opt-in draft shortlist source (K-285). `None` = stock `sc117` (`data/draft_vocab.u32`).
    pub draft_vocab: Option<DraftVocab>,
    /// Opt-in K-291 two-level VRAM + Host RAM prefix cache budget in MiB (`0` = off = stock `sc117`).
    pub prefix_cache_mb: u64,
    /// Free the card after this long without a request (`None` = keep the model loaded).
    pub idle: Option<Duration>,
    /// Load the model when the thread starts instead of with the first request (TODO TT5): that
    /// request then does not wait for the load. A load the card refuses is reported and tried again
    /// by the first request.
    pub preload: bool,
    /// Bytes that must stay free in each heap on top of the weights when loading.
    pub reserve: u64,
    /// Number of trunk blocks with routed experts in host memory.
    pub host_expert_layers: usize,
    /// Append one JSON line per generation round to this file (TODO B6); `None` = off.
    pub round_log: Option<std::path::PathBuf>,
    /// Image input (TODO V7): the mmproj file; `None` = text only, nothing of vision is built.
    pub vision: Option<VisionOptions>,
    /// Optional DFlash2 parallel block-diffusion drafter GGUF.
    pub dflash2: Option<std::path::PathBuf>,
    /// `<|im_start|>` and the token of the role `system` behind it: where a prompt's system part ends,
    /// a checkpoint is kept ([`super::marks::header_marks`], TODO DC9 / TT1); `None` = unknown.
    pub turn_start: Option<u32>,
    pub system_role: Option<u32>,
}

impl Options {
    /// The serving configuration: 262144 cells in Q8_0, gated adaptive MTP3 with margins
    /// 0.5 / 1 / 2, shortlist 40,960.
    pub fn serving() -> Options {
        Options {
            chunk: Default::default(),
            batch: Default::default(),
            ctx: 262144,
            kv_q8: true,
            depth: spec::Depth::SERVING_MTP3,
            suffix: None,
            shortlist: 40960,
            draft_vocab: None,
            prefix_cache_mb: 0,
            idle: None,
            preload: false,
            reserve: 1 << 30,
            host_expert_layers: 0,
            round_log: None,
            vision: None,
            dflash2: None,
            turn_start: None,
            system_role: None,
        }
    }
}
