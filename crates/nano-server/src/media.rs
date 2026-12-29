//! The Pixtral vision tower beside the Nano decoder in the server worker: loading it with its own
//! device scratch, encoding request images, and substituting image rows into prompt embeddings.

use engine::nano::E;
use engine::pixtral::{Home, Pixtral};
use gpu::Gpu;
use model::nano::NanoWeights;
use server::worker::{Failure, ImageInput};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
pub struct VisionOptions {
    pub mmproj: PathBuf,
    pub max_tokens: u32,
}

/// Image embedding rows kept by content id (LRU): 512 MiB holds ~20 full 2116-row images, so a
/// conversation does not re-encode its images on every turn.
const CACHE_BYTES: usize = 512 << 20;
pub type Rows = Arc<Vec<f32>>;

pub struct Tower {
    vit: Pixtral,
    cache: Vec<(u64, Rows)>,
}

impl Tower {
    pub fn load(g: &Gpu, opt: &VisionOptions) -> Result<Tower, Failure> {
        let t = Instant::now();
        let m = model::gguf::Model::open(&opt.mmproj).map_err(|e| {
            Failure::Unavailable(format!("cannot open {}: {e}", opt.mmproj.display()))
        })?;
        let vit =
            Pixtral::with_scratch(g, &m, opt.max_tokens, Home::Stream, false).map_err(|e| {
                Failure::Unavailable(format!(
                    "cannot load the vision tower {}: {e}",
                    opt.mmproj.display()
                ))
            })?;
        eprintln!(
            "nano engine: vision tower loaded in {:.2} s ({:.1} MiB host tiles, {:.1} MiB scratch)",
            t.elapsed().as_secs_f64(),
            vit.weight_bytes() as f64 / 1048576.0,
            vit.scratch_bytes() as f64 / 1048576.0
        );
        Ok(Tower {
            vit,
            cache: Vec::new(),
        })
    }

    /// Rows of all images in request order, encoding the ones absent from the content cache.
    /// Returns the rows, how many were encoded and the seconds that took.
    pub fn encode(
        &mut self,
        g: &Gpu,
        images: &[ImageInput],
        work: &gpu::Buffer,
    ) -> Result<(Vec<Rows>, usize, f64), Failure> {
        let t = Instant::now();
        let mut out = Vec::with_capacity(images.len());
        let mut encoded = 0usize;
        for im in images {
            if let Some(i) = self.cache.iter().position(|e| e.0 == im.id) {
                let e = self.cache.remove(i);
                out.push(e.1.clone());
                self.cache.push(e);
                continue;
            }
            let need = self.vit.scratch_bytes();
            let r = if work.size >= need && work.heap == gpu::Heap::Device {
                self.vit.encode_in(g, &im.px, false, work)
            } else {
                // Small prefill arena (tight VRAM): fall back to a temporary scratch buffer.
                let tmp = g
                    .buffer(gpu::Heap::Device, need)
                    .map_err(crate::support::failure)?;
                let r = self.vit.encode_in(g, &im.px, false, &tmp);
                g.free(tmp);
                r
            };
            let (v, _) = r.map_err(|e| Failure::Internal(e.to_string()))?;
            let want = image_rows(&im.px) * E as usize;
            if v.len() != want {
                return Err(Failure::Internal(format!(
                    "vision tower returned {} values for an image of {want}",
                    v.len()
                )));
            }
            let rows = Arc::new(v);
            out.push(rows.clone());
            self.cache.push((im.id, rows));
            encoded += 1;
            let mut bytes: usize = self.cache.iter().map(|e| e.1.len() * 4).sum();
            while bytes > CACHE_BYTES && self.cache.len() > 1 {
                let (_, old) = self.cache.remove(0);
                bytes -= old.len() * 4;
            }
        }
        Ok((out, encoded, t.elapsed().as_secs_f64()))
    }

    pub fn destroy(self, g: &Gpu) {
        self.vit.destroy(g);
    }
}

/// Embedding rows of a Pixtral image (including `[IMG_BREAK]` rows).
pub fn image_rows(px: &vision::prep::Pixels) -> usize {
    px.grid.tokens() as usize + px.grid.ny as usize - 1
}

/// Appends the embeddings `[start, start+n)` of the prompt: image rows where an image covers the
/// position, token embeddings otherwise.
#[allow(clippy::too_many_arguments)]
pub fn embed(
    w: &NanoWeights,
    prompt: &[u32],
    images: &[ImageInput],
    rows: &[Rows],
    start: usize,
    n: usize,
    out: &mut Vec<f32>,
) {
    let e = E as usize;
    for i in start..start + n {
        let mut found = false;
        for (im, r) in images.iter().zip(rows) {
            let len = image_rows(&im.px);
            if i >= im.at && i < im.at + len {
                let off = (i - im.at) * e;
                out.extend_from_slice(&r[off..off + e]);
                found = true;
                break;
            }
        }
        if !found {
            let v = w.token_embd.dequant_rows(&w.model, prompt[i] as u64, 1);
            out.extend_from_slice(&v);
        }
    }
}

/// Checks that every image range fits the prompt and every returned row block has the right size.
pub fn validate(prompt: &[u32], images: &[ImageInput], rows: &[Rows]) -> Result<(), Failure> {
    if images.len() != rows.len() {
        return Err(Failure::Internal(
            "image rows do not match image inputs".into(),
        ));
    }
    for (im, r) in images.iter().zip(rows) {
        let n = image_rows(&im.px);
        if im.at + n > prompt.len() || r.len() != n * E as usize {
            return Err(Failure::Internal(format!(
                "image at {} with {n} rows does not fit the prompt of {} tokens",
                im.at,
                prompt.len()
            )));
        }
    }
    Ok(())
}
