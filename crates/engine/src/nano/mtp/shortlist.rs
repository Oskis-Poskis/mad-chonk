//! Draft-head shortlist for the Nano MTP head (ported from the Qwen4 `decode/shortlist.rs`).

use super::*;
use gguf::Model;

#[repr(C)]
#[derive(Clone, Copy)]
struct GatherArgs {
    src: u64,
    dst: u64,
    map: u64,
    first: u32,
    words: u32,
}
unsafe impl Args for GatherArgs {}

/// Host-file source of the quantised `output.weight` rows, used when the full head is not on the
/// device (`load_mtp(..., skip_output = true)`).
pub(super) struct HostRows {
    file: std::fs::File,
    /// Absolute file offset of row 0.
    base: u64,
    row_bytes: u64,
}

impl HostRows {
    fn open(model: &Model, name: &str, row_bytes: u64) -> Result<HostRows> {
        let t = model
            .tensor(name)
            .ok_or_else(|| gpu::Error::Io(format!("missing tensor {name}")))?;
        let f = &model.files[t.shard];
        let file = std::fs::File::open(&f.path)
            .map_err(|e| gpu::Error::Io(format!("{}: {e}", f.path.display())))?;
        Ok(HostRows {
            file,
            base: f.data_offset + t.offset,
            row_bytes,
        })
    }

    /// Reads row `tok` into `out` (`row_bytes` bytes).
    fn row(&self, tok: u32, out: &mut [u8]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        debug_assert_eq!(out.len() as u64, self.row_bytes);
        self.file
            .read_exact_at(out, self.base + tok as u64 * self.row_bytes)
            .map_err(|e| gpu::Error::Io(format!("MTP output row {tok}: {e}")))
    }
}

/// Unique in-range ids (in order) and the token → slot table (or `u32::MAX`).
fn slot_table(ids: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut slot_of = vec![u32::MAX; NANO_VOCAB as usize];
    let mut list: Vec<u32> = Vec::with_capacity(ids.len());
    for &t in ids {
        if t < NANO_VOCAB && slot_of[t as usize] == u32::MAX {
            slot_of[t as usize] = list.len() as u32;
            list.push(t);
        }
    }
    (list, slot_of)
}

/// Fills the host-mapped slot → token map; free ring slots repeat slot 0.
fn fill_map(map: &mut Buffer, list: &[u32], cap: u32) {
    // SAFETY: nothing on the GPU uses the new buffer yet.
    let b = unsafe { map.bytes_mut() };
    for i in 0..cap as usize {
        let t = list.get(i).copied().unwrap_or(list[0]);
        b[4 * i..4 * i + 4].copy_from_slice(&t.to_le_bytes());
    }
}

impl<'g> NanoMtpDecoder<'g> {
    /// Frees a shortlist (and its host staging buffer), returning to the full head.
    fn clear_shortlist(&mut self) {
        if let Some(sl) = self.short.take() {
            self.gpu.free(sl.head);
            self.gpu.free(sl.map);
        }
        if let Some(st) = self.sl_stage.take() {
            self.gpu.free(st);
        }
    }

    /// Sets the MTP draft-head shortlist: drafts are picked among `ids` (most important first;
    /// duplicates and ids beyond the Nano vocabulary are dropped) plus a ring of `ring` context
    /// tokens added through [`NanoMtpDecoder::shortlist_add`]. An empty `ids` with `ring == 0`
    /// returns to the full head (no shortlist). Rows are gathered on the device from the loaded
    /// `output.weight`.
    pub fn set_shortlist(&mut self, ids: &[u32], ring: u32) -> Result<()> {
        self.clear_shortlist();
        let (list, slot_of) = slot_table(ids);
        if list.is_empty() {
            assert_eq!(ring, 0, "a ring needs at least one static token");
            return Ok(());
        }
        let out = self
            .w
            .output
            .expect("MTP output.weight is not loaded on the device");
        let row = out.ty.row_bytes(E as u64);
        assert_eq!(row % 4, 0);
        let cap = (list.len() as u32)
            .checked_add(ring)
            .expect("shortlist capacity overflow");
        assert!(cap > ring, "shortlist capacity must exceed the ring");
        let head = self.gpu.buffer(Heap::Device, cap as u64 * row)?;
        let mut map = self.gpu.buffer(Heap::Bar, cap as u64 * 4)?;
        fill_map(&mut map, &list, cap);
        let args = GatherArgs {
            src: out.addr,
            dst: head.addr,
            map: map.addr,
            first: 0,
            words: (row / 4) as u32,
        };
        let k = &self.k.gather;
        self.gpu.once(|r| {
            r.dispatch(k, [cap, 1, 1], &args);
            r.barrier_host();
        })?;
        self.output_ty = Some(out.ty);
        self.short = Some(NanoShortlist {
            head,
            map,
            cap,
            n_static: list.len() as u32,
            row_bytes: row,
            host: None,
            next: 0,
            slot_of,
            dirty: Vec::new(),
        });
        Ok(())
    }

    /// Like [`NanoMtpDecoder::set_shortlist`], but the head rows are read from `model`'s
    /// `output.weight` on the host: the MTP head must have been loaded with
    /// [`load_mtp`](crate::nano::load_mtp)`(..., skip_output = true)`. The static (and initial ring)
    /// rows are uploaded once; a ring token added later is read from the file on the next draft
    /// step. Slot mapping and draft outputs are identical to the device-gathered shortlist.
    pub fn set_shortlist_host(&mut self, model: &Model, ids: &[u32], ring: u32) -> Result<()> {
        self.clear_shortlist();
        let (list, slot_of) = slot_table(ids);
        if list.is_empty() {
            assert_eq!(ring, 0, "a ring needs at least one static token");
            return Ok(());
        }
        let t = model
            .tensor("output.weight")
            .ok_or_else(|| gpu::Error::Io("missing tensor output.weight".into()))?;
        let row = t.ty.row_bytes(E as u64);
        assert_eq!(row % 4, 0);
        let cap = (list.len() as u32)
            .checked_add(ring)
            .expect("shortlist capacity overflow");
        assert!(cap > ring, "shortlist capacity must exceed the ring");
        let host = HostRows::open(model, "output.weight", row)?;
        let head = self.gpu.buffer(Heap::Device, cap as u64 * row)?;
        let mut map = self.gpu.buffer(Heap::Bar, cap as u64 * 4)?;
        fill_map(&mut map, &list, cap);
        // Upload every slot: static rows in list order, then one copy of row 0 per ring slot (the
        // same rows the device gather writes for the initial map).
        let mut st = Staging::new(self.gpu, (4 << 20).max(row).next_multiple_of(256))?;
        let chunk_rows = (st.chunk / row).max(1) as usize;
        let mut buf = vec![0u8; chunk_rows * row as usize];
        let mut slot = 0usize;
        while slot < cap as usize {
            let n = chunk_rows.min(cap as usize - slot);
            for i in 0..n {
                let tok = list.get(slot + i).copied().unwrap_or(list[0]);
                let o = i * row as usize;
                host.row(tok, &mut buf[o..o + row as usize])?;
            }
            st.upload(self.gpu, &head, slot as u64 * row, &buf[..n * row as usize])?;
            slot += n;
        }
        st.flush(self.gpu)?;
        st.destroy(self.gpu);
        let stage_sz = (row * 64).max(64 << 10).next_multiple_of(256);
        let stage = self.gpu.buffer(Heap::Host, stage_sz)?;
        self.output_ty = Some(t.ty);
        self.sl_stage = Some(stage);
        self.short = Some(NanoShortlist {
            head,
            map,
            cap,
            n_static: list.len() as u32,
            row_bytes: row,
            host: Some(host),
            next: 0,
            slot_of,
            dirty: Vec::new(),
        });
        Ok(())
    }

    /// Whether the draft head can propose `tok`: `None` without a shortlist (full head), else
    /// whether the shortlist currently holds it.
    pub fn in_shortlist(&self, tok: u32) -> Option<bool> {
        self.short
            .as_ref()
            .map(|s| tok < NANO_VOCAB && s.slot_of[tok as usize] != u32::MAX)
    }

    /// (capacity, static slots) of the draft shortlist, if one is set.
    pub fn shortlist(&self) -> Option<(u32, u32)> {
        self.short.as_ref().map(|s| (s.cap, s.n_static))
    }

    /// Makes `tok` draftable: if the shortlist does not hold it, it takes the oldest ring slot
    /// (its row is gathered before the next draft). No-op without a shortlist or without a ring.
    pub fn shortlist_add(&mut self, tok: u32) {
        let Some(sl) = self.short.as_mut() else {
            return;
        };
        let ring = sl.cap - sl.n_static;
        if ring == 0 || tok >= NANO_VOCAB || sl.slot_of[tok as usize] != u32::MAX {
            return;
        }
        let slot = sl.n_static + sl.next % ring;
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { sl.map.bytes_mut() };
        let o = 4 * slot as usize;
        if sl.next >= ring {
            let old = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            sl.slot_of[old as usize] = u32::MAX;
        }
        b[o..o + 4].copy_from_slice(&tok.to_le_bytes());
        sl.slot_of[tok as usize] = slot;
        sl.next = if sl.next + 1 >= 2 * ring {
            ring
        } else {
            sl.next + 1
        };
        if !sl.dirty.contains(&slot) {
            sl.dirty.push(slot);
        }
    }

    /// Empties the ring: only the static tokens are draftable until the ring is filled again.
    pub fn shortlist_clear_ring(&mut self) {
        let Some(sl) = self.short.as_mut() else {
            return;
        };
        let ring = sl.cap - sl.n_static;
        // SAFETY: the GPU is idle between submissions.
        let b = unsafe { sl.map.bytes_mut() };
        let first: [u8; 4] = b[..4].try_into().unwrap();
        for slot in sl.n_static..sl.n_static + sl.next.min(ring) {
            let o = 4 * slot as usize;
            let old = u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            sl.slot_of[old as usize] = u32::MAX;
            b[o..o + 4].copy_from_slice(&first);
            if !sl.dirty.contains(&slot) {
                sl.dirty.push(slot);
            }
        }
        sl.next = 0;
    }

    /// Gathers the rows of the ring slots changed since the last draft.
    pub(super) fn shortlist_sync(&mut self) -> Result<()> {
        let gpu = self.gpu;
        let Some(sl) = self.short.as_mut() else {
            return Ok(());
        };
        if sl.dirty.is_empty() {
            return Ok(());
        }
        sl.dirty.sort_unstable();
        let row = sl.row_bytes;
        if let Some(host) = &sl.host {
            let stage = self
                .sl_stage
                .as_mut()
                .expect("host shortlist staging buffer");
            let rows_per_chunk = (stage.size / row).max(1) as usize;
            let dirty = std::mem::take(&mut sl.dirty);
            let mut i = 0;
            while i < dirty.len() {
                let j = (i + rows_per_chunk).min(dirty.len());
                {
                    // SAFETY: the GPU is idle between submissions; map and stage are host-mapped.
                    let map_b = unsafe { sl.map.bytes_mut() };
                    let stage_b = unsafe { stage.bytes_mut() };
                    for (k, &slot) in dirty[i..j].iter().enumerate() {
                        let o = 4 * slot as usize;
                        let tok = u32::from_le_bytes(map_b[o..o + 4].try_into().unwrap());
                        let so = k * row as usize;
                        host.row(tok, &mut stage_b[so..so + row as usize])?;
                    }
                }
                gpu.once(|r| {
                    for (k, &slot) in dirty[i..j].iter().enumerate() {
                        r.copy(stage, k as u64 * row, &sl.head, slot as u64 * row, row);
                    }
                    r.barrier_host();
                })?;
                i = j;
            }
            return Ok(());
        }
        let out = self
            .w
            .output
            .expect("MTP output.weight is not loaded on the device");
        let (src, dst, map) = (out.addr, sl.head.addr, sl.map.addr);
        let (k, dirty) = (&self.k.gather, &sl.dirty);
        gpu.once(|r| {
            let mut i = 0;
            while i < dirty.len() {
                let mut j = i + 1;
                while j < dirty.len() && dirty[j] == dirty[j - 1] + 1 {
                    j += 1;
                }
                r.dispatch(
                    k,
                    [(j - i) as u32, 1, 1],
                    &GatherArgs {
                        src,
                        dst,
                        map,
                        first: dirty[i],
                        words: (row / 4) as u32,
                    },
                );
                i = j;
            }
            r.barrier_host();
        })?;
        sl.dirty.clear();
        Ok(())
    }
}
