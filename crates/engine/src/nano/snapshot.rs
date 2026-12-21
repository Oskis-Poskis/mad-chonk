//! Host snapshots of the Nano sequence state for prefix reuse across requests.
//!
//! A snapshot at length `len` holds the whole GDN arena (recurrent state + conv rings of all GDN
//! layers) and, for every attention layer, the first `len` tokens of the three cache planes (k, v,
//! indexer k). It is copied through a single mapped host buffer when it fits, or in chunks of
//! [`HOST_CHUNK`] for very long contexts.

use super::*;

/// Largest host transfer buffer allocated at once (the device buffer limit is 2 GiB).
const HOST_CHUNK: u64 = 256 << 20;

/// A saved sequence state (see [`NanoDecoder::snapshot`]); plain host memory, no GPU objects.
pub struct NanoSnapshot {
    len: u32,
    data: Vec<u8>,
}

impl NanoSnapshot {
    /// Sequence length (tokens processed from position 0) the snapshot restores to.
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes held in host memory by the snapshot.
    pub fn data_len(&self) -> usize {
        self.data.len()
    }
}

impl NanoDecoder<'_> {
    /// Copy ranges (buffer, offset, length) of the snapshot of the state at `len`.
    fn snap_ranges(&self, len: u32) -> Vec<(&Buffer, u64, u64)> {
        assert!(
            len <= self.ctx,
            "snapshot length {len} beyond ctx {}",
            self.ctx
        );
        let kplane = self.ctx as u64 * self.kv.row_bytes();
        let kl = len as u64 * self.kv.row_bytes();
        let il = len as u64 * IHD as u64 * 2;
        let mut ranges = Vec::with_capacity(1 + 3 * self.caches.len());
        ranges.push((&self.states.buffer, 0, self.states.buffer.size));
        for b in &self.caches {
            ranges.push((b, 0, kl));
            ranges.push((b, kplane, kl));
            ranges.push((b, 2 * kplane, il));
        }
        ranges
    }

    /// Saves the current sequence state (GDN state + attention caches for positions `0..len`) in
    /// host memory. `len` is the number of tokens already processed into the state.
    pub fn snapshot(&self, len: u32) -> Result<NanoSnapshot> {
        let ranges = self.snap_ranges(len);
        let total: u64 = ranges.iter().map(|&(_, _, n)| n).sum();
        let mut data = vec![0u8; total as usize];
        let cap = total.min(HOST_CHUNK);
        let mut host = self.gpu.buffer(Heap::Host, cap)?;
        if total <= HOST_CHUNK {
            let r = self.gpu.once(|r| {
                let mut off = 0u64;
                for &(buf, src, n) in &ranges {
                    r.copy(buf, src, &host, off, n);
                    off += n;
                }
                r.barrier_host();
            });
            if let Err(e) = r {
                self.gpu.free(host);
                return Err(e);
            }
            // SAFETY: the GPU run has finished and the host buffer is coherent mapped memory.
            let bytes = unsafe { host.bytes_mut() };
            data[..total as usize].copy_from_slice(bytes);
        } else {
            let mut out = 0u64;
            for &(buf, src, len) in &ranges {
                let mut p = 0u64;
                while p < len {
                    let n = (len - p).min(cap);
                    let r = self.gpu.once(|r| {
                        r.copy(buf, src + p, &host, 0, n);
                        r.barrier_host();
                    });
                    if let Err(e) = r {
                        self.gpu.free(host);
                        return Err(e);
                    }
                    // SAFETY: as above.
                    let bytes = unsafe { host.bytes_mut() };
                    data[(out + p) as usize..(out + p + n) as usize]
                        .copy_from_slice(&bytes[..n as usize]);
                    p += n;
                }
                out += len;
            }
        }
        self.gpu.free(host);
        Ok(NanoSnapshot { len, data })
    }

    /// Restores a snapshot into the GDN state and the attention cache prefix, leaving the decoder
    /// ready to continue at position `snap.len()`.
    pub fn restore(&self, snap: &NanoSnapshot) -> Result<()> {
        let ranges = self.snap_ranges(snap.len);
        let total: u64 = ranges.iter().map(|&(_, _, n)| n).sum();
        assert_eq!(
            snap.data.len() as u64,
            total,
            "snapshot size does not match this decoder (ctx {})",
            self.ctx
        );
        let cap = total.min(HOST_CHUNK);
        let mut host = self.gpu.buffer(Heap::Host, cap)?;
        if total <= HOST_CHUNK {
            // SAFETY: the host buffer is mapped and idle.
            let bytes = unsafe { host.bytes_mut() };
            bytes[..total as usize].copy_from_slice(&snap.data);
            let r = self.gpu.once(|r| {
                let mut off = 0u64;
                for &(buf, dst, n) in &ranges {
                    r.copy(&host, off, buf, dst, n);
                    off += n;
                }
                r.barrier();
            });
            self.gpu.free(host);
            return r;
        }
        let mut inp = 0u64;
        for &(buf, dst, len) in &ranges {
            let mut p = 0u64;
            while p < len {
                let n = (len - p).min(cap);
                // SAFETY: the host buffer is mapped and idle.
                let bytes = unsafe { host.bytes_mut() };
                bytes[..n as usize]
                    .copy_from_slice(&snap.data[(inp + p) as usize..(inp + p + n) as usize]);
                let r = self.gpu.once(|r| {
                    r.copy(&host, 0, buf, dst + p, n);
                    r.barrier();
                });
                if let Err(e) = r {
                    self.gpu.free(host);
                    return Err(e);
                }
                p += n;
            }
            inp += len;
        }
        self.gpu.free(host);
        Ok(())
    }
}
