//! Nano weight placement: keep the trunk off the unused `token_embd` GPU copy, and on the RX 7900
//! XTX put only the routed expert tensors needed to fit alongside the decode state and the full
//! prefill arena into host memory. Which expert tensors are hosted is chosen to minimise host bytes
//! (each hosted byte is read on the PCIe path for 10/512 of the tokens per MoE layer) under the
//! `host_layers` cap on distinct trunk blocks.

use super::*;
use crate::weights::{self, DeviceWeights, LoadReport, Plan, expert_block};
use gguf::Model;
use model::nano::NanoConfig;
use std::collections::HashSet;

mod place;
use place::select_host;

/// Loads the Nano trunk: all tensors except `token_embd.weight` (the host decodes it from the
/// mmap; no Nano GPU kernel reads it) and the routed expert tensors selected for host memory.
///
/// `reserve` is the free device-heap headroom to keep beyond the weights, the decoder, and the
/// full-chunk prefill arena. `host_layers` caps the number of trunk blocks whose routed experts may
/// be hosted; 0 forbids host experts.
pub fn load_weights(
    gpu: &Gpu,
    model: &Model,
    cfg: &NanoConfig,
    reserve: u64,
    host_layers: usize,
    ctx: u32,
) -> Result<(DeviceWeights, LoadReport)> {
    load_weights_kv(
        gpu,
        model,
        cfg,
        reserve,
        host_layers,
        ctx,
        NanoKv::default(),
    )
}

/// [`load_weights`] with an explicit attention KV-cache format for the device-budget calculation.
pub fn load_weights_kv(
    gpu: &Gpu,
    model: &Model,
    cfg: &NanoConfig,
    reserve: u64,
    host_layers: usize,
    ctx: u32,
    kv: NanoKv,
) -> Result<(DeviceWeights, LoadReport)> {
    let ts = model.tensors();
    let skip: HashSet<usize> = ts
        .iter()
        .enumerate()
        .filter(|(_, t)| t.shard == 0 && t.name == "token_embd.weight")
        .map(|(i, _)| i)
        .collect();
    let bar_shared = gpu.heap_index(Heap::Bar)? == gpu.heap_index(Heap::Device)?;
    let fixed = decoder_fixed_bytes(cfg, ctx, kv, bar_shared)
        + prefill::fixed_bytes(ctx, PF_CHUNK, bar_shared);
    let free = gpu.budget(Heap::Device)?.free();
    let budget = free.saturating_sub(reserve).saturating_sub(fixed);
    let empty = HashSet::new();
    let base = weights::plan_custom(model, false, &skip, &empty);
    let mut host = HashSet::new();
    let mut plan: Plan = base;
    for _ in 0..4 {
        let dev = plan.bytes(Heap::Device) + plan.bytes(Heap::Bar);
        if dev <= budget {
            break;
        }
        let need = dev - budget;
        let selected = select_host(
            ts,
            &skip,
            need,
            host_layers,
            cfg.n_layer,
            &cfg.attn,
            Some(model),
        )
        .ok_or(gpu::Error::OutOfBudget {
            heap: Heap::Device,
            need: reserve + fixed + dev,
            free,
        })?;
        host = selected;
        plan = weights::plan_custom(model, false, &skip, &host);
    }
    let dev = plan.bytes(Heap::Device) + plan.bytes(Heap::Bar);
    if dev > budget {
        return Err(gpu::Error::OutOfBudget {
            heap: Heap::Device,
            need: reserve + fixed + dev,
            free,
        });
    }
    gpu.check_budget(Heap::Device, dev, reserve)?;
    if !host.is_empty() {
        let host_heap = gpu.heap_index(Heap::Host)?;
        if host_heap == gpu.heap_index(Heap::Device)? || host_heap == gpu.heap_index(Heap::Bar)? {
            return Err(gpu::Error::Missing(
                "host experts need a separate system memory heap".into(),
            ));
        }
        gpu.check_budget(
            Heap::Host,
            plan.bytes(Heap::Host),
            (2 * weights::STAGING) + reserve,
        )?;
    }
    weights::load_plan(gpu, model, plan)
}

/// Loads the Nano MTP head block: like [`load_weights`] but for the separate MTP GGUF.
///
/// `token_embd.weight` is never uploaded (the draft embedding lookup runs on the host; no GPU kernel
/// reads it). With `skip_output` the full `output.weight` LM head is also left in the file/mmap: a
/// draft-head shortlist set with [`NanoMtpDecoder::set_shortlist_host`] supplies its rows from host
/// memory instead, saving the full 855 MB head on the card. With `host_experts` the two routed
/// expert stacks of block 40 (1.61 GiB MXFP4) stay in GPU-addressable host memory, the same way
/// [`load_weights`] hosts trunk experts.
pub fn load_mtp(
    gpu: &Gpu,
    model: &Model,
    skip_output: bool,
    host_experts: bool,
    reserve: u64,
) -> Result<(DeviceWeights, LoadReport)> {
    let mut skip = HashSet::new();
    let mut host = HashSet::new();
    for (i, t) in model.tensors().iter().enumerate() {
        if t.shard != 0 {
            continue;
        }
        if t.name == "token_embd.weight" || (skip_output && t.name == "output.weight") {
            skip.insert(i);
        }
        if host_experts && expert_block(&t.name) == Some(model::nano::N_LAYER) {
            host.insert(i);
        }
    }
    let plan = weights::plan_custom(model, false, &skip, &host);
    let mut need = plan.bytes(Heap::Device);
    let device = gpu.heap_index(Heap::Device)?;
    if gpu.heap_index(Heap::Bar)? == device {
        need += plan.bytes(Heap::Bar);
    }
    gpu.check_budget(Heap::Device, need, reserve)?;
    if !host.is_empty() {
        let host_heap = gpu.heap_index(Heap::Host)?;
        if host_heap == device || host_heap == gpu.heap_index(Heap::Bar)? {
            return Err(gpu::Error::Missing(
                "host experts need a separate system memory heap".into(),
            ));
        }
        gpu.check_budget(
            Heap::Host,
            plan.bytes(Heap::Host),
            (2 * weights::STAGING) + reserve,
        )?;
    }
    weights::load_plan(gpu, model, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::GgmlType;

    fn tensor(block: usize, kind: &str, units: u64) -> gguf::TensorInfo {
        // F32 dims [4, units] -> 16 * units bytes.
        gguf::TensorInfo {
            name: format!("blk.{block}.ffn_{kind}_exps.weight"),
            dims: vec![4, units],
            ty: GgmlType::F32,
            offset: 0,
            shard: 0,
        }
    }

    #[test]
    fn select_host_minimises_bytes_under_block_cap() {
        // Every block has a 25-unit down and a 37-unit up (16 bytes per unit).
        let ts: Vec<_> = (0..3)
            .flat_map(|b| [tensor(b, "down", 25), tensor(b, "up", 37)])
            .collect();
        let skip = HashSet::new();
        let bytes = |sel: &HashSet<usize>| -> u64 { sel.iter().map(|&i| ts[i].n_bytes()).sum() };
        let blocks = |sel: &HashSet<usize>| -> HashSet<usize> {
            sel.iter()
                .map(|&i| expert_block(&ts[i].name).unwrap())
                .collect()
        };
        // Need 70 units: best is 37 + 37 (2 blocks); one block can only give 62.
        let s = select_host(&ts, &skip, 70 * 16, 2, 3, &[], None).unwrap();
        assert_eq!(bytes(&s), 74 * 16);
        assert_eq!(blocks(&s).len(), 2);
        assert!(select_host(&ts, &skip, 70 * 16, 1, 3, &[], None).is_none());
        // Need 63 units: one full block (25 + 37 = 62) is not enough; 25 + 37 + 25 = 87
        // or 37 + 37 = 74 wins.
        let s = select_host(&ts, &skip, 63 * 16, 2, 3, &[], None).unwrap();
        assert_eq!(bytes(&s), 74 * 16);
        // A bigger cap does not select unnecessary tensors.
        let s = select_host(&ts, &skip, 30 * 16, 3, 3, &[], None).unwrap();
        assert_eq!(bytes(&s), 37 * 16);
        assert_eq!(blocks(&s).len(), 1);
        assert!(select_host(&ts, &skip, 1000 * 16, 3, 3, &[], None).is_none());
        assert!(select_host(&ts, &skip, 1, 0, 3, &[], None).is_none());
    }
}
