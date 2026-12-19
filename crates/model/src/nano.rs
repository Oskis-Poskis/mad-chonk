//! Mistral 5 Nano (NemoChonk 95B-A7B, GGUF arch `nemochonk`): hyperparameters and typed tensor views.
//!
//! Shapes are read from the GGUF `nemochonk.*` metadata (see `research/06-nano-port.md`). Nothing here
//! is the Qwen4 `Weights` type: this module is the model layer of the Nano path; the Qwen4 engine
//! (`crates/engine`) is untouched by it.
//!
//! Layer classification per trunk block `i` (from the GGUF arrays):
//! - `attention.head_count_kv[i] != 0` → sparse-attention layer (`NanoMixer::Attn`), else GDN.
//! - `expert_feed_forward_length[i] != 0` → MoE layer (`NanoFfn::Moe`), else
//!   `feed_forward_length[i] != 0` → dense relu² FFN (`NanoFfn::Dense`), else no FFN at all.
//!
//! Tensor layout notes:
//! - `hc_{attn,ffn}_{read,write}.weight` are vectors of `hc` (3); `hc_{attn,ffn}_mix.weight` is
//!   `[hc][hc]` row-major (F16 or F32; row `r` = weights of output stream `r` over input streams).
//! - GDN tensors are separate (not fused): `attn_q` [h·d → 3072], `attn_k` [h·d·r → 9216],
//!   `attn_v` [h·v·r → 4608], `attn_gate` [h·v → 1536], `attn_output` (the `wo`), `ssm_conv1d` [4, 16896],
//!   `ssm_alpha` [24], `ssm_beta` [72], `ssm_a` [24], `ssm_dt.bias` [24], `ssm_norm` [1536].
//! - Attention: `attn_q` [4096], `attn_k` [256], `attn_v` [256], `attn_output` [4096 → 3072];
//!   indexer: `indexer.attn_k`, `indexer.attn_q_b`, `indexer.proj`, `indexer.{k,q}_norm.{weight,bias}`.
//! - MoE: no gate expert matrix (relu² on `ffn_up_exps`); `ffn_up_exps` [768, 4096, 512],
//!   `ffn_down_exps` [4096, 768, 512], `ffn_gate_inp` [512 × 3072] F32, `exp_probs_b.bias` [512],
//!   `ffn_latent_down` [3072 → 768], `ffn_latent_up` [768 → 3072], `ffn_routed_norm` [768],
//!   `ffn_up_shexp` [3072 → 4096], `ffn_down_shexp` [4096 → 3072].

use super::*;

pub const N_LAYER: usize = 40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterBiasSpace {
    Score,
    Logit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NanoConfig {
    pub n_embd: usize,          // 3072
    pub n_layer: usize,         // 40 (trunk)
    pub n_head: usize,          // 16
    pub n_head_kv: usize,       // 1 (attention layers only)
    pub head_dim: usize,        // 256
    pub rope_freq_base: f64,    // 10000 (metadata only: the attention has no RoPE)
    pub rms_eps: f32,           // 1e-5
    pub ln_eps: f32,            // 1e-6 (indexer LayerNorm)
    pub n_expert: usize,        // 512
    pub n_expert_used: usize,   // 10
    pub n_expert_shared: usize, // 1
    pub expert_ff: usize,       // 4096
    pub shared_ff: usize,       // 4096
    pub moe_latent: usize,      // 768
    pub dense_ff: usize,        // 12288
    pub expert_scale: f32,      // 3.16
    pub expert_weights_norm: bool,
    pub router_bias_space: RouterBiasSpace,
    pub ssm_conv_kernel: usize, // 4
    pub ssm_state: usize,       // 128
    pub ssm_groups: usize,      // 24
    pub ssm_dt_rank: usize,     // 24
    pub ssm_inner: usize,       // 1536
    pub ssm_householder: usize, // 3
    pub hc: usize,              // 3
    pub idx_heads: usize,       // 4
    pub idx_head_dim: usize,    // 128
    pub idx_top_k: usize,       // 2048
    pub attn: Vec<bool>,        // per trunk layer: true = sparse attention, false = GDN
    pub moe: Vec<bool>,         // per trunk layer: routed experts present
    pub dense_ffn: Vec<bool>,   // per trunk layer: dense FFN present
    pub vocab: usize,           // 262144
    pub eos: u32,               // 2
    pub bos: u32,               // 1
    pub pad: u32,               // 11
    pub context_train: usize,   // 1048576
}

fn ints(m: &Model, k: &str) -> Result<Vec<u64>> {
    m.kv(k)
        .and_then(|v| v.as_array())
        .ok_or_else(|| Error(format!("missing array {k}")))?
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| Error(format!("{k}: non-integer"))))
        .collect()
}

impl NanoConfig {
    pub fn from_gguf(m: &Model) -> Result<NanoConfig> {
        let arch = m.kv_str("general.architecture")?;
        if arch != "nemochonk" {
            return Err(Error(format!("architecture {arch}, expected nemochonk")));
        }
        let a = |k: &str| m.kv_u64(&format!("nemochonk.{k}")).map(|v| v as usize);
        let block_count = a("block_count")?;
        let nextn = m.kv_u64("nemochonk.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layer = block_count - nextn;
        let head_kv = ints(m, "nemochonk.attention.head_count_kv")?;
        let ff = ints(m, "nemochonk.feed_forward_length")?;
        let eff = ints(m, "nemochonk.expert_feed_forward_length")?;
        if head_kv.len() < n_layer || ff.len() < n_layer || eff.len() < n_layer {
            return Err(Error(
                "nemochonk: per-layer arrays shorter than the trunk".into(),
            ));
        }
        let b = |k: &str| m.kv(k).and_then(|v| v.as_bool());
        let bias = m.kv_str("nemochonk.router_bias_space")?;
        let router_bias_space = match bias {
            "score" => RouterBiasSpace::Score,
            "logit" => RouterBiasSpace::Logit,
            o => return Err(Error(format!("nemochonk: router_bias_space {o}"))),
        };
        let tokens = m
            .kv("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .map(|a| a.len())
            .unwrap_or(0);
        // `expert_feed_forward_length` and `feed_forward_length` are per-layer arrays; the shared
        // expert width has no metadata key (the tensor `ffn_up_shexp` has it as its row count).
        // The MTP head GGUF only carries block 40's tensors, so scan every block that the metadata
        // says is MoE and take the first one whose shared-expert tensor is actually present.
        let expert_ff = eff.iter().copied().find(|&v| v != 0).unwrap_or(0) as usize;
        let shared_ff = (0..block_count)
            .filter(|&i| eff.get(i).copied().unwrap_or(0) != 0)
            .find_map(|i| {
                m.tensor(&format!("blk.{i}.ffn_up_shexp.weight"))
                    .map(|t| t.dims[1] as usize)
            })
            .unwrap_or(0);
        let c = NanoConfig {
            n_embd: a("embedding_length")?,
            n_layer,
            n_head: a("attention.head_count")?,
            n_head_kv: 1,
            head_dim: a("attention.key_length")?,
            rope_freq_base: m.kv_f64("nemochonk.rope.freq_base")?,
            rms_eps: m.kv_f64("nemochonk.attention.layer_norm_rms_epsilon")? as f32,
            ln_eps: m.kv_f64("nemochonk.attention.layer_norm_epsilon")? as f32,
            n_expert: a("expert_count")?,
            n_expert_used: a("expert_used_count")?,
            n_expert_shared: a("expert_shared_count")?,
            expert_ff,
            shared_ff,
            moe_latent: a("moe_latent_size")?,
            dense_ff: ff.iter().copied().find(|&v| v != 0).unwrap_or(0) as usize,
            expert_scale: m.kv_f64("nemochonk.expert_weights_scale")? as f32,
            expert_weights_norm: b("nemochonk.expert_weights_norm").unwrap_or(false),
            router_bias_space,
            ssm_conv_kernel: a("ssm.conv_kernel")?,
            ssm_state: a("ssm.state_size")?,
            ssm_groups: a("ssm.group_count")?,
            ssm_dt_rank: a("ssm.time_step_rank")?,
            ssm_inner: a("ssm.inner_size")?,
            ssm_householder: 3, // fixed by llama.cpp (nemochonk.cpp load_arch_hparams)
            hc: a("hyper_connection.count")?,
            idx_heads: a("attention.indexer.head_count")?,
            idx_head_dim: a("attention.indexer.key_length")?,
            idx_top_k: a("attention.indexer.top_k")?,
            attn: head_kv[..n_layer].iter().map(|&v| v != 0).collect(),
            moe: eff[..n_layer].iter().map(|&v| v != 0).collect(),
            dense_ffn: ff[..n_layer].iter().map(|&v| v != 0).collect(),
            vocab: tokens,
            eos: m.kv_u64("tokenizer.ggml.eos_token_id")? as u32,
            bos: m.kv_u64("tokenizer.ggml.bos_token_id").unwrap_or(1) as u32,
            pad: m.kv_u64("tokenizer.ggml.padding_token_id").unwrap_or(0) as u32,
            context_train: a("context_length")?,
        };
        c.check(n_layer)?;
        Ok(c)
    }

    /// Refuses any shape outside what the Nano path supports (research/06-nano-port.md).
    fn check(&self, trunk: usize) -> Result<()> {
        let expect: &[(&str, usize, usize)] = &[
            ("n_embd", self.n_embd, 3072),
            ("n_layer", self.n_layer, 40),
            ("n_head", self.n_head, 16),
            ("head_dim", self.head_dim, 256),
            ("rms_eps*1e5", (self.rms_eps * 1e5) as usize, 1),
            ("ln_eps*1e6", (self.ln_eps * 1e6) as usize, 1),
            ("n_expert", self.n_expert, 512),
            ("n_expert_used", self.n_expert_used, 10),
            ("n_expert_shared", self.n_expert_shared, 1),
            ("expert_ff", self.expert_ff, 4096),
            ("shared_ff", self.shared_ff, 4096),
            ("moe_latent", self.moe_latent, 768),
            ("dense_ff", self.dense_ff, 12288),
            ("ssm_conv_kernel", self.ssm_conv_kernel, 4),
            ("ssm_state", self.ssm_state, 128),
            ("ssm_groups", self.ssm_groups, 24),
            ("ssm_dt_rank", self.ssm_dt_rank, 24),
            ("ssm_inner", self.ssm_inner, 1536),
            ("ssm_householder", self.ssm_householder, 3),
            ("hc", self.hc, 3),
            ("idx_heads", self.idx_heads, 4),
            ("idx_head_dim", self.idx_head_dim, 128),
            ("idx_top_k", self.idx_top_k, 2048),
            ("vocab", self.vocab, 262144),
        ];
        for &(k, got, want) in expect {
            if got != want {
                return Err(Error(format!(
                    "unsupported nemochonk model: {k} = {got}, this engine needs {want}"
                )));
            }
        }
        if trunk != N_LAYER {
            return Err(Error(format!("nemochonk: block_count {trunk}")));
        }
        let want_attn = [3, 7, 12, 17, 22, 27, 32, 36];
        for i in 0..N_LAYER {
            let attn = want_attn.contains(&i);
            if self.attn[i] != attn {
                return Err(Error(format!("nemochonk: attention layer pattern at {i}")));
            }
            // The llama.cpp loader allows an attention layer only with experts; the observed
            // model puts attention only on MoE layers.
            if attn && !self.moe[i] {
                return Err(Error(format!("nemochonk: attention layer {i} is not MoE")));
            }
        }
        let want_dense = [0, 1, 38, 39];
        for i in 0..N_LAYER {
            let d = want_dense.contains(&i);
            if self.dense_ffn[i] != d {
                return Err(Error(format!("nemochonk: dense FFN layer pattern at {i}")));
            }
        }
        // no-FFN layers: neither dense nor MoE
        let n_noffn = (0..N_LAYER)
            .filter(|&i| !self.moe[i] && !self.dense_ffn[i])
            .count();
        if n_noffn != 8 {
            return Err(Error(format!(
                "nemochonk: {n_noffn} no-FFN layers, expected 8"
            )));
        }
        Ok(())
    }

    pub fn is_attn(&self, il: usize) -> bool {
        self.attn[il]
    }
    pub fn is_moe(&self, il: usize) -> bool {
        self.moe[il]
    }
    /// Value heads of the delta-net (per GDN layer): `ssm_inner / ssm_groups` = 64.
    pub fn gdn_v(&self) -> usize {
        self.ssm_inner / self.ssm_groups
    }
    /// Channels of the GDN convolution: `h·(d + r·(d + v))` = 16,896.
    pub fn gdn_conv_channels(&self) -> usize {
        self.ssm_groups * (self.ssm_state + self.ssm_householder * (self.ssm_state + self.gdn_v()))
    }
}

/// Hyperconnections of one sublayer: `streams' = mix · streams + write ⊗ update`, the read side
/// `x = rmsnorm(read · streams, norm)`.
#[derive(Debug, Clone)]
pub struct NanoHc {
    pub read: View,  // [3] F32
    pub write: View, // [3] F32
    pub mix: View,   // [3, 3] F16 or F32
}

#[derive(Debug, Clone)]
pub struct NanoGdn {
    pub q: View,       // 3072 × 3072
    pub k: View,       // 3072 × 9216 (r groups of h·d)
    pub v: View,       // 3072 × 4608 (r groups of h·v)
    pub gate: View,    // attn_gate 3072 × 1536
    pub out: View,     // attn_output 1536 × 3072
    pub conv1d: View,  // [4, 16896] F32 (w[k, ch])
    pub alpha: View,   // 3072 × 24
    pub beta: View,    // 3072 × 72
    pub a: View,       // [24] F32
    pub dt_bias: View, // [24] F32
    pub norm: View,    // [1536] F32 (per head over v = 64)
}

#[derive(Debug, Clone)]
pub struct NanoAttn {
    pub q: View,            // 3072 × 4096
    pub k: View,            // 3072 × 256
    pub v: View,            // 3072 × 256
    pub out: View,          // 4096 × 3072
    pub idx_k: View,        // indexer.attn_k 3072 × 128
    pub idx_q_b: View,      // indexer.attn_q_b 3072 × 512
    pub idx_proj: View,     // indexer.proj 3072 × 4
    pub idx_k_norm: View,   // [128] F32
    pub idx_k_norm_b: View, // [128] F32
    pub idx_q_norm: View,   // [3072] F32 (LayerNorm over n_embd)
    pub idx_q_norm_b: View, // [3072] F32
}

#[derive(Debug, Clone)]
pub struct NanoMoe {
    pub router: View,      // ffn_gate_inp 3072 × 512 F32
    pub probs_b: View,     // exp_probs_b.bias [512] F32
    pub up: Experts,       // 512 × 4096 × 768
    pub down: Experts,     // 512 × 768 × 4096
    pub latent_down: View, // 3072 × 768
    pub latent_up: View,   // 768 × 3072
    pub routed_norm: View, // [768] F32
    pub shexp_up: View,    // ffn_up_shexp 3072 × 4096
    pub shexp_down: View,  // ffn_down_shexp 4096 × 3072
}

#[derive(Debug, Clone)]
pub struct NanoDenseFfn {
    pub up: View,   // 3072 × 12288
    pub down: View, // 12288 × 3072
}

#[derive(Debug, Clone)]
pub enum NanoMixer {
    Gdn(NanoGdn),
    Attn(NanoAttn),
}

#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // both variants hold Views; the size difference is a few hundred bytes
pub enum NanoFfn {
    Moe(NanoMoe),
    Dense(NanoDenseFfn),
}

#[derive(Debug, Clone)]
pub struct NanoLayer {
    pub il: usize,
    pub attn_norm: View, // [3072] RMSNorm gamma
    pub hc_attn: NanoHc,
    pub mixer: NanoMixer,
    pub hc_ffn: Option<NanoHc>,
    pub ffn_norm: Option<View>,         // [3072]
    pub ffn_pre_exp_norm: Option<View>, // [3072] (MoE layers only)
    pub hc_moe_read: Option<View>,      // [3] (MoE layers only)
    pub ffn: Option<NanoFfn>,
}

/// Block 40 of the MTP head (separate GGUF): attention + MoE, plus `nextn.*`.
#[derive(Debug, Clone)]
pub struct NanoMtp {
    pub layer: NanoLayer,
    pub eh_proj: View,          // 6144 × 3072
    pub enorm: View,            // [3072]
    pub hnorm: View,            // [3072]
    pub shared_head_norm: View, // [3072]
}

/// The trunk weights of one NemoChonk model file.
pub struct NanoWeights {
    pub model: Model,
    pub cfg: NanoConfig,
    pub token_embd: View,   // 3072 × 262144
    pub output: View,       // 3072 × 262144
    pub output_norm: View,  // [3072]
    pub hc_head_read: View, // [3]
    pub layers: Vec<NanoLayer>,
}

fn get(m: &Model, name: &str) -> Result<View> {
    m.tensor(name)
        .map(View::whole)
        .ok_or_else(|| Error(format!("missing tensor {name}")))
}

fn expect_rows(v: &View, rows: u64, cols: u64, what: &str) -> Result<()> {
    if v.rows != rows || v.cols() != cols {
        return Err(Error(format!(
            "{what}: shape {}×{} (rows×cols), expected {rows}×{cols}",
            v.rows,
            v.cols()
        )));
    }
    Ok(())
}

/// A 1-D GGUF tensor ([len] in ggml order) is one row of `len` columns in [`View`] terms.
fn expect_vec(v: &View, len: u64, what: &str) -> Result<()> {
    if v.rows != 1 || v.cols() != len {
        return Err(Error(format!(
            "{what}: {} rows × {} cols, expected a vector of {len}",
            v.rows,
            v.cols()
        )));
    }
    Ok(())
}

fn experts(m: &Model, name: &str) -> Result<Experts> {
    let t = m
        .tensor(name)
        .ok_or_else(|| Error(format!("missing tensor {name}")))?
        .clone();
    // The GGUF stores trailing unit dimensions ([768, 4096, 512, 1] = 4 dims); accept any
    // count >= 3 as long as the rest are 1.
    if t.dims.len() < 3 || t.dims[3..].iter().any(|&d| d != 1) {
        return Err(Error(format!("{name}: expected 3-D, dims {:?}", t.dims)));
    }
    let (rows, n) = (t.dims[1], t.dims[2]);
    Ok(Experts {
        t,
        n_expert: n,
        rows_per_expert: rows,
    })
}

fn hc(m: &Model, il: usize, which: &str) -> Result<NanoHc> {
    let p = |s: &str| format!("blk.{il}.hc_{which}_{s}.weight");
    let read = get(m, &p("read"))?;
    let write = get(m, &p("write"))?;
    let mix = get(m, &p("mix"))?;
    expect_vec(&read, 3, &p("read"))?;
    expect_vec(&write, 3, &p("write"))?;
    expect_rows(&mix, 3, 3, &p("mix"))?;
    Ok(NanoHc { read, write, mix })
}

fn gdn(m: &Model, cfg: &NanoConfig, il: usize) -> Result<NanoGdn> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let e = cfg.n_embd as u64;
    let h = cfg.ssm_groups as u64;
    let d = cfg.ssm_state as u64;
    let v = cfg.gdn_v() as u64;
    let r = cfg.ssm_householder as u64;
    let g = NanoGdn {
        q: get(m, &p("attn_q.weight"))?,
        k: get(m, &p("attn_k.weight"))?,
        v: get(m, &p("attn_v.weight"))?,
        gate: get(m, &p("attn_gate.weight"))?,
        out: get(m, &p("attn_output.weight"))?,
        conv1d: get(m, &p("ssm_conv1d.weight"))?,
        alpha: get(m, &p("ssm_alpha.weight"))?,
        beta: get(m, &p("ssm_beta.weight"))?,
        a: get(m, &p("ssm_a.weight"))?,
        dt_bias: get(m, &p("ssm_dt.bias"))?,
        norm: get(m, &p("ssm_norm.weight"))?,
    };
    // GGUF dims: ne0 = row length (input K), ne1 = rows (output N).
    expect_rows(&g.q, h * d, e, "gdn attn_q")?;
    expect_rows(&g.k, h * d * r, e, "gdn attn_k")?;
    expect_rows(&g.v, h * v * r, e, "gdn attn_v")?;
    expect_rows(&g.gate, h * v, e, "gdn attn_gate")?;
    expect_rows(&g.out, e, h * v, "gdn attn_output")?;
    expect_rows(
        &g.conv1d,
        cfg.gdn_conv_channels() as u64,
        cfg.ssm_conv_kernel as u64,
        "gdn ssm_conv1d",
    )?;
    expect_rows(&g.alpha, h, e, "gdn ssm_alpha")?;
    expect_rows(&g.beta, h * r, e, "gdn ssm_beta")?;
    expect_vec(&g.a, h, "gdn ssm_a")?;
    expect_vec(&g.dt_bias, h, "gdn ssm_dt.bias")?;
    expect_vec(&g.norm, h * v, "gdn ssm_norm")?;
    Ok(g)
}

fn attn(m: &Model, cfg: &NanoConfig, il: usize) -> Result<NanoAttn> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let e = cfg.n_embd as u64;
    let nq = (cfg.n_head * cfg.head_dim) as u64; // 4096
    let kv = (cfg.n_head_kv * cfg.head_dim) as u64; // 256
    let ih = cfg.idx_heads as u64;
    let id = cfg.idx_head_dim as u64;
    let a = NanoAttn {
        q: get(m, &p("attn_q.weight"))?,
        k: get(m, &p("attn_k.weight"))?,
        v: get(m, &p("attn_v.weight"))?,
        out: get(m, &p("attn_output.weight"))?,
        idx_k: get(m, &p("indexer.attn_k.weight"))?,
        idx_q_b: get(m, &p("indexer.attn_q_b.weight"))?,
        idx_proj: get(m, &p("indexer.proj.weight"))?,
        idx_k_norm: get(m, &p("indexer.k_norm.weight"))?,
        idx_k_norm_b: get(m, &p("indexer.k_norm.bias"))?,
        idx_q_norm: get(m, &p("indexer.q_norm.weight"))?,
        idx_q_norm_b: get(m, &p("indexer.q_norm.bias"))?,
    };
    expect_rows(&a.q, nq, e, "attn_q")?;
    expect_rows(&a.k, kv, e, "attn_k")?;
    expect_rows(&a.v, kv, e, "attn_v")?;
    expect_rows(&a.out, e, nq, "attn_output")?;
    expect_rows(&a.idx_k, id, e, "indexer.attn_k")?;
    expect_rows(&a.idx_q_b, id * ih, e, "indexer.attn_q_b")?;
    expect_rows(&a.idx_proj, ih, e, "indexer.proj")?;
    expect_vec(&a.idx_k_norm, id, "indexer.k_norm.weight")?;
    expect_vec(&a.idx_k_norm_b, id, "indexer.k_norm.bias")?;
    expect_vec(&a.idx_q_norm, e, "indexer.q_norm.weight")?;
    expect_vec(&a.idx_q_norm_b, e, "indexer.q_norm.bias")?;
    Ok(a)
}

fn moe(m: &Model, cfg: &NanoConfig, il: usize) -> Result<NanoMoe> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let e = cfg.n_embd as u64;
    let ne = cfg.n_expert as u64;
    let lat = cfg.moe_latent as u64;
    let ff = cfg.expert_ff as u64;
    let m_ = NanoMoe {
        router: get(m, &p("ffn_gate_inp.weight"))?,
        probs_b: get(m, &p("exp_probs_b.bias"))?,
        up: experts(m, &p("ffn_up_exps.weight"))?,
        down: experts(m, &p("ffn_down_exps.weight"))?,
        latent_down: get(m, &p("ffn_latent_down.weight"))?,
        latent_up: get(m, &p("ffn_latent_up.weight"))?,
        routed_norm: get(m, &p("ffn_routed_norm.weight"))?,
        shexp_up: get(m, &p("ffn_up_shexp.weight"))?,
        shexp_down: get(m, &p("ffn_down_shexp.weight"))?,
    };
    expect_rows(&m_.router, ne, e, "ffn_gate_inp")?;
    expect_vec(&m_.probs_b, ne, "exp_probs_b.bias")?;
    expect_rows(&m_.latent_down, lat, e, "ffn_latent_down")?;
    expect_rows(&m_.latent_up, e, lat, "ffn_latent_up")?;
    expect_vec(&m_.routed_norm, lat, "ffn_routed_norm")?;
    expect_rows(&m_.shexp_up, cfg.shared_ff as u64, e, "ffn_up_shexp")?;
    expect_rows(&m_.shexp_down, e, cfg.shared_ff as u64, "ffn_down_shexp")?;
    if m_.up.n_expert != ne
        || m_.up.row_len_check() != lat
        || m_.up.rows_per_expert != ff
        || m_.down.n_expert != ne
        || m_.down.row_len_check() != ff
        || m_.down.rows_per_expert != lat
    {
        return Err(Error(format!(
            "blk.{il}: unexpected expert shapes (up {}×{}×{}, down {}×{}×{})",
            m_.up.row_len_check(),
            m_.up.rows_per_expert,
            m_.up.n_expert,
            m_.down.row_len_check(),
            m_.down.rows_per_expert,
            m_.down.n_expert
        )));
    }
    Ok(m_)
}

/// `row_len` of an expert stack (the innermost dim of the tensor = input K).
impl Experts {
    pub fn row_len_check(&self) -> u64 {
        self.t.row_len()
    }
}

fn dense_ffn(m: &Model, cfg: &NanoConfig, il: usize) -> Result<NanoDenseFfn> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let e = cfg.n_embd as u64;
    let f = cfg.dense_ff as u64;
    let d = NanoDenseFfn {
        up: get(m, &p("ffn_up.weight"))?,
        down: get(m, &p("ffn_down.weight"))?,
    };
    expect_rows(&d.up, f, e, "ffn_up")?;
    expect_rows(&d.down, e, f, "ffn_down")?;
    Ok(d)
}

fn layer(m: &Model, cfg: &NanoConfig, il: usize) -> Result<NanoLayer> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let attn_norm = get(m, &p("attn_norm.weight"))?;
    expect_vec(&attn_norm, cfg.n_embd as u64, "attn_norm")?;
    let mixer = if cfg.is_attn(il) {
        NanoMixer::Attn(attn(m, cfg, il)?)
    } else {
        NanoMixer::Gdn(gdn(m, cfg, il)?)
    };
    let has_ffn = cfg.moe[il] || cfg.dense_ffn[il];
    let (hc_ffn, ffn_norm, ffn_pre_exp_norm, hc_moe_read, ffn) = if !has_ffn {
        (None, None, None, None, None)
    } else {
        let ffn_norm = Some(get(m, &p("ffn_norm.weight"))?);
        expect_vec(ffn_norm.as_ref().unwrap(), cfg.n_embd as u64, "ffn_norm")?;
        let hc_ffn = Some(hc(m, il, "ffn")?);
        if cfg.moe[il] {
            let pre = get(m, &p("ffn_pre_exp_norm.weight"))?;
            expect_vec(&pre, cfg.n_embd as u64, "ffn_pre_exp_norm")?;
            let read = get(m, &p("hc_moe_read.weight"))?;
            expect_vec(&read, cfg.hc as u64, "hc_moe_read")?;
            (
                hc_ffn,
                ffn_norm,
                Some(pre),
                Some(read),
                Some(NanoFfn::Moe(moe(m, cfg, il)?)),
            )
        } else {
            (
                hc_ffn,
                ffn_norm,
                None,
                None,
                Some(NanoFfn::Dense(dense_ffn(m, cfg, il)?)),
            )
        }
    };
    Ok(NanoLayer {
        il,
        attn_norm,
        hc_attn: hc(m, il, "attn")?,
        mixer,
        hc_ffn,
        ffn_norm,
        ffn_pre_exp_norm,
        hc_moe_read,
        ffn,
    })
}

impl NanoWeights {
    /// Opens the trunk GGUF (one shard). `verify`-style hash checks are not implemented for this path.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<NanoWeights> {
        let model = Model::open(path)?;
        let cfg = NanoConfig::from_gguf(&model)?;
        let layers = (0..cfg.n_layer)
            .map(|il| layer(&model, &cfg, il))
            .collect::<Result<Vec<_>>>()?;
        let token_embd = get(&model, "token_embd.weight")?;
        let output = get(&model, "output.weight")?;
        expect_rows(
            &token_embd,
            cfg.vocab as u64,
            cfg.n_embd as u64,
            "token_embd",
        )?;
        expect_rows(&output, cfg.vocab as u64, cfg.n_embd as u64, "output")?;
        let output_norm = get(&model, "output_norm.weight")?;
        expect_vec(&output_norm, cfg.n_embd as u64, "output_norm")?;
        let hc_head_read = get(&model, "hc_head_read.weight")?;
        expect_vec(&hc_head_read, cfg.hc as u64, "hc_head_read")?;
        Ok(NanoWeights {
            model,
            cfg,
            token_embd,
            output,
            output_norm,
            hc_head_read,
            layers,
        })
    }

    /// Every tensor name referenced by the trunk views.
    pub fn referenced_tensors(&self) -> std::collections::BTreeSet<String> {
        let mut s = std::collections::BTreeSet::new();
        for v in [
            &self.token_embd,
            &self.output,
            &self.output_norm,
            &self.hc_head_read,
        ] {
            s.insert(v.t.name.clone());
        }
        for l in &self.layers {
            let mut add = |v: &View| {
                s.insert(v.t.name.clone());
            };
            add(&l.attn_norm);
            add(&l.hc_attn.read);
            add(&l.hc_attn.write);
            add(&l.hc_attn.mix);
            if let Some(h) = &l.hc_ffn {
                add(&h.read);
                add(&h.write);
                add(&h.mix);
            }
            if let Some(v) = &l.ffn_norm {
                add(v);
            }
            if let Some(v) = &l.ffn_pre_exp_norm {
                add(v);
            }
            if let Some(v) = &l.hc_moe_read {
                add(v);
            }
            match &l.mixer {
                NanoMixer::Gdn(g) => {
                    for v in [
                        &g.q, &g.k, &g.v, &g.gate, &g.out, &g.conv1d, &g.alpha, &g.beta, &g.a,
                        &g.dt_bias, &g.norm,
                    ] {
                        add(v);
                    }
                }
                NanoMixer::Attn(a) => {
                    for v in [
                        &a.q,
                        &a.k,
                        &a.v,
                        &a.out,
                        &a.idx_k,
                        &a.idx_q_b,
                        &a.idx_proj,
                        &a.idx_k_norm,
                        &a.idx_k_norm_b,
                        &a.idx_q_norm,
                        &a.idx_q_norm_b,
                    ] {
                        add(v);
                    }
                }
            }
            match &l.ffn {
                Some(NanoFfn::Moe(m)) => {
                    for v in [
                        &m.router,
                        &m.probs_b,
                        &m.latent_down,
                        &m.latent_up,
                        &m.routed_norm,
                        &m.shexp_up,
                        &m.shexp_down,
                    ] {
                        add(v);
                    }
                    add(&m.up.expert(0));
                    add(&m.down.expert(0));
                }
                Some(NanoFfn::Dense(d)) => {
                    add(&d.up);
                    add(&d.down);
                }
                None => {}
            }
        }
        s
    }
}

impl NanoMtp {
    /// Opens the separate MTP-head GGUF (block 40 + `nextn.*`).
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<(Model, NanoConfig, NanoMtp)> {
        let model = Model::open(path)?;
        let cfg = NanoConfig::from_gguf(&model)?;
        if cfg.n_layer != N_LAYER {
            return Err(Error(format!(
                "MTP GGUF: trunk layer count {} (expected {N_LAYER} + 1 nextn)",
                cfg.n_layer
            )));
        }
        let il = N_LAYER;
        let p = |s: &str| format!("blk.{il}.{s}");
        let attn_norm = get(&model, &p("attn_norm.weight"))?;
        let mixer = NanoMixer::Attn(attn(&model, &cfg, il)?);
        let ffn_norm = get(&model, &p("ffn_norm.weight"))?;
        let pre = get(&model, &p("ffn_pre_exp_norm.weight"))?;
        let eh_proj = get(&model, &p("nextn.eh_proj.weight"))?;
        expect_rows(
            &eh_proj,
            cfg.n_embd as u64,
            2 * cfg.n_embd as u64,
            "nextn.eh_proj",
        )?;
        let enorm = get(&model, &p("nextn.enorm.weight"))?;
        let hnorm = get(&model, &p("nextn.hnorm.weight"))?;
        let shared_head_norm = get(&model, &p("nextn.shared_head_norm.weight"))?;
        let e = cfg.n_embd as u64;
        expect_vec(&enorm, e, "nextn.enorm")?;
        expect_vec(&hnorm, e, "nextn.hnorm")?;
        expect_vec(&shared_head_norm, e, "nextn.shared_head_norm")?;
        expect_vec(&ffn_norm, e, "mtp ffn_norm")?;
        expect_vec(&pre, e, "mtp ffn_pre_exp_norm")?;
        // The MTP block has no hyper-connections: placeholder empty views are never read
        // (the Nano path checks `il >= N_LAYER` before touching hc fields).
        let t = attn_norm.t.clone();
        let empty = View {
            t,
            row0: 0,
            rows: 0,
        };
        let layer = NanoLayer {
            il,
            attn_norm,
            hc_attn: NanoHc {
                read: empty.clone(),
                write: empty.clone(),
                mix: empty,
            },
            mixer,
            hc_ffn: None,
            ffn_norm: Some(ffn_norm),
            ffn_pre_exp_norm: Some(pre),
            hc_moe_read: None,
            ffn: Some(NanoFfn::Moe(moe(&model, &cfg, il)?)),
        };
        Ok((
            model,
            cfg,
            NanoMtp {
                layer,
                eh_proj,
                enorm,
                hnorm,
                shared_head_norm,
            },
        ))
    }
}
