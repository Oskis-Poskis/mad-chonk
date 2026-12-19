//! The server's command line: usage text, `--help` / `--version`, and the check that every argument
//! is one the server knows. The values themselves are read in `main`.

mod env;
pub use env::check_prefill_chunk;

pub const USAGE: &str = "\
amd-engine-server: Qwen4-35B-A3B (UD-IQ4_XS) on a Radeon RX 7900 XTX behind an OpenAI-compatible endpoint

  amd-engine-server [--model FILE] [--host 127.0.0.1] [--port 8090] [--ctx 131072]
      [--device INDEX|NAME] [--host-expert-layers N] [--list-devices]
      [--mmproj FILE [--image-min-tokens 1024] [--image-max-tokens 1024] [--vision-reserve 256]]
      [--preload] [--idle-unload SECONDS] [--kv q8|f16] [--spec 2] [--margins 0.5,1[,m3] | --no-margins] [--call-margins 0.5,1,2 | --no-call-margins]
      [--suffix auto|hybrid[:K]|K | --no-suffix] [--draft-bridge | --no-draft-bridge] [--dflash2 FILE [--dflash2-min-conf F]] [--shortlist 40960] [--draft-vocab stock|q4x-pl|bpe-code|FILE] [--prefix-cache-mb 0] [--prefill f16|dense|split]
      [--round-log FILE] [--alias NAME] [--temp N] [--top-p N] [--top-k N] [--presence-penalty N]
      [--reasoning-budget N] [--no-tools-note] [--loop-adapter FILE --loop-passes 3]

Model and endpoint
  --model FILE         first shard of the model (…-00001-of-00002.gguf; the second lies beside it).
                       Default: AMD_ENGINE_MODEL, else that file in ./models/,
                       ~/.local/share/amd-engine/ or ~/Downloads/
  --host ADDR          address to listen on (127.0.0.1)
  --port N             port to listen on (8090)
  --ctx N              context in tokens: 65536, 131072 or 262144 (131072); 16384 and 32768
                       leave more VRAM to the desktop and have not been measured yet
  --device INDEX|NAME  the card to open, by its index in --list-devices or a part of its name.
                       Default: the RDNA3 Radeon card with the most VRAM. Any other card is
                       opened as asked and is unverified
  --host-expert-layers N  experimental, store routed experts of the first N trunk layers in RAM
                          (0 to 40, default 0). GPU reads over PCIe can be much slower.
  --list-devices       print the cards the Vulkan loader offers, and exit
  --mmproj FILE        vision projector: accept images in requests
  --image-min-tokens N, --image-max-tokens N
                       tokens per image, 8 to 4096 (1024 both)
  --vision-reserve MIB VRAM to keep free when the projector's weights go on the card (256)
  --preload            load the model into VRAM at start instead of with the first chat request
  --idle-unload SEC    free the card after SEC seconds without a request
  --alias NAME         the model name in responses (amd-engine)

Sampling defaults, for requests that leave the field out (else the model card's values)
  --temp N, --top-p N, --top-k N, --presence-penalty N

Requests (both off by default)
  --reasoning-budget N thinking budget of a request without \"thinking_budget_tokens\": N tokens, and at
                       most three quarters of its max_tokens, so that an answer has room
  --no-tools-note      a request without tools and without a system message gets one that says it has
                       no tools (else the model now and then makes up tool calls as text)

Generation (the defaults are the measured configuration)
  --kv q8|f16          format of the K/V cache (q8 above a context of 65536, f16 at 65536)
  --spec N             draft tokens per round, 0 to 11 (2)
  --spec-adaptive      cap each MTP draft position by its measured EMA acceptance, probing to recover
                       (100% lossless; cannot change produced tokens, only reduces wasted drafts)
  --margins A,B[,C]    acceptance margins of the drafts (0.5,1); --no-margins: none
  --call-margins A,B,C inside tool calls: 3 MTP drafts verified by these margins (0.5,1,2 with --suffix
                       auto); --no-call-margins: the --spec / --margins policy there too
  --suffix SPEC        prompt copying: auto, hybrid[:K] (long match + cooldown), K >= 3, or off
  --draft-bridge       extend MTP or DFlash2 drafts via the suffix index into the verify window (arXiv:2612.23924; 100% lossless)
  --no-draft-bridge    disable DraftBridge even when AMD_ENGINE_DRAFT_BRIDGE=1
  --dflash2 FILE       DFlash2 parallel block-diffusion drafter GGUF (7 parallel drafts/round; 100% lossless)
  --dflash2-min-conf F truncate DFlash2 draft tail below selector confidence F in [0, 1] (0 = off)
  --shortlist N        size of the draft vocabulary (40960)
  --draft-vocab SPEC   draft shortlist source: stock (default), q4x-pl, bpe-code, or .u32 file
  --prefix-cache-mb N  two-level VRAM+RAM prefix cache budget in MiB with system+tools pinning (0 = off)
  --prefill FORMAT     number format of the prompt pass: f16, dense or split (f16)
  --round-log FILE     append one JSON line per generation round to FILE
  --loop-adapter FILE  Looped-Qwen4 adapter (alesha-v3 GGUF): the core layers run T times per token;
                       speculation is off (plain steps); requests may set \"loop_passes\": 1 (stock bypass)
  --loop-passes N      core passes T of the looped adapter, 2 or 3 (3)

  -h, --help           this text
  --version            the version

Environment
  AMD_ENGINE_MODEL     path of the model's first shard (see --model)
  AMD_ENGINE_DEVICE    the card to open (see --device)
  AMD_ENGINE_LOOP      looped adapter GGUF (see --loop-adapter); AMD_ENGINE_LOOP_PASSES: its passes
  AMD_ENGINE_DRAFT_VOCAB  draft shortlist source (see --draft-vocab; unset = stock)
  AMD_ENGINE_SUFFIX    default when --suffix and --no-suffix are absent (auto)
  AMD_ENGINE_DRAFT_BRIDGE  1 = enable --draft-bridge MTP-to-suffix bridging (default off)
  AMD_ENGINE_DFLASH2   path to DFlash2 drafter GGUF (see --dflash2)
  AMD_ENGINE_DFLASH2_MIN_CONF  minimum selector confidence to keep DFlash2 draft tail (see --dflash2-min-conf)
  AMD_ENGINE_ADAPT_MTP 1 = shorten gated MTP3 on low first-draft acceptance (default off)
  AMD_ENGINE_SPEC_ADAPTIVE  1 = enable --spec-adaptive online EMA depth cap (default off)
  AMD_ENGINE_CKPT_EVERY  prompt checkpoint interval in tokens (default 2048; CKPT_EVERY alias)
  AMD_ENGINE_PLE_CACHE 1 = thread-local direct-mapped PLE row cache (opt-in; default off)
  AMD_ENGINE_PREFIX_CACHE_MB  L2 host-RAM prefix cache budget in MiB (see --prefix-cache-mb; 0 = off)
  PF_F16               prefill format when --prefill is omitted
  PF_MAX_TOK           prompt tokens per prefill chunk, a multiple of 64 up to 2048 (1024);
                       2048 is faster on a long prompt and needs more VRAM
  PF_BATCH_TOK         prompt tokens whose routed experts run together, up to 8192; 0 = one
                       chunk. Default 8192 or 4096 where chunks of 2048 are and VRAM allows.
  PF_EXP_AHEAD         pair tiles in flight in the single-f16 expert GEMMs: 0, 1 (default), 2 or 4
  PF_EXP_WAHEAD       1 = load a thread's next weight block before the present block's products

The model is opened at start and loaded into VRAM by the first chat request (--preload: at start).
";

/// Options that take a value.
const VALUES: [&str; 31] = [
    "--host-expert-layers",
    "--reasoning-budget",
    "--model",
    "--host",
    "--port",
    "--ctx",
    "--kv",
    "--spec",
    "--margins",
    "--call-margins",
    "--shortlist",
    "--draft-vocab",
    "--prefix-cache-mb",
    "--idle-unload",
    "--round-log",
    "--suffix",
    "--prefill",
    "--mmproj",
    "--image-min-tokens",
    "--image-max-tokens",
    "--vision-reserve",
    "--device",
    "--alias",
    "--temp",
    "--top-p",
    "--top-k",
    "--presence-penalty",
    "--loop-adapter",
    "--loop-passes",
    "--dflash2",
    "--dflash2-min-conf",
];
/// Options without one.
const FLAGS: [&str; 9] = [
    "--no-tools-note",
    "--no-margins",
    "--no-suffix",
    "--no-call-margins",
    "--spec-adaptive",
    "--draft-bridge",
    "--no-draft-bridge",
    "--preload",
    "--list-devices",
];

/// What the command line asks for before the server starts.
#[derive(Debug, PartialEq, Eq)]
pub enum Early {
    Help,
    Version,
    ListDevices,
    /// Nothing: go on and serve.
    Serve,
}

/// Checks that every argument is known and every option has its value.
pub fn check(a: &[String]) -> Result<Early, String> {
    let mut i = 0;
    while i < a.len() {
        let k = a[i].as_str();
        if k == "--help" || k == "-h" {
            return Ok(Early::Help);
        } else if k == "--version" {
            return Ok(Early::Version);
        } else if VALUES.contains(&k) {
            if i + 1 >= a.len() {
                return Err(format!("{k} needs a value"));
            }
            i += 2;
        } else if k == "--list-devices" {
            return Ok(Early::ListDevices);
        } else if FLAGS.contains(&k) {
            i += 1;
        } else {
            return Err(format!("unknown argument {k:?}; --help lists the options"));
        }
    }
    Ok(Early::Serve)
}

pub fn wait_seconds(
    key: &str,
    value: Option<String>,
) -> Result<Option<std::time::Duration>, String> {
    let n: u32 = value
        .as_deref()
        .unwrap_or("0")
        .parse()
        .map_err(|_| format!("{key}: seconds"))?;
    Ok((n > 0).then(|| std::time::Duration::from_secs(u64::from(n))))
}

pub fn budget(value: Option<String>) -> Result<Option<usize>, String> {
    match value.as_deref() {
        None | Some("-1") => Ok(None),
        Some(n) => n
            .parse()
            .map(Some)
            .map_err(|_| "--reasoning-budget: -1 or a nonnegative token count".into()),
    }
}

pub fn address(host: &str, port: &str) -> String {
    if let Ok(ip) = host.parse::<std::net::Ipv6Addr>() {
        format!("[{ip}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

pub fn check_ring(ctx: u32, q8: bool, explicit: bool) -> Result<(), String> {
    use engine::attn::AttnCache;
    if ctx > 131072 && !explicit && std::env::var_os("KV_HOT").is_none() {
        let n = engine::attn::kv_slots(ctx, 0);
        let ring = AttnCache::bytes_hot(ctx, q8, engine::attn::HOT_MIN);
        if ring + AttnCache::slot_bytes(ctx, q8, n) > AttnCache::bytes(131072, true) {
            return Err(format!("KV_SLOTS = {n}: no room for an automatic hot ring"));
        }
    }
    Ok(())
}

pub fn kv_format(ctx: u32, explicit: Option<&str>) -> Result<bool, String> {
    match explicit {
        None => Ok(ctx > 65536),
        Some("q8") => Ok(true),
        Some("f16") => Ok(false),
        Some(o) => Err(format!("--kv {o}: q8 or f16")),
    }
}

pub fn kv_hot(ctx: u32, value: &str) -> Result<u32, String> {
    if ctx != 262144 {
        return Err("--kv-hot requires --ctx 262144".into());
    }
    value
        .parse::<u32>()
        .ok()
        .filter(|&n| (engine::attn::HOT_MIN..ctx).contains(&n) && n.is_multiple_of(1024))
        .ok_or_else(|| format!("--kv-hot {value}: expected a multiple of 1024 from 4096 to 261120"))
}

/// Validate against the mandatory resident planes before opening the device.
pub fn host_cache_budget(gib: &str, resident: u64) -> Result<u64, String> {
    let n = gib
        .parse::<u64>()
        .ok()
        .filter(|v| (1..=1024).contains(v))
        .ok_or("--host-cache-budget: GiB, 1 to 1024")?
        << 30;
    if n < resident {
        return Err(format!(
            "--host-cache-budget {gib} GiB cannot fit the resident KV planes ({} MiB required before checkpoints)",
            resident.div_ceil(1 << 20)
        ));
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn known_and_unknown() {
        assert_eq!(check(&args("--ctx 65536 --no-suffix")), Ok(Early::Serve));
        assert_eq!(check(&args("--port 1 --help")), Ok(Early::Help));
        assert_eq!(check(&args("--version")), Ok(Early::Version));
        assert!(
            check(&args("--context 65536"))
                .unwrap_err()
                .contains("--context")
        );
        assert!(check(&args("--ctx")).unwrap_err().contains("needs a value"));
        // every option of the usage text is known, and the other way round
        for k in VALUES.iter().chain(&FLAGS) {
            assert!(USAGE.contains(k), "{k} is not in the usage text");
        }
    }
}
