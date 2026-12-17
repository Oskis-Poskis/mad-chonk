#!/usr/bin/env python3
"""Convert a Looped-Qwen4-35B-A3B alesha-v3 adapter (safetensors + sidecar json) to loop-adapter.gguf.

The engine loads the trunk GGUF and the adapter GGUF separately (crates/model/src/loop.rs).
Only the runtime tensors are kept: the workspace entry, the cross-pass mixers, and the raw
per-pass gate rows (folding happens at load time in Rust). All-zero LoRA tensors, pass/rem
deltas and the lora_a matrices are dropped (the adapter's LoRAs are no-ops: every lora_b is zero).

Usage: python3 tools/loop/make_loop_gguf.py CKPT.safetensors CKPT.json OUT.gguf [--passes 3]
"""
import json
import struct
import sys

# GGUF value types
U32, BOOL, STR, ARRAY, F64 = 4, 7, 8, 9, 12
F32_DTYPE = 0  # GgmlType F32


def wstr(out, s):
    b = s.encode("utf-8")
    out += struct.pack("<Q", len(b))
    out += b
    return out


def wkv(out, k, vt, v):
    out = wstr(out, k)
    out += struct.pack("<I", vt)
    if vt == U32:
        out += struct.pack("<I", v)
    elif vt == BOOL:
        out += struct.pack("<B", 1 if v else 0)
    elif vt == STR:
        out = wstr(out, v)
    elif vt == F64:
        out += struct.pack("<d", v)
    elif vt == ARRAY:
        et, items = v
        out += struct.pack("<I", et)
        out += struct.pack("<Q", len(items))
        for it in items:
            if et == U32:
                out += struct.pack("<I", it)
            elif et == F64:
                out += struct.pack("<d", it)
            else:
                raise ValueError(et)
    else:
        raise ValueError(vt)
    return out


def main():
    args = sys.argv[1:]
    passes = 3
    if "--passes" in args:
        i = args.index("--passes")
        passes = int(args[i + 1])
        del args[i : i + 2]
    st_path, js_path, out_path = args

    with open(st_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr.pop("__metadata__", {})
        data = f.read()
    if meta.get("format") != "alesha-v3":
        sys.exit(f"not an alesha-v3 export (format={meta.get('format')!r})")
    side = json.load(open(js_path))
    lc = side.get("loop_config", side)
    if side.get("version", 3) != 3:
        sys.exit(f"sidecar version {side.get('version')}, only 3 is supported")

    c0 = lc["core_start"]
    c1 = lc["core_end"]
    mixers = sorted(lc["mixer_layers"])
    d, hc = lc["hidden_size"], lc["hc_count"]
    hd = hc * d
    t_max = side.get("T_max", lc.get("max_passes", 3))

    keep = {}
    # entry
    for name in (
        "workspace_entry.norm_s.weight",
        "workspace_entry.norm_a.weight",
        "workspace_entry.entry_a",
        "workspace_entry.entry_b",
        "workspace_entry.g_state_base",
        "workspace_entry.g_state_pass",
        "workspace_entry.g_state_rem",
        "workspace_entry.g_mix_base",
        "workspace_entry.g_mix_pass",
        "workspace_entry.g_mix_rem",
    ):
        keep[name] = hdr[name]
    # mixers
    for l in mixers:
        i = l - c0
        px = f"core_steps.{i}.mixer."
        for suffix in (
            "norm.weight",
            "mix_a",
            "mix_b",
            "gamma",
            "gamma_pass",
            "gamma_rem",
            "delta_kappa",
            "dkappa_pass",
            "dkappa_rem",
        ):
            name = px + suffix
            if name not in hdr:
                sys.exit(f"missing tensor {name}")
            keep[name] = hdr[name]

    # sanity: every lora_b must be zero (the engine refuses trained LoRAs)
    import numpy as np

    def arr(name):
        v = hdr[name]
        a, b = v["data_offsets"]
        raw = data[a:b]
        if v["dtype"] == "F32":
            return np.frombuffer(raw, dtype=np.float32)
        if v["dtype"] == "BF16":
            return (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        raise ValueError(f"{name}: dtype {v['dtype']}")

    n_zero = 0
    for k in hdr:
        if k.endswith(".lora_b"):
            v = arr(k)
            if v.size and np.any(v != 0):
                sys.exit(f"{k} is not zero: trained LoRAs are not supported")
            n_zero += 1

    # shapes for the entry and mixers
    def shape(name):
        return hdr[name]["shape"]

    assert shape("workspace_entry.entry_a") == [lc["entry_rank"], 2 * hd]
    assert shape("workspace_entry.entry_b") == [hd, lc["entry_rank"]]
    assert shape("workspace_entry.g_state_pass")[1] == hd
    for l in mixers:
        i = l - c0
        assert shape(f"core_steps.{i}.mixer.mix_a") == [lc["mixer_rank"], hd]
        assert shape(f"core_steps.{i}.mixer.mix_b") == [hd, lc["mixer_rank"]]

    # build the GGUF
    n_tensors = len(keep)
    kvs = []
    kvs.append(("general.architecture", STR, "qwen4exp"))
    kvs.append(("general.name", STR, "Looped-Qwen4-35B-A3B alesha-v3 adapter"))
    kvs.append(("general.file_type", U32, 0))
    kvs.append(("loop.version", U32, 3))
    kvs.append(("loop.hc_count", U32, hc))
    kvs.append(("loop.hidden_size", U32, d))
    kvs.append(("loop.core_start", U32, c0))
    kvs.append(("loop.core_end", U32, c1))
    kvs.append(("loop.t_max", U32, t_max))
    kvs.append(("loop.passes_trained", U32, lc.get("max_trained_passes", passes)))
    kvs.append(("loop.mixer_layers", ARRAY, (U32, mixers)))
    kvs.append(("loop.entry_rank", U32, lc["entry_rank"]))
    kvs.append(("loop.mixer_rank", U32, lc["mixer_rank"]))
    kvs.append(("loop.mode", STR, lc.get("mode", "gated_workspace")))
    kvs.append(("loop.mixer_source", STR, lc.get("mixer_source", "core_exit")))
    kvs.append(("loop.s_hat_rms", BOOL, lc.get("s_hat_mode", "rms_match") == "rms_match"))
    kvs.append(("loop.delta_rms_match", BOOL, bool(lc.get("delta_rms_match", True))))
    kvs.append(("loop.per_pass_conditioning", BOOL, bool(lc.get("per_pass_conditioning", True))))
    kvs.append(("loop.cd_omega", F64, float(lc.get("loop_cd_omega", 0.0))))
    kvs.append(("loop.source_step", U32, side.get("step", 0)))
    if side.get("sha256"):
        kvs.append(("loop.source_sha256", STR, side["sha256"]))

    out = b"GGUF" + struct.pack("<I", 3)
    out += struct.pack("<Q", n_tensors)
    out += struct.pack("<Q", len(kvs))
    for k, vt, v in kvs:
        out = wkv(out, k, vt, v)

    # tensor info, then data; alignment 32
    infos = b""
    offs = {}
    pos = 0
    order = [k for k in keep]  # insertion order: entry, then mixers
    for name in order:
        t = keep[name]
        dims = t["shape"]
        assert t["dtype"] == "F32", f"{name}: dtype {t['dtype']}"
        n = 1
        for x in dims:
            n *= x
        offs[name] = pos
        pos += n * 4
        ti = wstr(b"", name)
        ti += struct.pack("<I", len(dims))
        for x in dims:
            ti += struct.pack("<Q", x)
        ti += struct.pack("<I", F32_DTYPE)
        ti += struct.pack("<Q", offs[name])
        infos += ti
    out += infos
    # pad to alignment 32
    pad = (-len(out)) % 32
    out += b"\0" * pad
    for name in order:
        a, b = keep[name]["data_offsets"]
        out += data[a:b]
    with open(out_path, "wb") as f:
        f.write(out)
    total = sum(1 for _ in order)
    print(f"wrote {out_path}: {total} tensors, {n_zero} zero lora_b verified, {len(out)/2**20:.1f} MiB")


if __name__ == "__main__":
    main()