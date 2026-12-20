#!/usr/bin/env python3
"""Golden values for the alesha-v3 loop math (entry3 / mixer3), from the real adapter GGUF.

Synthetic inputs (identical in the Rust test): anchor[i] = sin(i), mprev[i] = cos(2i), i over hc*D.
Prints the first 8 floats of h after entry(p) and after mix(layer 15, p), plus the folded gate rows.
"""
import json
import os
import struct
import sys

import numpy as np

D, HC = 2048, 4
HD = D * HC
EPS = 1e-6
PASSES = 3
T_MAX = 3


def read_gguf(path):
    f = open(path, "rb")
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    assert ver == 3
    n_t = struct.unpack("<Q", f.read(8))[0]
    n_kv = struct.unpack("<Q", f.read(8))[0]

    def rstr():
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode()

    def rval(vt):
        if vt == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vt == 7:
            return f.read(1)[0]
        if vt == 8:
            return rstr()
        if vt == 9:
            et = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack("<Q", f.read(8))[0]
            return [rval(et) for _ in range(n)]
        if vt == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(vt)

    kv = {}
    for _ in range(n_kv):
        k = rstr()
        vt = struct.unpack("<I", f.read(4))[0]
        kv[k] = rval(vt)
    infos = []
    for _ in range(n_t):
        name = rstr()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        infos.append((name, dims, ty, off))
    # the data section starts after the tensor infos, aligned to 32; offsets are relative to it
    pos = f.tell()
    data0 = (pos + 31) // 32 * 32
    f.seek(data0)
    data = f.read()
    tensors = {}
    for name, dims, ty, off in infos:
        assert ty == 0
        n = int(np.prod(dims))
        arr = np.frombuffer(data[off : off + n * 4], dtype=np.float32)
        tensors[name] = arr.reshape(dims)
    return kv, tensors


def main():
    path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.expanduser("~/models/Looped-Qwen4-35B-A3B/loop-adapter.gguf")
    )
    kv, T = read_gguf(path)
    assert kv["loop.hc_count"] == HC and kv["loop.hidden_size"] == D
    c0, c1 = kv["loop.core_start"], kv["loop.core_end"]
    mixers = kv["loop.mixer_layers"]
    s_hat_rms = kv["loop.s_hat_rms"]
    delta_rms = kv["loop.delta_rms_match"]
    rank_e = kv["loop.entry_rank"]

    def gnorm(x, w):
        # x [HC, D], w [HC, D] -> per stream rms norm
        out = np.empty_like(x)
        for c in range(HC):
            row = x[c]
            inv = 1.0 / np.sqrt(np.mean(row * row) + EPS)
            out[c] = row * inv * w[c]
        return out

    def slot(idx, n):
        return max(0, min(idx, min(n - 1, T_MAX - 2)))

    def fold(base, p_, r_, p, th):
        pi = slot(p - 1, p_.shape[0])
        ri = slot(PASSES - 1 - p, r_.shape[0])
        v = base + p_[pi] + r_[ri]
        return np.tanh(v) if th else v

    gs = {p: fold(T["workspace_entry.g_state_base"], T["workspace_entry.g_state_pass"],
                  T["workspace_entry.g_state_rem"], p, True).reshape(HC, D)
          for p in range(1, PASSES)}
    gm = {p: fold(T["workspace_entry.g_mix_base"], T["workspace_entry.g_mix_pass"],
                  T["workspace_entry.g_mix_rem"], p, delta_rms).reshape(HC, D)
          for p in range(1, PASSES)}

    idx = np.arange(HD, dtype=np.float64)
    anchor = np.sin(idx).astype(np.float32).reshape(HC, D)
    mprev = np.cos(2 * idx).astype(np.float32).reshape(HC, D)

    out = {}
    A = T["workspace_entry.entry_a"].astype(np.float64)
    B = T["workspace_entry.entry_b"].astype(np.float64)
    ns_w = T["workspace_entry.norm_s.weight"].astype(np.float64).reshape(HC, D)
    na_w = T["workspace_entry.norm_a.weight"].astype(np.float64).reshape(HC, D)
    for p in range(1, PASSES):
        ns = gnorm(mprev.astype(np.float64), ns_w)
        na = gnorm(anchor.astype(np.float64), na_w)
        cat = np.concatenate([ns.ravel(), na.ravel()])
        tmp = A @ cat
        delta = (B @ tmp).reshape(HC, D)
        h = np.empty((HC, D))
        for c in range(HC):
            rb = np.sqrt(np.mean(anchor[c] ** 2) + EPS)
            sn = np.mean(ns[c] ** 2)
            sd = np.mean(delta[c] ** 2)
            sh = rb / np.sqrt(sn + EPS) if s_hat_rms else rb
            ds = rb / np.sqrt(sd + EPS) if delta_rms else 1.0
            g1 = gs[p][c].astype(np.float64)
            g2 = gm[p][c].astype(np.float64)
            h[c] = anchor[c] + g1 * (ns[c] * sh - anchor[c]) + g2 * delta[c] * ds
        out[f"entry_p{p}"] = h.ravel()[:8].tolist()

    # mixer at the first mixer layer (15 = core step 3)
    for l in mixers[:2]:
        i = l - c0
        px = f"core_steps.{i}.mixer."
        nw = T[px + "norm.weight"].astype(np.float64).reshape(HC, D)
        ma = T[px + "mix_a"].astype(np.float64)
        mb = T[px + "mix_b"].astype(np.float64)
        gamma = T[px + "gamma"].astype(np.float64)
        gp = T[px + "gamma_pass"].astype(np.float64)
        gr = T[px + "gamma_rem"].astype(np.float64)
        dk0 = T[px + "delta_kappa"].astype(np.float64)
        dkp = T[px + "dkappa_pass"].astype(np.float64)
        dkr = T[px + "dkappa_rem"].astype(np.float64)
        g = {p: fold(gamma, gp, gr, p, delta_rms).reshape(HC, D) for p in range(1, PASSES)}
        dk = {p: fold(dk0, dkp, dkr, p, delta_rms).reshape(HC, D) for p in range(1, PASSES)}
        for p in range(1, PASSES):
            ns = gnorm(mprev.astype(np.float64), nw)
            tmp = ma @ ns.ravel()
            delta = (mb @ tmp).reshape(HC, D)
            h = anchor.copy()  # mixer runs on the entry's output in the real flow; here on anchor for isolation
            for c in range(HC):
                rb = np.sqrt(np.mean(h[c] ** 2) + EPS)
                sd = np.mean(delta[c] ** 2)
                ds = rb / np.sqrt(sd + EPS) if delta_rms else 1.0
                h[c] = h[c] + dk[p][c] * h[c] + g[p][c] * delta[c] * ds
            out[f"mix_L{l}_p{p}"] = h.ravel()[:8].tolist()

    print(json.dumps(out))


if __name__ == "__main__":
    main()