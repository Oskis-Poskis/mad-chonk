// Top-k radix bucket select over nb (1024 or 2048, nb/256 bins per thread) descending bins with
// 256 threads; every thread must call it together. Writes the bucket holding the remain-th largest
// count and the remaining rank inside that bucket.
shared uint tb_wsum[8];
shared uint tb_res[2];
uint tb_scan_excl(uint v) {
    uint inc = subgroupInclusiveAdd(v);
    if (gl_SubgroupInvocationID == gl_SubgroupSize - 1u) tb_wsum[gl_SubgroupID] = inc;
    barrier();
    uint w = gl_SubgroupInvocationID < gl_NumSubgroups ? tb_wsum[gl_SubgroupInvocationID] : 0u;
    uint woff = subgroupShuffle(subgroupExclusiveAdd(w), gl_SubgroupID);
    barrier();
    return woff + inc - v;
}
void topk_bucket(uint64_t hist, uint nb, uint remain, out uint bucket, out uint oremain) {
    uint t = gl_LocalInvocationIndex;
    uint ch = nb >> 8u;
    uint high = nb - 1u - t * ch;
    uint s = 0u;
    for (uint i = 0u; i < ch; i++) s += U32Buf(uint64_t(hist)).v[high - i];
    uint above = tb_scan_excl(s);
    if (above < remain && remain <= above + s) {
        uint c = above;
        for (uint i = 0u; i < ch; i++) {
            uint bin = high - i;
            uint cnt = U32Buf(uint64_t(hist)).v[bin];
            if (remain <= c + cnt) {
                tb_res[0] = bin;
                tb_res[1] = remain - c;
                break;
            }
            c += cnt;
        }
    }
    barrier();
    bucket = tb_res[0];
    oremain = tb_res[1];
    barrier();
}
