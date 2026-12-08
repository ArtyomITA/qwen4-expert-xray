"""VRAM/RAM map of a Qwen4 GGUF read from the header only (the first megabytes of the file are enough, even truncated).
Prints per layer: MB of the routed experts (gate+up+down), MB of everything else (attention/GDN, shared expert,
hyper-connections), the attention kind (GDN or QSA) and totals. Usage: python gguf_layers.py <file.gguf> [--csv out.csv]
Standard library only."""
import re, struct, sys
from collections import defaultdict

# ggml type id -> (name, bytes per block, elements per block)
T = {0: ("F32", 4, 1), 1: ("F16", 2, 1), 2: ("Q4_0", 18, 32), 3: ("Q4_1", 20, 32), 6: ("Q5_0", 22, 32),
     7: ("Q5_1", 24, 32), 8: ("Q8_0", 34, 32), 10: ("Q2_K", 84, 256), 11: ("Q3_K", 110, 256),
     12: ("Q4_K", 144, 256), 13: ("Q5_K", 176, 256), 14: ("Q6_K", 210, 256), 16: ("IQ2_XXS", 66, 256),
     17: ("IQ2_XS", 74, 256), 18: ("IQ3_XXS", 98, 256), 19: ("IQ1_S", 50, 256), 20: ("IQ4_NL", 18, 32),
     21: ("IQ3_S", 110, 256), 22: ("IQ2_S", 82, 256), 23: ("IQ4_XS", 136, 256), 24: ("I8", 1, 1),
     25: ("I16", 2, 1), 26: ("I32", 4, 1), 27: ("I64", 8, 1), 28: ("F64", 8, 1), 29: ("IQ1_M", 56, 256),
     30: ("BF16", 2, 1)}


class R:
    def __init__(s, b): s.b, s.o = b, 0
    def u(s, f):
        v = struct.unpack_from("<" + f, s.b, s.o); s.o += struct.calcsize(f); return v[0]
    def st(s):
        n = s.u("Q"); v = s.b[s.o:s.o + n].decode("utf-8", "replace"); s.o += n; return v
    def val(s, t):
        sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in sz: return s.u(sz[t])
        if t == 8: return s.st()
        if t == 9:
            et, n = s.u("I"), s.u("Q")
            return [s.val(et) for _ in range(n)]
        raise ValueError(f"kv type {t}")


def leggi(path):
    b = open(path, "rb").read()
    r = R(b)
    assert r.u("I") == 0x46554747, "not a GGUF file"
    ver, nt, nkv = r.u("I"), r.u("Q"), r.u("Q")
    kv = {}
    for _ in range(nkv):
        k = r.st(); kv[k] = r.val(r.u("I"))
    ten = []
    for _ in range(nt):
        name = r.st(); nd = r.u("I"); dims = [r.u("Q") for _ in range(nd)]; t = r.u("I"); r.u("Q")
        assert t in T, f"unknown ggml type {t} in {name}"
        n = 1
        for d in dims: n *= d
        tn, bb, be = T[t]
        ten.append((name, dims, tn, n // be * bb))
    return ver, kv, ten


def main():
    ver, kv, ten = leggi(sys.argv[1])
    arch = kv.get("general.architecture", "?")
    print(f"GGUF v{ver}, arch {arch}, {len(ten)} tensors")
    for k, v in kv.items():
        if k.startswith(arch + ".") and not isinstance(v, list):
            print(f"  {k} = {v}")
        elif k.startswith(arch + ".") and isinstance(v, list) and len(v) <= 64:
            print(f"  {k} = {v}")
    lay = defaultdict(lambda: defaultdict(int))
    tipi = defaultdict(dict)
    glob = {}
    for name, dims, tn, nb in ten:
        m = re.match(r"blk\.(\d+)\.(.+)", name)
        if not m:
            glob[name] = (nb, tn, dims); continue
        l, rest = int(m.group(1)), m.group(2)
        if "_exps" in rest: g = "exps"
        elif "shexp" in rest: g = "shexp"
        elif rest.startswith(("attn_", "indexer", "ssm_")): g = "attn"
        elif rest.startswith("hc_"): g = "hc"
        else: g = "altro"
        lay[l][g] += nb
        if "_exps" in rest: tipi[l][rest.split(".")[0]] = tn
        if rest.startswith("ssm_out"): tipi[l]["kind"] = "GDN"
        if rest.startswith("indexer"): tipi[l]["kind"] = "QSA"
        if g == "exps" and "e" not in tipi[l]: tipi[l]["e"] = dims
    MB = 1e6
    print(f"\n{'layer':>6} {'kind':>4} {'exps MB':>8} {'MB/expert':>9} {'rest MB':>8}  gate/up/down")
    tot = defaultdict(int)
    for l in sorted(lay):
        d = lay[l]; ex = d["exps"]; resto = sum(v for k, v in d.items() if k != "exps")
        nexp = next((x[-1] for x in [tipi[l].get("e")] if x), 1)
        print(f"{l:>6} {tipi[l].get('kind', '-'):>4} {ex / MB:8.1f} {ex / nexp / MB:9.3f} {resto / MB:8.1f}  "
              f"{tipi[l].get('ffn_gate_exps', tipi[l].get('ffn_gate_up_exps', '?'))}/"
              f"{tipi[l].get('ffn_up_exps', '-')}/{tipi[l].get('ffn_down_exps', '?')}")
        for k, v in d.items(): tot[("mtp" if l >= 40 else "main", k)] += v
    print("\nglobal tensors:")
    for k, (nb, tn, dims) in sorted(glob.items(), key=lambda x: -x[1][0]):
        print(f"  {k:32} {tn:6} {nb / MB:9.1f} MB  {dims}")
    print("\ntotals (MB):")
    for k in sorted(tot): print(f"  {k[0]:5} {k[1]:6} {tot[k] / MB:9.1f}")
    fisso = sum(v for (a, k), v in tot.items() if a == "main" and k != "exps") + sum(
        nb for n, (nb, _, _) in glob.items() if n != "token_embd.weight")
    print(f"\ndense part on the GPU (layers 0-39 without routed experts, globals except token_embd): {fisso / MB:.1f} MB")
    print(f"routed experts, layers 0-39: {tot[('main', 'exps')] / MB:.1f} MB")
    if "--csv" in sys.argv:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w") as f:
            f.write("layer,kind,experts_mb,rest_mb\n")
            for l in sorted(lay):
                d = lay[l]
                f.write(f"{l},{tipi[l].get('kind', '-')},{d['exps'] / MB:.2f},"
                        f"{sum(v for k, v in d.items() if k != 'exps') / MB:.2f}\n")


if __name__ == "__main__":
    main()
