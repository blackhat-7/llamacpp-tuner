"""Swift-Qwen4-35B-A3B LiberShift at our exact Unsloth UD-Q6_K_XL recipe.

akumaburn's LiberShift edits 120 tensors of ukisai/Swift-Qwen4-35B-A3B (every layer's ffn_down_exps,
ffn_down_shexp and attention output: attn_output / ssm_out); everything else is the source's.  His own Q6_K file
drops attention, shared experts and the head to Q6_K, where UD-Q6_K_XL keeps Q8_0.  So: copy ukisai's Q6_K_XL
shard 1 and overwrite only those 120 tensors in place, each with the same type and byte size:

  * Q8_0 tensors from LiberShift's Q8_0 GGUF.  Q8_0 ignores the imatrix, so these are the bytes Unsloth's recipe
    would make; the script checks that on unedited Q8_0 tensors, which must match ukisai's byte for byte.
  * ffn_down_exps (Q6_K) from LiberShift's MACaQ-R Q6_K GGUF (refined Q6_K, not a re-quantization of Q8_0).

Only those tensors are downloaded (HTTP ranges, ~10 GB).  Shard 2 (the n-gram table) is unchanged.

    python -I swift_abl_graft.py --base Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf --out OUT.gguf
"""

import argparse
import concurrent.futures
import os
import shutil
import struct
import sys
import time
import urllib.request

REPO = "https://huggingface.co/akumaburn/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-GGUF/resolve/da8a5dc6d1383be5c2837d1766636ebae0011db3/"
Q8 = [
    REPO + f"Q8_0/Swift-Qwen4-35B-A3B-LiberShift-Q8_0-0000{i}-of-00002.gguf"
    for i in (1, 2)
]
Q6 = [
    REPO
    + f"MACaQ-R-Q6_K/Swift-Qwen4-35B-A3B-LiberShift-MACaQ-R-Q6_K-0000{i}-of-00002.gguf"
    for i in (1, 2)
]
BLOCK = {
    8: (32, 34),
    14: (256, 210),
}  # ggml type -> (elements, bytes) per block: Q8_0, Q6_K
TRUNK = 40
HEADER_BYTES = 64 << 20


def get(url: str, start: int, end: int) -> bytes:
    """Bytes [start, end) of url."""
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end - 1}"}
            )
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start:
                raise OSError(f"short read {len(data)} of {end - start}")
            return data
        except OSError as e:
            print(f"retry {attempt + 1}: {url} {start}: {e}", file=sys.stderr)
            time.sleep(5)
    raise OSError(f"giving up on {url} {start}")


class Buf:
    def __init__(self, data: bytes):
        self.data, self.pos = data, 0

    def read(self, fmt: str):
        v = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += struct.calcsize("<" + fmt)
        return v

    def str(self) -> str:
        (n,) = self.read("Q")
        s = self.data[self.pos : self.pos + n].decode()
        self.pos += n
        return s

    def value(self, t: int):
        scalars = {
            0: "B",
            1: "b",
            2: "H",
            3: "h",
            4: "I",
            5: "i",
            6: "f",
            7: "?",
            10: "Q",
            11: "q",
            12: "d",
        }
        if t in scalars:
            return self.read(scalars[t])[0]
        if t == 8:
            return self.str()
        if t == 9:
            at, n = self.read("IQ")
            return [self.value(at) for _ in range(n)]
        raise ValueError(f"gguf value type {t}")


def tensors(head: bytes) -> dict:
    """name -> (ggml type, absolute offset, byte size) for one GGUF shard, from its first bytes."""
    b = Buf(head)
    assert b.data[:4] == b"GGUF"
    b.pos = 4
    _, n_tensors, n_kv = b.read("IQQ")
    align = 32
    for _ in range(n_kv):
        k = b.str()
        (t,) = b.read("I")
        v = b.value(t)
        if k == "general.alignment":
            align = v
    info = []
    for _ in range(n_tensors):
        name = b.str()
        (nd,) = b.read("I")
        dims = b.read("Q" * nd)
        ty, off = b.read("IQ")
        info.append((name, ty, dims, off))
    data_start = -(-b.pos // align) * align
    out = {}
    for name, ty, dims, off in info:
        n = 1
        for d in dims:
            n *= d
        size = n // BLOCK[ty][0] * BLOCK[ty][1] if ty in BLOCK else None
        out[name] = (ty, data_start + off, size)
    return out


def remote(urls: list) -> dict:
    out = {}
    for url in urls:
        for name, (ty, off, size) in tensors(get(url, 0, HEADER_BYTES)).items():
            out[name] = (url, ty, off, size)
    return out


def edited() -> list:
    """The 120 LiberShift tensors (MTP block 40 untouched)."""
    names = []
    for layer in range(TRUNK):
        names += [
            f"blk.{layer}.ffn_down_exps.weight",
            f"blk.{layer}.ffn_down_shexp.weight",
        ]
    return names


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--base",
        required=True,
        help="ukisai's Swift-Qwen4-35B-A3B-Q6_K_XL-00001-of-00002.gguf",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()

    with open(a.base, "rb") as f:
        base = tensors(f.read(HEADER_BYTES))
    q8, q6 = remote(Q8), remote(Q6)

    names = edited()
    for layer in range(
        TRUNK
    ):  # attention output: attn_output in sparse-attention layers, ssm_out in GDN layers
        names += [
            n
            for n in (f"blk.{layer}.attn_output.weight", f"blk.{layer}.ssm_out.weight")
            if n in base
        ]
    assert len(names) == 120, len(names)

    plan = []
    for n in names:
        ty, off, size = base[n]
        src = q6 if ty == 14 else q8
        url, sty, soff, ssize = src[n]
        assert (sty, ssize) == (ty, size), (n, ty, size, sty, ssize)
        plan.append((n, off, url, soff, size))

    # Q8_0 is deterministic: unedited Q8_0 tensors must match ukisai's file exactly, edited ones must not.
    with open(a.base, "rb") as f:

        def same(n: str) -> bool:
            ty, off, size = base[n]
            url, _, soff, _ = q8[n]
            n_bytes = min(size, 1 << 20)
            f.seek(off)
            return f.read(n_bytes) == get(url, soff, soff + n_bytes)

        for n in (
            "blk.0.ffn_gate_shexp.weight",
            "blk.3.attn_q.weight",
            "blk.17.attn_qkv_gate.weight",
            "output.weight",
        ):
            assert same(n), f"unedited {n} differs: not the same Q8_0 conversion"
        for n in (
            "blk.0.ffn_down_shexp.weight",
            "blk.3.attn_output.weight",
            "blk.17.ssm_out.weight",
        ):
            assert not same(n), f"edited {n} is unchanged"
    print("check: unedited Q8_0 tensors match ukisai's bytes; edited ones differ")

    part = a.out + ".part"
    shutil.copyfile(a.base, part)
    total = sum(p[4] for p in plan)
    done = 0
    chunk = 64 << 20
    fd = os.open(part, os.O_WRONLY)
    try:
        jobs = [
            (off + i, url, soff + i, min(chunk, size - i))
            for _, off, url, soff, size in plan
            for i in range(0, size, chunk)
        ]
        with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
            futs = {ex.submit(get, url, s, s + n): (dst, n) for dst, url, s, n in jobs}
            for fut in concurrent.futures.as_completed(futs):
                dst, n = futs[fut]
                os.pwrite(fd, fut.result(), dst)
                done += n
                print(
                    f"\r{done / 2**30:.1f} / {total / 2**30:.1f} GiB",
                    end="",
                    flush=True,
                )
        os.fsync(fd)
    finally:
        os.close(fd)
    print()
    os.replace(part, a.out)
    print(f"wrote {a.out}: {len(plan)} tensors from LiberShift")
    return 0


if __name__ == "__main__":
    sys.exit(main())
