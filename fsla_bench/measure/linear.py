"""THE DENSE LINEAR-ATTENTION REFERENCE: standard linear attention from flash-linear-attention (FLA), on a central QKV cell.

    fla_linear(cell, params) -> Timed    a timing entry of fsla-devtools' timing system: its launch, what it built, its reset

`measure/sessions.bzl` declares it a timing entry on every QKV cell a group names it on, in the bench's bundle. FLA's
`chunk_linear_attn` (the fork the bench's environment holds) is the recurrence `S_t = S_{t-1} + k_t v_t^T`,
`o_t = q_t S_t` with a state `S` of `d_k x d_v` per head, unnormalized, in bf16 over 64-token chunks: the state a
sparse FSLA state of N = d_k leaves stands against. The cell is fsla-devtools' (`fsla_devtools.cells.qkv`): its tokens,
its value width and its heads, its values the central draw's; the queries and keys are not the cell's, which are
`dv` wide: parameter `dk` is their feature dimension (65,536 is FSLA's N), drawn from the cell's seed plus one at build.
The entry is evidence of what a dense state of that width costs, not a competitor: where FLA refuses the width or the
device cannot hold it, building the entry makes one call and that refusal is recorded as the entry's failure, as torch's
refusal of a flash call is, before anything is timed. Each sample is one call under devtools' stopwatch, which wraps the
entry's `launch`; a call carries no state.
"""
from __future__ import annotations

#: the parameters the entry reads: the queries' and keys' feature dimension `dk`
PARAMS = ("dk",)


def fla_linear(cell, params):
    import torch
    from fla.ops.linear_attn import chunk_linear_attn
    from fsla_devtools.cells.form import DTYPES
    from fsla_devtools.cells.qkv import realize
    from fsla_devtools.timing import Timed

    if cell.kind != "qkv":
        raise TypeError(f"the linear-attention reference takes a QKV cell (fsla_devtools.cells.qkv), got a {cell.kind} cell")
    unknown = sorted(set(params) - set(PARAMS))
    if unknown or "dk" not in params:
        raise ValueError(f"the linear-attention reference reads {PARAMS} and needs `dk`, got {sorted(params)}")
    dk = int(params["dk"])
    if dk < 1:
        raise ValueError(f"`dk` is a feature dimension of at least 1: got {dk}")
    b, h, t, dv = cell.B, cell.H, cell.tokens, cell.dv
    _, _, v = realize(cell)
    v = v.transpose(1, 2).contiguous()
    generator = torch.Generator(device="cuda").manual_seed(cell.seed + 1)
    #: drawn a block of tokens at a time, so the float32 draw never holds a width-`dk` tensor whole
    q, k = (torch.empty(b, t, h, dk, device="cuda", dtype=cell.torch_dtype) for _ in range(2))
    for x in (q, k):
        for start in range(0, t, 1024):
            x[:, start:start + 1024] = torch.randn(b, min(1024, t - start), h, dk, device="cuda", dtype=torch.float32,
                                                   generator=generator).to(cell.torch_dtype)

    def launch():
        with torch.no_grad():
            return chunk_linear_attn(q, k, v, normalize=False)[0]

    launch()
    built = {"cell": cell.name, "level": "op", "library": "fla", "torch": torch.__version__, "backend": "chunk_linear_attn",
             "tokens": t, "d_k": dk, "d_v": dv, "heads": h, "batch": b, "dtype": DTYPES[cell.dtype], "normalize": False,
             "state_per_head": dk * dv, "device": torch.cuda.get_device_name(0)}
    return Timed(launch=launch, built=built)
