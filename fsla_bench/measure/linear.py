"""THE DENSE LINEAR-ATTENTION REFERENCE: standard linear attention from flash-linear-attention (FLA), on a central QKV cell.

    fla_linear(cell, params) -> Timed    a timing entry of fsla-devtools' timing system: its launch, what it built, its reset

`measure/sessions.bzl` declares it a timing entry on every QKV cell a group names it on, in the bench's bundle. FLA's
`chunk_linear_attn` (the fork the bench's environment holds) is the recurrence `S_t = S_{t-1} + k_t v_t^T`,
`o_t = q_t S_t` with a state `S` of `d_k x d_v` per head, in bf16 over 64-token chunks: the state a
sparse FSLA state of N = d_k leaves stands against. The cell is fsla-devtools' (`fsla_devtools.cells.qkv`): its tokens,
its value width and its heads, its values the central draw's; the queries and keys are not the cell's, which are
`dv` wide: parameter `dk` is their feature dimension (65,536 is FSLA's N), drawn from the cell's seed plus one at build.
The entry is evidence of what a dense state of that width costs, not a competitor: where FLA refuses the width or the
device cannot hold it, building the entry makes one call and that refusal is recorded as the entry's failure, as torch's
refusal of a flash call is, before anything is timed. Each sample is one call under devtools' stopwatch, which captures the
entry's `launch` into a CUDA graph and replays it; a call carries no state.

THE ENTRY'S LEVEL: without parameter `hidden` the call is the OP, `chunk_linear_attn` alone on the queries and keys
drawn at build, NORMALIZED (`normalize=True`: the output divided by the queries' product with the running sum of the keys,
as FSLA's and FA4's attention-only outputs are), and the cell's values; parameter `norm` = 0 (the op only) leaves it
unnormalized, the form of the records stored in it. With `hidden` = h (the model width of the layer, the cell family's
256) the call is the LAYER, timed in the one call: a hidden state `x` of `[batch, tokens, h]` (drawn once at build from
the cell's seed plus one) is projected by bf16 GEMMs to the queries and keys of width `dk` and the values of width `dv`
for each of the cell's heads, the feature map `elu + 1` (standard linear attention's) is applied to the queries and keys,
FLA's `chunk_linear_attn` runs NORMALIZED (`normalize=True`: the output divided by the queries' product with the running
sum of the keys), and the call returns the heads' values `[batch, tokens, heads * dv]`: the scope of FSLA's and FA4's layer
entries, which leave the output projection out. Parameter `out` = 1 adds the output projection back to `h` (the scope of the
records stored with it, kept under its own parameter). The weights are drawn once
at build, scaled by one over the root of their input width. A dense map's projections cost `h x dk` a token where a
factored map's cost `h x` the sum of its factors, so the layer level prices what the op level leaves out.
"""
from __future__ import annotations

#: the parameters the entry reads: the queries' and keys' feature dimension `dk`, the layer's model width `hidden` (0: the
#: op alone), `out` (1: the layer's output projection too; 0, the default: none, as FSLA's and FA4's layer entries) and
#: `norm` (0: the op unnormalized; 1, the default: normalized, as the layer always is)
PARAMS = ("dk", "hidden", "out", "norm")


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
    dk, hidden, out, norm = (int(params["dk"]), int(params.get("hidden", 0)), int(params.get("out", 0)),
                             int(params.get("norm", 1)))
    if dk < 1 or hidden < 0 or out not in (0, 1) or (out and not hidden) or norm not in (0, 1) or (hidden and not norm):
        raise ValueError(f"`dk` is a feature dimension of at least 1, `hidden` a width, `out` 0 or 1 (1 only with a "
                         f"`hidden`) and `norm` 0 or 1 (0 only without one): got {dk}, {hidden}, {out}, {norm}")
    b, h, t, dv = cell.B, cell.H, cell.tokens, cell.dv
    dtype = cell.torch_dtype
    generator = torch.Generator(device="cuda").manual_seed(cell.seed + 1)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", dtype=torch.float32, generator=generator) * scale).to(dtype)

    if hidden:
        #: the layer's hidden state and weights: the queries and keys come out of the GEMMs, never drawn
        x = draw(b, t, hidden)
        w_q, w_k = (draw(hidden, h * dk, scale=hidden ** -0.5) for _ in range(2))
        w_v = draw(hidden, h * dv, scale=hidden ** -0.5)
        if out:
            w_o = draw(h * dv, hidden, scale=(h * dv) ** -0.5)
    else:
        _, _, v = realize(cell)
        v = v.transpose(1, 2).contiguous()
        #: drawn a block of tokens at a time, so the float32 draw never holds a width-`dk` tensor whole
        q, k = (torch.empty(b, t, h, dk, device="cuda", dtype=dtype) for _ in range(2))
        for tensor in (q, k):
            for start in range(0, t, 1024):
                tensor[:, start:start + 1024] = draw(b, min(1024, t - start), h, dk)

    def feature_map(tensor):
        #: `elu + 1` in place: the projection's output is the only tensor of its width
        return torch.nn.functional.elu(tensor, inplace=True).add_(1)

    def launch():
        with torch.no_grad():
            if not hidden:
                return chunk_linear_attn(q, k, v, normalize=bool(norm))[0]
            q_, k_ = (feature_map(torch.matmul(x, w).view(b, t, h, dk)) for w in (w_q, w_k))
            v_ = torch.matmul(x, w_v).view(b, t, h, dv)
            o = chunk_linear_attn(q_, k_, v_, normalize=True)[0].reshape(b, t, h * dv)
            return torch.matmul(o, w_o) if out else o

    launch()
    built = {"cell": cell.name, "level": "layer" if hidden else "op", "library": "fla",
             "torch": torch.__version__, "backend": "chunk_linear_attn",
             "tokens": t, "d_k": dk, "hidden": hidden, "d_v": dv, "heads": h, "batch": b, "dtype": DTYPES[cell.dtype],
             "normalize": bool(norm), "feature_map": "elu+1" if hidden else None,
             "projection": "cublas" if hidden else None, "output_projection": bool(out), "state_per_head": dk * dv,
             "device": torch.cuda.get_device_name(0)}
    return Timed(launch=launch, built=built)
