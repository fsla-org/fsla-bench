"""The FSLA arms registry (`fsla_bench.models.fsla`): every build of a cell is the same layer, built only through
fla, and its state is read back off that layer. CPU only."""
from __future__ import annotations

import pytest
import torch

from fsla_bench.models import fsla as cells


def _params(module):
    return dict(module.named_parameters())


@pytest.mark.parametrize("wiring", sorted(cells.WIRINGS))
def test_the_mixer_and_the_bare_layer_are_the_same_layer(wiring):
    """zoology's mixer config and the bare fla layer build bit-identical parameters from one cell."""
    from zoology.mixers.fsla import FSLAMixer

    c = cells.cell(wiring, 64)
    torch.manual_seed(0)
    layer = cells.layer(c, hidden_size=128, num_heads=2, d_v=64)
    torch.manual_seed(0)
    config = cells.mixer_config(c, n_heads=2, d_v=64)
    mixer = FSLAMixer(d_model=128, layer_idx=0, **config["kwargs"])
    a, b = _params(layer), _params(mixer.layer)
    assert sorted(a) == sorted(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert config["name"] == "zoology.mixers.fsla.FSLAMixer"


def test_a_cell_is_fslas_own_layer_with_the_wirings_routing():
    import fsla

    c = cells.cell("fsla-arm1-densread-sparsewrite", 256)
    layer = cells.layer(c, hidden_size=128, num_heads=2, d_v=64)
    assert type(layer.layer) is fsla.FSLA
    assert layer.routing.topology.widths == (16, 16)
    assert layer.routing == c.routing == fsla.Routing(
        topology=(16, 16), write=fsla.RoutingTerm((fsla.entmax(1.5), fsla.softmax())),
        read=(fsla.RoutingTerm((fsla.softmax(), fsla.softmax())),), bias=True)


#: EACH ARM'S DOCUMENTED DEFINITION, stated apart from the registry's spelling: its levels outermost first, each
#: (write, read), the read `tied` where it IS the write side's routing on that level (one solve). These are the
#: definitions the arms were registered with in fsla's earlier level spellings (fsla 9d4763a9^,
#: fsla/routing/producer.py): `split_routing(alpha, sparse_duty="write")` is entmax(alpha) on the write and softmax on
#: the read, `sparse_duty="read"` the reverse; `dense_routing` softmax on both, untied; `tied_routing(activation)` the
#: activation's one solve, the read the write.
DEFINITIONS = {
    "fsla-arm1-densread-sparsewrite": [("entmax-1.5", "softmax"), ("softmax", "softmax")],
    "fsla-arm3-levelsplit": [("entmax-1.5", "softmax"), ("softmax", "entmax-1.5")],
    "fsla-d1-dense": [("softmax", "softmax")],
    "fsla-arm3-levelsplit-a2w": [("entmax-2", "softmax"), ("softmax", "entmax-1.5")],
    "fsla-d1-dense-tied": [("softmax", "tied")],
    "fsla-hybrid-tiedtop": [("entmax-1.5", "tied"), ("entmax-1.5", "softmax")],
}


def _named(entry) -> str:
    import fsla

    if type(entry) is type(fsla.tied()):
        return "tied"
    if isinstance(entry, fsla.SoftmaxActivation):
        return "softmax"
    assert isinstance(entry, fsla.EntmaxActivation), entry
    return f"entmax-{entry.alpha:g}"


def test_every_wiring_has_a_documented_definition():
    assert sorted(DEFINITIONS) == sorted(cells.WIRINGS)
    assert all(len(DEFINITIONS[w]) == depth for w, depth in cells.WIRINGS.items())


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("wiring", sorted(cells.WIRINGS))
def test_each_arms_routing_is_its_documented_definition(wiring, bias):
    """The built layer's routing, read off the layer: the widths, each level's write and read (split, dense or tied),
    one read term a write head, the projection's bias, and the projection's columns a write head -- every write level's
    width, every untied read level's, then the write term's gain and the read term's."""
    widths = (8, 8) if cells.WIRINGS[wiring] == 2 else (64,)
    built = cells.layer(cells.cell(wiring, 64, bias=bias), hidden_size=128, num_heads=2, d_v=64)
    topology = built.routing.topology
    assert topology.widths == widths and built.routing.read_terms == 1
    assert [(_named(w), _named(r)) for w, r in zip(topology.write, topology.read[0], strict=True)] == DEFINITIONS[wiring]
    assert built.routing.bias is bias and (built.layer.route_bias is not None) is bias
    assert built.routing.write.gain is True and built.routing.read[0].gain is True
    assert built.routing.gain_bias_init is None and built.routing.gain_columns == 2
    untied = sum(width for width, (_w, r) in zip(widths, DEFINITIONS[wiring], strict=True) if r != "tied")
    assert built.layer.route_W.shape == (2, sum(widths) + untied + built.routing.gain_columns, 128)
    assert built.layer.read_terms == 1 and built.layer.decay is None


def test_state_is_read_off_the_built_layer():
    for n in (16, 64, 256):
        layer = cells.layer(cells.cell("fsla-arm1-densread-sparsewrite", n), hidden_size=128, num_heads=4, d_v=64)
        assert cells.state_floats(layer) == (4 * n * 64, 4 * n)


def test_state_capacity_excludes_projection_padding():
    from zoology.mixers.fsla import FSLAMixer

    config = cells.mixer_config(cells.cell("fsla-d1-dense", 16), n_heads=2, d_v=45)
    mixer = FSLAMixer(d_model=128, layer_idx=0, **config["kwargs"])
    assert mixer.layer.layer.op_d_v == 48
    assert cells.state_floats(mixer.layer) == (32 * 45, 32)
    assert mixer.state_size(sequence_length=1) == mixer.state_size(sequence_length=4096) == 32 * 46


def test_an_unknown_wiring_or_a_mismatched_width_is_refused():
    with pytest.raises(ValueError, match="wiring"):
        cells.Cell("fsla-arm9", (16,))
    with pytest.raises(ValueError, match="level"):
        cells.Cell("fsla-d1-dense", (8, 8))


@torch.no_grad()
def test_adapter_dispatches_stateless_and_cached_inputs(monkeypatch):
    from fla.models.utils import Cache

    wrapped = cells.layer(cells.cell("fsla-d1-dense", 16), hidden_size=128, num_heads=2, d_v=64).eval()
    prompt = torch.zeros(1, 4, 128)
    token = prompt[:, :1]
    cache = Cache()
    seen = []

    # Exercise FSLA.forward and the real cache on CPU. Only the two device paths are stand-ins.
    def prefill(x, state, *, output):
        assert output == "full" and x is prompt
        seen.append(state)
        return x, state

    def decode(x, state, *, output):
        assert output == "full" and x is token
        seen.append(state)
        return x

    monkeypatch.setattr(wrapped.layer, "_prefill", prefill)
    monkeypatch.setattr(wrapped.layer, "_decode", decode)
    y, attention, returned = wrapped(prompt)
    assert y is prompt and attention is None and returned is None
    assert seen == [None]

    y, attention, returned = wrapped(prompt, past_key_values=cache, use_cache=True)
    assert y is prompt and attention is None and returned is cache
    state = cache[0]["recurrent_state"]
    assert state is not None and state is seen[1]
    y, attention, returned = wrapped(token, past_key_values=cache, use_cache=True)
    assert y is token and attention is None and returned is cache
    assert seen[2] is state and cache[0]["recurrent_state"] is state
    assert cache.get_seq_length() == 5


def test_adapter_refuses_masked_tokens_before_dispatch():
    wrapped = cells.layer(cells.cell("fsla-d1-dense", 16), hidden_size=128, num_heads=2, d_v=64).eval()
    with pytest.raises(NotImplementedError, match="attention_mask"):
        wrapped(torch.zeros(1, 2, 128), attention_mask=torch.tensor([[1, 0]]))
