"""The comparison groups that fill the card and time the dense linear state (`fsla_bench.measure.groups`), on the host."""
from __future__ import annotations

from fsla_bench.measure import groups


def test_flash_dispatch_changes_only_the_implementation():
    controls = [g for g in groups.STANDARD.values() if g.name.endswith("-dispatch")]
    assert controls
    for group in controls:
        (_, fa2), (_, fa4) = group.flash_arms
        assert fa4 == {**fa2, "impl": "FA4"}
        assert group.trace == () and group.breakdown
        assert len(group.cells) == 1


def test_controlled_decode_and_populated_comparisons_have_matching_scopes():
    from fsla_devtools.cells import cell

    for hidden in groups.HIDDENS:
        for scope in groups.SCOPES:
            empty = groups.STANDARD[f"decode-empty-{scope}-h{hidden}"]
            assert empty.arms == (f"{scope}_decode_empty",)
            assert not empty.flash_arms and not empty.forward
            assert {cell(c).tokens for c in empty.cells} == {groups.PREFIXES[0]}
            populated = groups.STANDARD[f"decode-populated-{scope}-h{hidden}"]
            assert populated.arms == (f"{scope}_decode_populated", *dict(populated.flash_arms))
            assert populated.forward and populated.jit
            assert tuple(p["context"] for _, p in populated.flash_arms) == groups.PREFIXES
            assert all(p["native"] and p["retain"] and p["scope"] == scope for _, p in populated.flash_arms)
            assert all(cell(c).decode_steps for c in populated.cells[:-1])
            assert set(empty.cells) <= set(populated.cells)


def test_each_continuation_covers_the_declared_prefix_lengths():
    from fsla_devtools.cells import cell

    for hidden in groups.HIDDENS:
        for scope in groups.SCOPES:
            for chunk in (128, 256, 1024, 4096):
                group = groups.STANDARD[f"prefill-continued-{scope}-h{hidden}-c{chunk}"]
                assert group.arms[0] == f"{scope}_prefill_continued"
                assert group.forward and group.breakdown
                assert tuple(cell(c).context for c in group.cells[:-1]) == groups.PREFIXES
                assert all(cell(c).tokens == chunk for c in group.cells)
                assert tuple(p["context"] for _, p in group.flash_arms) == groups.PREFIXES
                assert all(p["native"] and p["retain"] and p["scope"] == scope for _, p in group.flash_arms)


def test_fla_comparisons_preserve_geometry_and_explicit_segmentation():
    from fsla_devtools.cells import cell

    covered = set()
    for group in groups.STANDARD.values():
        if not group.linear_arms:
            continue
        assert group.jit
        for _, params in group.linear_arms:
            scope = params["scope"]
            assert scope in groups.SCOPES
            assert not params["segment"] or (scope != "op" and 0 < params["segment"] < cell(group.cells[-1]).tokens)
            if group.forward:
                assert group.arms[0] == f"{scope}_prefill_stateless"
                for c in group.cells[:-1]:
                    assert (params["dk"], params["hidden"]) == (cell(c).routing.N, cell(c).hidden_size)
                    if scope == "projected":
                        covered.add(c)
    assert covered == set(groups.SWEEP_CELLS) | set(groups.STATE_CELLS)


def test_measurement_roster_is_complete_and_unambiguous():
    from fsla_devtools.cells import central

    registry = central()
    groups.check_labels(groups.GROUPS.values())
    for name, group in groups.GROUPS.items():
        groups.check(group, registry)
        assert group.arms and len(group.arms) == len(set(group.arms))
        assert all(isinstance(a, str) for a in group.arms)
        assert len(group.cells) == len(set(group.cells))
        assert len(f"session.diag-{name}.program.sh.repo_mapping") <= 255
        if group.forward:
            scope, operation, state = group.arms[0].split("_")
            assert name.removeprefix("diag-").startswith(f"{operation}-{state}-{scope}-")
            refs = group.flash_arms or group.linear_arms
            assert tuple(dict(refs)) == group.arms[1:]
            assert all(params["scope"] == scope for _, params in refs)
    for name, diagnostic in groups.DIAGNOSTICS.items():
        source = groups.STANDARD[name.removeprefix("diag-")]
        assert (diagnostic.cells, diagnostic.arms) == (source.cells, source.arms)
        assert diagnostic.trace == ("cuda",) and not source.trace
    assert set(groups.GATE) <= groups.STANDARD.keys()


def test_a_group_is_refused_whose_layer_cells_differ_from_its_stated_hidden_heads_and_terms():
    import dataclasses

    import pytest
    from fsla_devtools.cells import central

    registry = central()
    decode = groups.GROUPS["decode-populated-projected-h2048"]
    groups.check(decode, registry)
    for stated in ((1024, 4, 4), (2048, 8, 4), (2048, 4, 2)):
        with pytest.raises(ValueError, match="states layers"):
            groups.check(dataclasses.replace(decode, layers=(stated,)), registry)
    with pytest.raises(ValueError, match="states no"):
        groups.check(dataclasses.replace(decode, layers=()), registry)
    #: the 1,024-hidden group's arms with the 2,048-hidden cells: the cells' own hidden width is read, not their name
    narrow = groups.GROUPS["decode-populated-projected-h1024"]
    with pytest.raises(ValueError, match="states layers"):
        groups.check(dataclasses.replace(narrow, cells=decode.cells), registry)
    arm, params = decode.flash_arms[0]
    with pytest.raises(ValueError, match="KV heads"):
        groups.check(dataclasses.replace(decode, flash_arms=((arm, {**params, "kv_heads": 8}),)), registry)


def test_a_pair_is_refused_whose_feature_dimension_or_heads_are_not_the_fsla_slot_count_and_write_heads():
    import dataclasses

    import pytest
    from fsla_devtools.cells import central

    registry = central()
    pair = groups.GROUPS["prefill-stateless-projected-h2048-t65536-n4096-fla"]
    groups.check(pair, registry)
    with pytest.raises(ValueError, match="slot count"):
        groups.check(dataclasses.replace(pair, linear_arms=((pair.arms[1], {**pair.linear_arms[0][1], "dk": 256}),)), registry)
    with pytest.raises(ValueError, match="claims 16 head"):
        groups.check(dataclasses.replace(pair, heads=16, cells=(*pair.cells[:-1], "qkv-L65536-dv64-h16")), registry)
    with pytest.raises(ValueError, match="claims N = 65536"):
        groups.check(dataclasses.replace(pair, states=65536), registry)


def test_a_reused_label_with_other_parameters_is_refused():
    import dataclasses

    import pytest

    base = groups.GROUPS["prefill-stateless-projected-h256-t65536-q16-kv4-dispatch"]
    groups.check_labels(groups.GROUPS.values())
    arm, params = base.flash_arms[0]
    other = dataclasses.replace(base, name="other", flash_arms=((arm, {**params, "kv_heads": 99}),))
    with pytest.raises(ValueError, match="is .* in group"):
        groups.check_labels([base, other])
