"""The comparison groups that fill the card and time the dense linear state (`fsla_bench.measure.groups`), on the host."""
from __future__ import annotations

from fsla_bench.measure import groups


def test_the_fill_group_times_each_implementation_and_level_with_and_without_shared_keys_and_values():
    group = groups.GROUPS["fa-fill-L65536-dv64-kv4"]
    arms = dict(group.flash_arms)
    assert group.cells == ("qkv-L65536-dv64-h4", "qkv-L65536-dv64-h16", "qkv-L65536-dv64-h64")
    assert group.together == (("flash", *arms),)
    assert sorted(arms) == sorted([
        "flash@kv=4", "flash@h=256", "flash@h=256,kv=4", "flash@FA4", "flash@FA4,kv=4", "flash@FA4,h=256",
        "flash@FA4,h=256,kv=4"])
    assert arms["flash@FA4,h=256,kv=4"] == {"impl": "FA4", "hidden": 256, "kv_heads": 4}
    assert group.trace == () and group.breakdown


def test_the_dense_linear_group_halves_the_feature_dimension_from_the_state_count_to_the_value_width():
    group = groups.GROUPS["fla-L65536-dv64"]
    op = [params for _, params in group.linear_arms if "hidden" not in params]
    dks = [params["dk"] for params in op]
    assert dks[0] == 65536 and dks[-1] == 64 and all(a == 2 * b for a, b in zip(dks, dks[1:], strict=False))
    assert group.together == (tuple(arm for arm, params in group.linear_arms if "hidden" not in params),
                              tuple(arm for arm, params in group.linear_arms if "hidden" in params))
    assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)
    assert group.trace == () and group.breakdown
    assert group.jit and not groups.GROUPS["fa-fill-L65536-dv64-kv4"].jit


def test_the_dense_linear_group_times_each_feature_dimension_at_the_op_and_at_the_layer():
    group = groups.GROUPS["fla-L65536-dv64"]
    arms = dict(group.linear_arms)
    dks = [params["dk"] for params in arms.values() if "hidden" not in params]
    assert len(arms) == 2 * len(dks)
    for dk in dks:
        assert arms[f"linear@dk={dk}"] == {"dk": dk, "norm": 0}
        assert arms[f"linear@{dk},h=256"] == {"dk": dk, "hidden": 256, "out": 1}


def test_the_matched_sweep_times_fsla_fa4_with_shared_keys_and_values_and_fla_at_each_hidden_size():
    group = groups.GROUPS["sweep-L65536-dv64"]
    hiddens = (1024, 2048, 4096, 8192)
    assert group.cells[-3:] == ("qkv-L65536-dv64-h4", "qkv-L65536-dv64-h16", "qkv-L65536-dv64-h64")
    assert len(group.cells) == len(groups.SWEEP_CELLS) + 3
    assert dict(group.flash_arms) == {f"flash@FA4,h={h},kv=4": {"impl": "FA4", "hidden": h, "kv_heads": 4} for h in hiddens}
    #: FSLA's prefill with its final state stored beside FA4, the stateless prefill in a session of its own
    assert group.together[:2] == (("layer_prefill_stateful", *dict(group.flash_arms)), ("layer_prefill",))
    assert [{params["hidden"] for arm, params in group.linear_arms if arm in arms} for arms in group.together[2:]] == [
        {h} for h in hiddens]
    assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)


def test_the_state_size_axis_times_fsla_at_each_depth_and_fla_at_the_equal_feature_dimension():
    group = groups.GROUPS["sweep-states-L65536-dv64"]
    assert len(group.cells) == len(groups.STATE_CELLS) + 1 and group.cells[-1] == "qkv-L65536-dv64-h4"
    assert not group.flash_arms
    assert dict(group.linear_arms) == {f"linear@{dk},h=2048": {"dk": dk, "hidden": 2048} for dk in (256, 4096, 65536, 1048576)}
    assert group.together == (("layer_prefill_stateful",), ("layer_prefill",), tuple(dict(group.linear_arms)))
    assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)


def test_the_length_read_term_and_batch_axes_time_fsla_beside_fa4_with_four_shared_heads_in_both_scopes():
    axes = [groups.GROUPS[name] for name in groups.GROUPS if name.startswith("sweep-") and "states" not in name
            and "gain" not in name and name != "sweep-L65536-dv64"]
    lengths = [g for g in axes if g.name.startswith("sweep-L")]
    assert [g.name for g in lengths] == [f"sweep-L{t}-dv64" for t in groups.LENGTH_CELLS]
    for group in axes:
        assert [arm for arm, _ in group.flash_arms] == ["flash@FA4,kv=4", "flash@FA4,h=2048,kv=4"]
        assert group.together == (("layer_prefill_stateful", *dict(group.flash_arms)), ("layer_prefill",))
        assert not group.linear_arms
        assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)
    assert groups.GROUPS["sweep-reads-L65536-dv64"].cells[-2:] == ("qkv-L65536-dv64-h8", "qkv-L65536-dv64-h32")
    assert groups.GROUPS["sweep-b16-L65536-dv64"].cells[-1] == "qkv-L65536-dv64-h16-s7427"


def test_the_gain_axis_times_fsla_alone_at_each_gain():
    group = groups.GROUPS["sweep-gain-L65536-dv64"]
    assert group.cells == groups.GAIN_CELLS and group.together == (("layer_prefill_stateful",), ("layer_prefill",))
    assert not group.flash_arms


def test_the_decode_group_times_fa4s_own_decode_path_beside_fsla_from_a_populated_state_at_each_prefix():
    group = groups.GROUPS["decode-prefix-L4096-L1048576-dv64"]
    flash = dict(group.flash_arms)
    assert len(flash) == 2 * len(groups.PREFIXES)
    assert all(p["native"] == 1 and p["impl"] == "FA4" and p["kv_heads"] == 4 for p in flash.values())
    assert sorted(p["context"] for p in flash.values()) == sorted(2 * groups.PREFIXES)
    layer_session, op_session, empty_session = group.together
    assert (layer_session[0], op_session[0], empty_session) == ("layer_decode_populated", "decode_step", ("layer_decode",))
    assert all("hidden" in flash[a] for a in layer_session[1:]) and not any("hidden" in flash[a] for a in op_session[1:])
    assert [c for c in group.cells if c.startswith("layer-")] == [
        f"layer-alt-entmax1.5-16x16x16x16-T{t}-q4-h4-g4-dec1-s7430" for t in groups.PREFIXES]


def test_decode_and_continued_prefill_fan_out_over_the_hidden_widths_each_on_its_own_cells():
    assert groups.HIDDENS == (1024, 2048, 4096, 8192)
    seeds = {}
    for hidden in groups.HIDDENS:
        name = "decode-prefix-L4096-L1048576-dv64" + ("" if hidden == 2048 else f"-hid{hidden}")
        decode = groups.GROUPS[name]
        layers = [c for c in decode.cells if c.startswith("layer-")]
        assert [c.rsplit("-", 1)[0] for c in layers] == [
            f"layer-alt-entmax1.5-16x16x16x16-T{t}-q4-h4-g4-dec1" for t in groups.PREFIXES]
        flash = dict(decode.flash_arms)
        assert {p["hidden"] for a, p in flash.items() if "hidden" in p} == {hidden}
        assert all(f",h={hidden}" in a for a, p in flash.items() if "hidden" in p)
        for chunk in (1024, 4096):
            prefill = groups.GROUPS[f"prefill-prefix-c{chunk}-dv64" + ("" if hidden == 2048 else f"-hid{hidden}")]
            seeds.setdefault(hidden, set()).update({layers[0].rsplit("-", 1)[1], prefill.cells[0].rsplit("-", 1)[1]})
        if hidden != 2048:
            #: what no hidden changes (the decode step, attention alone) belongs to the centre's group
            assert [session[0] for session in decode.together] == ["layer_decode_populated", "layer_decode"]
            assert not any("hidden" not in p for p in flash.values())
    assert len({s for each in seeds.values() for s in each}) == 2 * len(groups.HIDDENS), "each cell a seed of its own"


def test_the_continued_prefill_groups_append_each_chunk_to_each_prefix_for_fsla_and_fa4():
    for chunk in (1024, 4096):
        group = groups.GROUPS[f"prefill-prefix-c{chunk}-dv64"]
        flash = dict(group.flash_arms)
        assert not any(p.get("native") for p in flash.values())
        assert group.together[0][0] == "layer_prefill_continued"
        assert sorted({p["context"] for p in flash.values()}) == list(groups.PREFIXES)
        assert [c for c in group.cells if c.startswith("layer-")] == [
            f"layer-alt-entmax1.5-16x16x16x16-T{chunk}-q4-h4-g4-ctx{t}-s7431" for t in groups.PREFIXES]


def test_a_standard_group_traces_nothing_and_its_breakdown_is_a_diagnostic_group_of_its_own():
    standard = [g for g in groups.GROUPS.values() if g.name not in groups.DIAGNOSTICS]
    assert standard and all(g.trace == () for g in standard)
    assert groups.DIAGNOSTICS and all(g.trace == ("cuda",) for g in groups.DIAGNOSTICS.values())
    for name, diag in groups.DIAGNOSTICS.items():
        base = groups.STANDARD[name.removeprefix("diag-")]
        assert (diag.cells, diag.together, diag.flash_arms, diag.linear_arms) == (
            base.cells, base.together, base.flash_arms, base.linear_arms)
        assert base.breakdown and not diag.breakdown and name not in groups.STANDARD
        assert all(len(f"session.{name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in diag.together), name
    assert {g.name for g in standard if g.breakdown} == {n.removeprefix("diag-") for n in groups.DIAGNOSTICS}


def test_a_dense_layer_cell_of_the_sweep_takes_its_alternating_partners_seed():
    pairs = {groups.CENTRE: groups.CENTRE_DENSE}
    names = groups.STATE_CELLS
    pairs.update(zip(names[2::2], names[3::2], strict=True))
    assert len(pairs) == 4
    for alt, dense in pairs.items():
        assert dense.replace("layer-dense-softmax-", "layer-alt-entmax1.5-", 1) == alt
    assert groups.SWEEP_CELLS[-1] == groups.CENTRE_DENSE


def test_a_pair_session_times_four_head_fla_beside_fsla_stateless_prefill_at_dk_equal_to_the_slot_count():
    pairs = [g for g in groups.STANDARD.values() if g.name.startswith("pair-")]
    assert sorted(g.name for g in pairs) == sorted(
        [f"pair-L65536-dv64-N{n}-hid2048" for n in (256, 4096, 1048576)]
        + [f"pair-L65536-dv64-N65536-hid{h}" for h in groups.HIDDENS])
    for group in pairs:
        slots, hidden = (int(part[1:] if part[0] == "N" else part[3:]) for part in group.name.split("-")[-2:])
        assert group.together == (("layer_prefill", f"linear@{slots},h={hidden}"),)
        assert dict(group.linear_arms) == {f"linear@{slots},h={hidden}": {"dk": slots, "hidden": hidden}}
        assert group.states == slots and group.heads == 4 and group.jit and not group.flash_arms
        assert group.cells[-1] == "qkv-L65536-dv64-h4" and all(c.startswith("layer-") for c in group.cells[:-1])
        assert "dk" in group.holds and "slot count" in group.holds
        assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)
    #: the states axis and the sweep's hidden widths are each paired once: every FSLA cell of those groups at a dk FLA holds
    covered = {c for g in pairs for c in g.cells if c.startswith("layer-")}
    assert covered == set(groups.SWEEP_CELLS) | set(groups.STATE_CELLS)


def test_a_group_is_refused_whose_layer_cells_differ_from_its_stated_hidden_heads_and_terms():
    import dataclasses

    import pytest
    from fsla_devtools.cells import central

    registry = central()
    decode = groups.GROUPS["decode-prefix-L4096-L1048576-dv64"]
    groups.check(decode, registry)
    for stated in ((1024, 4, 4), (2048, 8, 4), (2048, 4, 2)):
        with pytest.raises(ValueError, match="states layers"):
            groups.check(dataclasses.replace(decode, layers=(stated,)), registry)
    with pytest.raises(ValueError, match="states no"):
        groups.check(dataclasses.replace(decode, layers=()), registry)
    #: the 1,024-hidden group's arms with the 2,048-hidden cells: the cells' own hidden width is read, not their name
    narrow = groups.GROUPS["decode-prefix-L4096-L1048576-dv64-hid1024"]
    with pytest.raises(ValueError, match="states layers"):
        groups.check(dataclasses.replace(narrow, cells=decode.cells), registry)
    #: eight shared key and value heads move the cells with them: the name derived from them is no cell the registry holds
    with pytest.raises(KeyError):
        groups.check(groups.prefix_decode(groups.PREFIXES, 64, 2048, 8, 16), registry)


def test_a_pair_is_refused_whose_feature_dimension_or_heads_are_not_the_fsla_slot_count_and_write_heads():
    import dataclasses

    import pytest
    from fsla_devtools.cells import central

    registry = central()
    pair = groups.GROUPS["pair-L65536-dv64-N4096-hid2048"]
    groups.check(pair, registry)
    with pytest.raises(ValueError, match="slot count"):
        groups.check(dataclasses.replace(pair, linear_arms=(("linear@256,h=2048", {"dk": 256, "hidden": 2048}),)), registry)
    with pytest.raises(ValueError, match="claims 16 head"):
        groups.check(dataclasses.replace(pair, heads=16, cells=(*pair.cells[:-1], "qkv-L65536-dv64-h16")), registry)
    with pytest.raises(ValueError, match="claims N = 65536"):
        groups.check(dataclasses.replace(pair, states=65536), registry)


def test_a_reused_label_with_other_parameters_is_refused():
    import dataclasses

    import pytest

    base = groups.GROUPS["fa-fill-L65536-dv64-kv4"]
    groups.check_labels(groups.GROUPS.values())
    arm, params = base.flash_arms[0]
    other = dataclasses.replace(base, name="other", flash_arms=((arm, {**params, "kv_heads": 99}),))
    with pytest.raises(ValueError, match="is .* in group"):
        groups.check_labels([base, other])


def test_the_carry_group_times_the_op_the_kernel_over_a_fixed_plan_and_the_planning_launch_each_alone():
    group = groups.GROUPS["carry-alt-k4-256x256-T65536-s6276"]
    assert group.together == (("carry_op",), ("carry",), ("carry_plan",))
    assert "the carry kernel alone over a fixed plan" in group.holds


def test_fa4_compares_all_producers_on_the_same_projected_token():
    first = groups.STANDARD["fa4-producers"]
    repeat = groups.STANDARD["fa4-repeat"]
    assert first.jit and repeat.jit and first.breakdown
    assert first.cells == repeat.cells == ("qkv-L1-dv64-h16",)
    assert first.together == (tuple(dict(first.flash_arms)),)
    assert first.together[0] == tuple(reversed(repeat.together[0]))
    assert {p["producer"] for _, p in first.flash_arms} == {"eager", "packed", "compiled", "compiled_packed"}
    for _, params in first.flash_arms:
        assert (params["hidden"], params["context"], params["kv_heads"], params["native"]) == (2048, 4096, 4, 1)


def test_the_projected_decode_pairs_cover_each_prefix_in_one_session_per_width():
    for hidden in groups.HIDDENS:
        group = groups.STANDARD[f"fa4-pairs-{hidden}"]
        assert group.together == (tuple(dict(group.flash_arms)),)
        assert not group.trace
        assert {p["hidden"] for _, p in group.flash_arms} == {hidden}
        assert {(p["context"], p["producer"]) for _, p in group.flash_arms} == {
            (prefix, mode) for prefix in groups.PREFIXES for mode in ("eager", "compiled_packed")}


def test_populated_layer_decode_uses_the_same_packed_reference_as_the_sweep():
    for hidden in groups.HIDDENS:
        paired = groups.STANDARD[f"decode-paired-{hidden}"]
        sweep = groups.STANDARD[f"fa4-writes-{hidden}"]
        expected = tuple((a, p) for a, p in sweep.flash_arms if p["producer"] == "packed")
        assert not paired.jit and not paired.trace
        assert paired.flash_arms == expected
        assert paired.together == (("layer_decode_populated", *(a for a, _ in expected)),)
        assert len(paired.cells) == len(groups.PREFIXES) + 1
        assert paired.cells[-1] == "qkv-L1-dv64-h16"


def test_decode_precision_and_compile_order_controls():
    for hidden in groups.HIDDENS:
        group = groups.STANDARD[f"fa4-fp64-{hidden}"]
        assert group.jit and not group.trace
        assert all(params["fp64"] for _, params in group.flash_arms)
        assert {(p["producer"], p["context"]) for _, p in group.flash_arms} == {
            (arm, ctx) for ctx in groups.PREFIXES for arm in ("packed", "compiled_packed")}
    base, wide, fixed = (groups.STANDARD[f"fa4-{kind}"] for kind in ("isolate", "wide-first", "static"))
    assert sorted(wide.flash_arms) == sorted(base.flash_arms)
    assert wide.flash_arms[0][1]["hidden"] == 8192
    assert all(g.breakdown for g in (base, wide, fixed))
    assert [{k: v for k, v in params.items() if k != "static"} for _, params in fixed.flash_arms] == [
        params for _, params in base.flash_arms]


def test_fixed_decode_reverses_the_same_pairs_and_uses_the_compiled_entries_beside_fsla():
    for hidden in groups.HIDDENS:
        sweep = groups.STANDARD[f"fa4-fixed-{hidden}"]
        auto = groups.STANDARD[f"fa4-fp64-{hidden}"]
        paired = groups.STANDARD[f"decode-paired-fixed-{hidden}"]
        assert sweep.jit and paired.jit and not sweep.trace and not paired.trace
        order = tuple(a for a, _ in sweep.flash_arms)
        assert sweep.together == (order, order[::-1])
        fixed = []
        for (a, p), (old, control) in zip(sweep.flash_arms, auto.flash_arms, strict=True):
            if p["producer"] == "compiled_packed":
                assert a != old and p == {**control, "static": 1}
                fixed.append((a, p))
            else:
                assert (a, p) == (old, control)
        assert len(fixed) == len(groups.PREFIXES)
        assert paired.flash_arms == tuple(fixed)
        assert paired.together == (("layer_decode_populated", *(a for a, _ in fixed)),)
        assert paired.cells == groups.STANDARD[f"decode-paired-{hidden}"].cells
