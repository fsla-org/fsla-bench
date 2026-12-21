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
    assert group.trace == ("cuda",)


def test_the_dense_linear_group_halves_the_feature_dimension_from_the_state_count_to_the_value_width():
    group = groups.GROUPS["fla-L65536-dv64"]
    op = [params for _, params in group.linear_arms if "hidden" not in params]
    dks = [params["dk"] for params in op]
    assert dks[0] == 65536 and dks[-1] == 64 and all(a == 2 * b for a, b in zip(dks, dks[1:], strict=False))
    assert group.together == (tuple(arm for arm, params in group.linear_arms if "hidden" not in params),
                              tuple(arm for arm, params in group.linear_arms if "hidden" in params))
    assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)
    assert group.trace == ("cuda",)
    assert group.jit and not groups.GROUPS["fa-fill-L65536-dv64-kv4"].jit


def test_the_dense_linear_group_times_each_feature_dimension_at_the_op_and_at_the_layer():
    group = groups.GROUPS["fla-L65536-dv64"]
    arms = dict(group.linear_arms)
    dks = [params["dk"] for params in arms.values() if "hidden" not in params]
    assert len(arms) == 2 * len(dks)
    for dk in dks:
        assert arms[f"linear@dk={dk}"] == {"dk": dk}
        assert arms[f"linear@{dk},h=256"] == {"dk": dk, "hidden": 256}


def test_the_matched_sweep_times_fsla_fa4_with_shared_keys_and_values_and_fla_at_each_hidden_size():
    group = groups.GROUPS["sweep-L65536-dv64"]
    hiddens = (1024, 2048, 4096, 8192)
    assert group.cells[-3:] == ("qkv-L65536-dv64-h4", "qkv-L65536-dv64-h16", "qkv-L65536-dv64-h64")
    assert len(group.cells) == len(groups.SWEEP_CELLS) + 3
    assert dict(group.flash_arms) == {f"flash@FA4,h={h},kv=4": {"impl": "FA4", "hidden": h, "kv_heads": 4} for h in hiddens}
    assert group.together[0] == ("layer_prefill", *dict(group.flash_arms))
    assert [{params["hidden"] for arm, params in group.linear_arms if arm in arms} for arms in group.together[1:]] == [
        {h} for h in hiddens]
    assert all(len(f"session.{group.name}.{'+'.join(arms)}.program.sh.repo_mapping") <= 255 for arms in group.together)
