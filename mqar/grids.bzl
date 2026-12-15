"""THE MQAR GRIDS AS TARGETS, declared from their manifests (`@mqar_cells//:cells.bzl`, `fsla_bench/mqar/cells.py`).

For each grid (a spec, or the seed confirmation; `<grid>` is `<name>.<config>`, `<name>` the macro's) and each architecture its
`graph.archs` names -- the first the unsuffixed targets', each other's `<config>.<arch>` -- and each cell (its run_id):

    <grid>-<run_id>.c<k>   chunk k of the cell's K, a device action routed by its needs ([arch], with gpu_exclusive
                           where the spec asks) with its timeout (the manifest's, from the chunk's expected length),
                           chunk k-1 its input; `cpu` is Bazel's host platform, no device
    <grid>-<run_id>        the cell's row, from its last chunk
and for the grid and each of its tiers:
    <grid>[.<tier>]        `bazel build` trains what is not cached and stores every row at its own label (results_store,
                           through the store step)
    <grid>[.<tier>].rows   the rows alone (`bazel build`)
    <grid>.best            each cell's last state, its best.pt the best-by-validation model

Every target is manual: a grid is trained on purpose, never by a pattern.
"""

load("@bench_env//:flags.bzl", "VENV")
load("@fsla_devtools//bazel:defs.bzl", "committed_file", "device_routing", "results_store")
load("@mqar_cells//:cells.bzl", "GRIDS")
load("//bazel:defs.bzl", "mqar_chunk", "mqar_host_chunk", "mqar_manifest", "mqar_row")

#: the architecture of a grid with no device: its chunks run on Bazel's host platform
CPU = "cpu"

#: what an MQAR cell's chunk and row read of the tree: the bench's package and its specs, and the candidate fsla bundle's tree
_CELL = {"sources": [Label("//:mqar_package")], "fsla": Label("@candidate//:tree"), "venv": VENV}

def _grid(name, manifest, arch, workspace, visibility):
    graph = manifest["graph"]
    needs = [] if arch == CPU else [arch] + (["gpu_exclusive"] if graph["exclusive"] else [])
    rows, lasts = {}, []
    for run_id, cell in sorted(manifest["cells"].items()):
        common = {"config": manifest["spec"], "run_id": run_id, "tier": cell["tier"], "base": cell.get("base", ""),
                  "seed": cell.get("seed", 0), "tags": ["manual"]}
        before = None
        for k in range(1, cell["chunks"] + 1):
            chunk = "%s-%s.c%d" % (name, run_id, k)
            kwargs = dict(chunk = k, of = cell["chunks"], per = cell["chunk_epochs"], before = before,
                          timeout_s = cell["timeout_s"], **common)
            if needs:
                #: a device action routed by its needs, its stated timeout a minute past its own watchdog's
                mqar_chunk(name = chunk, **(device_routing(chunk, needs, cell["timeout_s"] + 60) | _CELL | kwargs))
            else:
                mqar_host_chunk(name = chunk, **(_CELL | kwargs))
            before = ":" + chunk
        mqar_row(name = "%s-%s" % (name, run_id), **(_CELL | dict(last = before, **common)))
        rows[run_id] = ":%s-%s" % (name, run_id)
        lasts.append(before)
    groups = {name: sorted(rows.values())}
    for tier, ids in manifest["tiers"].items():
        groups["%s.%s" % (name, tier)] = [rows[i] for i in ids if i in rows]
    for group, members in sorted(groups.items()):
        if not members:
            continue  #: a tier the manifest refused declares no cell, so no store
        #: the root package's hermetic check reads a grid's rows (its store target is compatible only where a store is)
        native.filegroup(name = group + ".rows", srcs = members, tags = ["manual"], visibility = visibility)
        results_store(name = group, src = ":%s.rows" % group, inputs = [Label("//:mqar_package"), Label("@candidate//:tree")],
                      tags = ["manual"], visibility = visibility, workspace = workspace, venv = VENV,
                      python = Label("@bench_env//:python"))
    native.filegroup(name = name + ".best", srcs = lasts, tags = ["manual"], visibility = visibility)

def _grids_impl(name, visibility, workspace):
    for config, manifest in sorted(GRIDS.items()):
        for i, arch in enumerate(manifest["graph"]["archs"]):
            _grid("%s.%s" % (name, config) if i == 0 else "%s.%s.%s" % (name, config, arch), manifest, arch, workspace,
                  visibility)

grids = macro(
    doc = "Every grid's targets, at each architecture its manifest names: `<name>.<config>` and its cells, tiers, rows and best.",
    implementation = _grids_impl,
    attrs = {"workspace": attr.string(mandatory = True, configurable = False, doc = "the repository's module name")},
)

def _manifests_impl(name, visibility):
    for config in sorted(GRIDS):
        if GRIDS[config]["spec"] != config:
            continue  #: a seed confirmation's manifest holds the winners the store held when it was written, not a spec's expansion
        mqar_manifest(name = "%s.%s" % (name, config), config = config, visibility = visibility, **_CELL)
        committed_file(
            name = "%s.%s.committed" % (name, config),
            committed = Label("//fsla_bench/mqar/experiments:%s.cells.json" % config),
            generated = ":%s.%s" % (name, config),
            python = Label("@bench_env//:python"),
            visibility = visibility,
        )

manifests = macro(
    doc = "Every spec's manifest `<name>.<config>` (its expansion over the candidate's arms, a build output) and its committed " +
          "file's check `<name>.<config>.committed`, whose `_update` writes the committed manifest.",
    implementation = _manifests_impl,
)
