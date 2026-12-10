"""THE STORED LABELS FILE (`session_labels_file`): the labels a package's sessions and memory passes are stored at, as one JSON
file a test holds to the store's form."""

def _impl(ctx):
    out = ctx.actions.declare_file(ctx.label.name + ".json")
    ctx.actions.write(out, json.encode(ctx.attr.labels) + "\n")
    return [DefaultInfo(files = depset([out]))]

session_labels_file = rule(
    implementation = _impl,
    attrs = {"labels": attr.string_list(mandatory = True, doc = "each label, `@<workspace>//<package>:<name>`")},
    doc = "A JSON list of the labels, written as a build output.",
)
