"""Collect adapter doctests only when their benchmark runtime is installed."""

from importlib.util import find_spec

collect_ignore = [
    filename
    for filename, packages in {
        "strands_common.py": ("strands",),
        "bfcl_eval.py": ("strands",),
        "bfcl_strands.py": ("strands",),
        "browsecomp_strands.py": ("strands",),
        "harbor_strands.py": ("strands", "harbor"),
        "tau2_strands.py": ("strands", "tau2"),
    }.items()
    if any(find_spec(package) is None for package in packages)
]
