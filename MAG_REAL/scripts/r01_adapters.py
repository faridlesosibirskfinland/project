"""Static registry of explicit R01 catalog adapters; no release approval.

Optional tensor libraries are loaded by a selected model only. The site and
the non-neural adapters must remain importable without installing Torch.
Scientific parameter values are supplied by the registered block, never here.
"""
from importlib import import_module
from pathlib import PurePosixPath

from boot import need


_GROUPS = (
    ("r01_native_adapters", frozenset(("Random", "SLIM"))),
    ("r01_graph_adapters", frozenset(("P3α", "RP3β", "AsymKNN", "ItemKNN-BM25"))),
    ("r01_cluster_adapters", frozenset(("KMeans-Pop", "KMeans-UserKNN"))),
    ("r01_temporal_adapters", frozenset(("RecentPop",))),
    ("r01_neural_adapters", frozenset(("MultiDAE", "MultiVAE", "LightGCN"))),
    ("r01_two_tower", frozenset(("Two-Tower",))),
    ("r01_sgl", frozenset(("SGL",))),
    ("r01_irgan", frozenset(("IRGAN",))),
)
_MODULES = {method: name for name, methods in _GROUPS for method in methods}
METHODS = frozenset(_MODULES)
need(sum(len(methods) for _, methods in _GROUPS) == len(METHODS), "R01_DUPLICATE_ADAPTER")


def _module(method):
    need(method in METHODS, "R01_CATALOG_ADAPTER")
    name = _MODULES[method]
    module = import_module(name)
    expected = next(methods for group, methods in _GROUPS if group == name)
    need(module.METHODS == expected and set(module.PARAMETERS) == set(expected),
         "R01_ADAPTER_REGISTRY_CHANGED")
    return module


def validate_parameters(method, params):
    _module(method).validate_parameters(method, params)


def dependencies(method):
    packages = getattr(_module(method), "DEPENDENCIES", ("numpy", "scipy"))
    need(type(packages) is tuple and packages and all(type(p) is str and p for p in packages)
         and len(set(packages)) == len(packages), "R01_ADAPTER_DEPENDENCIES")
    return packages


def source_files(method):
    name = _MODULES.get(method)
    module = _module(method)
    files = getattr(module, "SOURCE_FILES", (name + ".py",))
    need(type(files) is tuple and name + ".py" in files
         and all(type(path) is str and path.endswith(".py")
                 and PurePosixPath(path).name == path and "\\" not in path for path in files),
         "R01_ADAPTER_SOURCE_FILES")
    return tuple(sorted(set(files) | {"r01_adapters.py"}))


def all_source_files():
    return tuple(sorted({path for method in METHODS for path in source_files(method)}))


def fit(method, matrix, *, seed, stop, context=None, **params):
    module = _module(method)
    module.validate_parameters(method, params)
    if method == "RecentPop":
        need(type(context) is dict and set(context) == {"events", "users", "items", "cut"},
             "R01_TEMPORAL_CONTEXT")
        return module.fit(method, matrix, seed=seed, stop=stop, **context, **params)
    return module.fit(method, matrix, seed=seed, stop=stop, **params)
