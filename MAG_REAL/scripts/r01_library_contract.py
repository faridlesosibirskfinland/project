"""Explicit R01 RecBole requests and source bindings; importable without Torch.

No values here register scientific hyperparameters. Callers must provide every
model, optimizer and sampler parameter. Remaining library constants are declared
as pinned RecBole source/configuration policy and are included in every request.
"""
from contextlib import contextmanager
import copy
from enum import Enum
import hashlib
from importlib.metadata import distribution, version
import json
import math
from pathlib import Path

METHODS = frozenset(("NeuMF", "RecVAE", "DiffRec", "NGCF"))
COMMON = frozenset(("learner", "learning_rate", "weight_decay", "clip_grad_norm",
                    "enable_amp", "enable_scaler", "train_neg_sample_args", "shuffle"))
MODEL_PARAMETERS = {
    "NeuMF": frozenset(("mf_embedding_size", "mlp_embedding_size", "mlp_hidden_size",
        "dropout_prob", "mf_train", "mlp_train", "use_pretrain",
        "mf_pretrain_path", "mlp_pretrain_path")),
    "RecVAE": frozenset(("hidden_dimension", "latent_dimension", "dropout_prob",
        "beta", "gamma", "mixture_weights", "n_enc_epochs", "n_dec_epochs")),
    "DiffRec": frozenset(("noise_schedule", "noise_scale", "noise_min", "noise_max",
        "sampling_noise", "sampling_steps", "reweight", "mean_type", "steps",
        "history_num_per_term", "beta_fixed", "dims_dnn", "embedding_size",
        "norm", "mlp_act_func", "time-aware", "w_max", "w_min")),
    "NGCF": frozenset(("embedding_size", "hidden_size_list", "node_dropout",
                        "message_dropout", "reg_weight")),
}
DEPENDENCIES = ("recbole", "torch", "numpy", "scipy", "pandas", "PyYAML",
                "scikit-learn", "tensorboard", "tqdm", "colorlog", "colorama", "texttable")


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def _number(value, minimum=0, strict=False):
    return (type(value) in (int, float) and math.isfinite(value)
            and (value > minimum if strict else value >= minimum))


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _sizes(value):
    return type(value) is list and bool(value) and all(_integer(v) for v in value)


def validate_parameters(method, params):
    need(method in METHODS, "R01_LIBRARY_METHOD")
    need(type(params) is dict and set(params) == COMMON | MODEL_PARAMETERS[method],
         "R01_EXPLICIT_LIBRARY_INNER_PARAMETERS:" + method)
    try:
        json.dumps(params, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise RuntimeError("R01_LIBRARY_PARAMETERS") from error
    need(params["learner"] in {"adam", "sgd", "adagrad", "rmsprop"}
         and _number(params["learning_rate"], strict=True)
         and _number(params["weight_decay"]), "R01_LIBRARY_OPTIMIZER")
    need(all(type(params[key]) is bool for key in ("enable_amp", "enable_scaler", "shuffle")),
         "R01_LIBRARY_PARAMETERS")
    clip = params["clip_grad_norm"]
    need(clip is None or (type(clip) is dict and set(clip) == {"max_norm", "norm_type"}
         and all(_number(v, strict=True) for v in clip.values())), "R01_LIBRARY_CLIP")
    negative = params["train_neg_sample_args"]
    if method in {"RecVAE", "DiffRec"}:
        need(negative is None, "R01_LIBRARY_LISTWISE_NEGATIVES")
        need(params["shuffle"] is True, "R01_LIBRARY_LISTWISE_SHUFFLE_REQUIRED")
    else:
        need(type(negative) is dict and set(negative) ==
             {"distribution", "sample_num", "alpha", "dynamic", "candidate_num"},
             "R01_LIBRARY_NEGATIVE_PARAMETERS")
        need(negative["distribution"] in {"uniform", "popularity"}
             and _integer(negative["sample_num"]) and _number(negative["alpha"])
             and type(negative["dynamic"]) is bool and _integer(negative["candidate_num"], 0)
             and (not negative["dynamic"] or negative["candidate_num"] > 0),
             "R01_LIBRARY_NEGATIVE_PARAMETERS")
    if method == "NeuMF":
        need(_integer(params["mf_embedding_size"]) and _integer(params["mlp_embedding_size"])
             and _sizes(params["mlp_hidden_size"]) and _number(params["dropout_prob"])
             and params["dropout_prob"] < 1, "R01_LIBRARY_PARAMETERS")
        need(params["mf_train"] is True and params["mlp_train"] is True,
             "R01_NEUMF_BOTH_BRANCHES_REQUIRED")
        need(params["use_pretrain"] is False and params["mf_pretrain_path"] is None
             and params["mlp_pretrain_path"] is None, "R01_EXTERNAL_PRETRAIN_NOT_REGISTERED")
    elif method == "RecVAE":
        need(all(_integer(params[k]) for k in
                 ("hidden_dimension", "latent_dimension", "n_enc_epochs", "n_dec_epochs"))
             and _number(params["dropout_prob"]) and params["dropout_prob"] < 1
             and _number(params["beta"]) and _number(params["gamma"]), "R01_LIBRARY_PARAMETERS")
        weights = params["mixture_weights"]
        need(type(weights) is list and len(weights) == 3
             and all(_number(v, strict=True) for v in weights)
             and math.isclose(sum(weights), 1.0, rel_tol=0, abs_tol=1e-12),
             "R01_RECVAE_MIXTURE")
    elif method == "DiffRec":
        need(all(type(params[k]) is bool for k in
                 ("sampling_noise", "reweight", "beta_fixed", "norm", "time-aware")),
             "R01_LIBRARY_PARAMETERS")
        need(params["time-aware"] is False, "R01_TIME_AWARE_REQUIRES_TIMESTAMP_CONTRACT")
        need(params["noise_schedule"] in {"linear", "linear-var", "cosine", "binomial"}
             and params["mean_type"] in {"x0", "eps"}
             and params["mlp_act_func"] in {"tanh", "sigmoid", "relu", "leakyrelu"}
             and _sizes(params["dims_dnn"]), "R01_LIBRARY_PARAMETERS")
        need(all(_integer(params[k]) for k in ("steps", "history_num_per_term", "embedding_size"))
             and _integer(params["sampling_steps"], 0)
             and params["sampling_steps"] <= params["steps"], "R01_LIBRARY_PARAMETERS")
        need(all(_number(params[k]) for k in ("noise_scale", "noise_min", "noise_max", "w_min", "w_max"))
             and params["noise_min"] <= params["noise_max"] and params["w_min"] <= params["w_max"],
             "R01_LIBRARY_PARAMETERS")
        # Reject combinations that the pinned implementation cannot execute.
        # Do not silently substitute different diffusion or embedding settings.
        need(params["embedding_size"] >= 2
             and (params["noise_scale"] == 0 or params["steps"] >= 2)
             and (params["noise_scale"] != 0 or params["sampling_steps"] == 0),
             "R01_DIFFREC_NATIVE_CONFIGURATION")
    else:
        need(_integer(params["embedding_size"]) and _sizes(params["hidden_size_list"])
             and _number(params["reg_weight"])
             and all(_number(params[k]) and params[k] < 1 for k in ("node_dropout", "message_dropout")),
             "R01_LIBRARY_PARAMETERS")


def policy():
    """Existing R01 train-only protocol, represented explicitly for signatures."""
    return dict(schema=1, catalog="all supplied item IDs; native model scores",
        train="binary positive interactions only; no synthetic interactions",
        user_rows="positive-trained users only; RecBole retains its native padding ID",
        source="RecBole 1.2.1 entire Python/YAML tree",
        command_line="disabled for the isolated R01 Config",
        scipy_ngcf="same binary symmetric A; D=(degree+1e-7)^-0.5; D*A*D",
        numpy_compat="temporary NumPy scalar aliases, restored when Worker closes",
        stochastic_scores="canonical user order from final-training RNG; skipped rows replayed",
        model_defaults="non-overridden library constants pinned by source tree and effective Config",
        evaluation="not called by this worker; external registered R01 evaluator")


def release_binding():
    """Read package sources before a completed prediction cache can be returned."""
    package = distribution("recbole")
    need(package.version == "1.2.1", "ENGINE_VERSION")
    root = Path(package.locate_file("recbole")).resolve()
    need(root.is_dir(), "R01_LIBRARY_PACKAGE")
    sources = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".yaml", ".yml"}:
            continue
        need(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root),
             "R01_LIBRARY_SOURCE")
        sources.append([path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()])
    names = {path for path, _ in sources}
    need({"config/configurator.py", "trainer/trainer.py", "data/dataset/dataset.py",
          "sampler/sampler.py", "model/loss.py", "properties/overall.yaml"} <= names,
         "R01_LIBRARY_SOURCE_INCOMPLETE")
    return dict(packages={name: version(name) for name in DEPENDENCIES}, sources=sources)


def request_binding(method, *, seed, epochs, batch, params, gpu=False):
    validate_parameters(method, params)
    need(_integer(seed, 0) and seed < 2**32 and _integer(epochs)
         and _integer(batch) and type(gpu) is bool, "R01_LIBRARY_REQUEST")
    project_sources = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                       for name in ("library_engine.py", "library_catalog.py",
                                    "r01_library_contract.py", "heldout.py")}
    return dict(method=method, seed=seed, epochs=epochs, batch=batch, gpu=gpu,
                params=copy.deepcopy(params), policy=policy(), release=release_binding(),
                project_sources=project_sources)


def effective_configuration(config, args, params, root):
    """Serialize the actual merged Config and where each setting came from."""
    root = str(Path(root).resolve())

    def plain(value):
        if isinstance(value, Enum):
            return {"enum": type(value).__module__ + "." + type(value).__qualname__, "value": plain(value.value)}
        if type(value) is dict:
            return {str(k): plain(v) for k, v in sorted(value.items())}
        if type(value) in (list, tuple):
            return [plain(v) for v in value]
        if isinstance(value, Path):
            return plain(str(value))
        if type(value) is str:
            return "<TRAIN_ROOT>" + value[len(root):] if value == root or value.startswith(root + "/") or value.startswith(root + "\\") else value
        if value is None or type(value) in (bool, int):
            return value
        if type(value) is float:
            need(math.isfinite(value), "R01_EFFECTIVE_CONFIGURATION")
            return value
        if type(value).__module__ == "torch" and type(value).__name__ == "device":
            return {"torch_device": str(value)}
        raise RuntimeError("R01_EFFECTIVE_CONFIGURATION_TYPE:" + type(value).__name__)

    values = plain(config.final_config_dict)
    conditional = {}
    if config["model"] == "RecVAE":
        conditional["beta"] = "inactive while gamma is nonzero" if params["gamma"] else "active"
    if config["model"] == "DiffRec":
        conditional["sampling_steps"] = ("no initial forward noise" if params["sampling_steps"]==0
            else "noise the input to the requested step") + "; reverse steps=" + str(params["steps"])
        conditional.update(w_min="inactive for time-aware=False", w_max="inactive for time-aware=False",
            noise_min="inactive for cosine/binomial schedule" if params["noise_schedule"] in {"cosine", "binomial"} else "active",
            noise_max="inactive for cosine/binomial schedule" if params["noise_schedule"] in {"cosine", "binomial"} else "active",
            reweight="native model forces False at noise_scale=0" if params["noise_scale"] == 0 else "active")
    return dict(values=values, conditional_parameters=conditional,
        origins={key: ("explicit scientific parameter" if key in params
        else "explicit engine request/policy" if key in args else "pinned RecBole configuration/source")
        for key in values})


@contextmanager
def numpy_compatibility(np):
    """Use the same scalar aliases as RecBole without leaving global mutations."""
    aliases = dict(bool=np.bool_, int=np.int_, float=np.float64, complex=np.complex128,
                   object=np.object_, str=np.str_, long=np.int_, unicode=np.str_)
    previous = {name: (name in np.__dict__, np.__dict__.get(name)) for name in aliases}
    try:
        for name, value in aliases.items():
            setattr(np, name, value)
        yield
    finally:
        for name, (existed, value) in previous.items():
            if existed:
                setattr(np, name, value)
            else:
                delattr(np, name)
