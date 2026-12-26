"""Optional RecBole worker. Run isolated from the website, with training files only."""

from pathlib import Path
import math, hashlib, inspect, random
import numpy as np
import torch
from recbole.config import Config
from recbole.data import create_dataset
from recbole.data.utils import create_samplers, get_dataloader, KGSampler
from recbole.data.interaction import Interaction
from recbole.utils import get_trainer, init_seed
from importlib.metadata import version
from boot import need, sha

GENERAL = {"NeuMF", "RecVAE", "DiffRec", "NGCF"}
SEQUENCE = {"Caser", "BERT4Rec", "NARM", "RepeatNet", "SR-GNN", "SASRec"}
KNOWLEDGE = {"KGCN", "KGAT", "CKE", "RippleNet"}
AVAILABLE = GENERAL | SEQUENCE | KNOWLEDGE | {"DCN-V2"}
ALIASES = {"SR-GNN": "SRGNN", "DCN-V2": "DCNV2"}


class Worker:
    def __init__(self, root, method, seed, batch, params, gpu=False):
        need(version("recbole") == "1.2.1" and method in AVAILABLE, "ENGINE_VERSION")
        need(not gpu or torch.cuda.is_available(), "NO_CUDA")
        root = Path(root).resolve()
        need(
            not set(params)
            - set(
                "embedding_size learning_rate hidden_size n_layers n_heads inner_size hidden_dimension latent_dimension MAX_ITEM_LIST_LENGTH steps dims_dnn dropout_prob mf_embedding_size mlp_embedding_size mlp_hidden_size layer_size n_hop n_memory cross_layer_num structure mixed".split()
            ),
            "UNREGISTERED_PARAMETER",
        )
        need(
            {x.name for x in (root / "train").iterdir()}
            == (
                {"train.inter", "train.kg", "train.link"}
                if method in KNOWLEDGE
                else {"train.inter"}
            ),
            "TRAIN_FILES",
        )
        need(
            not (root / "train").is_symlink()
            and all(
                p.is_file() and not p.is_symlink() for p in (root / "train").iterdir()
            ),
            "UNSAFE_TRAIN",
        )
        self.method = method
        init_seed(seed, True)
        self.n = ALIASES.get(method, method)
        args = dict(
            data_path=str(root),
            checkpoint_dir=str(root / "ckpt"),
            device="cpu",
            use_gpu=gpu,
            seed=seed,
            show_progress=False,
            worker=0,
            train_batch_size=batch,
            load_col=None,
            save_dataset=False,
            save_dataloaders=False,
            eval_args=dict(
                split=dict(RS=[1.0, 0.0, 0.0]),
                order="TO" if method in SEQUENCE else "RO",
                group_by=None,
                mode="full",
            ),
        )
        if method in SEQUENCE or method in {"RecVAE", "DiffRec", "DCN-V2"}:
            args["train_neg_sample_args"] = None
        if method == "DCN-V2":
            args.update(
                metrics=["LogLoss"],
                valid_metric="LogLoss",
                eval_args=dict(
                    split=dict(RS=[1.0, 0.0, 0.0]),
                    group_by=None,
                    order="RO",
                    mode="labeled",
                ),
            )
        if method in KNOWLEDGE:
            args["load_col"] = {
                "inter": ["user_id", "item_id"],
                "kg": ["head_id", "relation_id", "tail_id"],
                "link": ["item_id", "entity_id"],
            }
        args.update(params)
        c = Config(model=self.n, dataset="train", config_dict=args)
        ds = create_dataset(c)
        self.c = c
        split = ds.build()
        train = split[0]
        need(len(train) > 0 and not any(map(len, split[1:])), "TRAIN_SPLIT")
        sampler = create_samplers(c, ds, split)[0]
        extras = []
        if method in KNOWLEDGE:
            neg = c["train_neg_sample_args"]
            extras = [KGSampler(ds, neg["distribution"], neg["alpha"])]
        self.loader = get_dataloader(c, "train")(
            c, train, sampler, *extras, shuffle=True
        )
        self.data = train
        self.model = (
            make_kgat(c, train) if method == "KGAT" else c.model_class(c, train)
        ).to(c["device"])
        self.trainer = get_trainer(c["MODEL_TYPE"], self.n)(c, self.model)
        self.epochs = 0
        self.source = sha(Path(inspect.getfile(c.model_class)))
        import json

        self.dirty = False
        self.identity = hashlib.sha256(
            json.dumps(
                [
                    method,
                    seed,
                    batch,
                    params,
                    gpu,
                    self.source,
                    sha(Path(__file__)),
                    [
                        version(n)
                        for n in ("recbole", "torch", "numpy", "scipy", "pandas")
                    ],
                    [(p.name, sha(p)) for p in sorted((root / "train").iterdir())],
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def epoch(self, stop):
        if stop():
            raise InterruptedError
        need(not self.dirty, "RELOAD_EPOCH")
        self.dirty = True
        loader = self.loader

        class Interruptible:
            def __getattr__(self, name):
                return getattr(loader, name)

            def __len__(self):
                return len(loader)

            def __iter__(self):
                for batch in loader:
                    if stop():
                        raise InterruptedError
                    yield batch

        loss = self.trainer._train_epoch(Interruptible(), self.epochs)
        if stop():
            raise InterruptedError
        need(
            np.isfinite(loss).all()
            and all(torch.isfinite(p).all() for p in self.model.parameters()),
            "TRAIN_NAN",
        )
        self.dirty = False
        self.epochs += 1
        return np.asarray(loss).tolist()

    @torch.no_grad()
    def scores(self, batch):
        need(self.epochs > 0 and not self.dirty, "NOT_TRAINED")
        self.model.eval()
        b = batch.to(self.c["device"])
        if self.method == "DCN-V2":
            need("label" not in b, "LABEL_EXPOSED")
            out = self.model.predict(b)
        elif self.method == "NeuMF":
            count = self.data.item_num
            out = torch.cat(
                [
                    self.model.predict(
                        Interaction(
                            {
                                "user_id": b["user_id"].repeat_interleave(len(ii)),
                                "item_id": ii.repeat(len(b)),
                            }
                        )
                    ).reshape(len(b), -1)
                    for ii in torch.arange(1, count, device=self.c["device"]).split(512)
                ],
                1,
            )
        else:
            out = self.model.full_sort_predict(b).reshape(len(b), self.data.item_num)[
                :, 1:
            ]
        need(torch.isfinite(out).all(), "INVALID_OUTPUT")
        return out.cpu().numpy()

    def loaders(self):
        if self.method in KNOWLEDGE:
            return [self.loader.general_dataloader, self.loader.kg_dataloader]
        return [self.loader]

    def optimizers(self):
        if self.method == "RecVAE":
            return [self.trainer.optimizer_encoder, self.trainer.optimizer_decoder]
        return [self.trainer.optimizer]

    def save(self, path):
        from heldout import checkpoint

        need(self.epochs > 0 and not self.dirty, "PARTIAL_EPOCH")
        n = np.random.get_state()
        other = {
            k: getattr(self.model, k)
            for k in ("Lt_count", "Lt_history", "A_in")
            if hasattr(self.model, k)
        }
        checkpoint(
            path,
            dict(
                key=self.identity,
                model=self.model.state_dict(),
                extra=other,
                epochs=self.epochs,
                opt=[o.state_dict() for o in self.optimizers()],
                rng=random.getstate(),
                numpy=(n[0], n[1].tolist(), *n[2:]),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if self.c["use_gpu"] else [],
                iterator=[l.generator.get_state() for l in self.loaders()],
            ),
        )

    def restore(self, path):
        import io

        need(self.epochs == 0 and not self.dirty, "RESTORE_FRESH")
        raw = Path(path).read_bytes()
        need(hashlib.sha256(raw[32:]).digest() == raw[:32], "CHECKPOINT_HASH")
        d = torch.load(io.BytesIO(raw[32:]), map_location="cpu", weights_only=True)
        need(d["key"] == self.identity and d["epochs"] > 0, "RUN_CHANGED")
        self.model.load_state_dict(d["model"])
        for k, v in d["extra"].items():
            need(k in ("Lt_count", "Lt_history", "A_in"), "UNKNOWN_STATE")
            setattr(self.model, k, v.to(self.c["device"]))
        for opt, st in zip(self.optimizers(), d["opt"], strict=True):
            opt.load_state_dict(st)
        for loader, st in zip(self.loaders(), d["iterator"], strict=True):
            loader.generator.set_state(st)
        n = d["numpy"]
        np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), *n[2:]))
        random.setstate(d["rng"])
        torch.set_rng_state(d["torch"])
        if d["cuda"]:
            torch.cuda.set_rng_state_all(d["cuda"])
        self.epochs = d["epochs"]

    def fit_until(self, epochs, checkpoint_path, stop):
        path = Path(checkpoint_path)
        if path.exists():
            self.restore(path)
        need(self.epochs <= epochs and epochs > 0, "EPOCH_RANGE")
        while self.epochs < epochs:
            self.epoch(stop)
            self.save(path)

    def close(self):
        self.trainer.tensorboard.close()


def make_kgat(c, data):
    # Replace only the optional graph container. Derive attention from the same COO triples.
    from recbole.model.knowledge_aware_recommender.kgat import KGAT

    class CooView:
        def __getattr__(self, key):
            return getattr(data, key)

        def ckg_graph(self, form, value_field):
            return data.ckg_graph(form="coo", value_field=value_field)

    class CooKGAT(KGAT):
        def init_graph(self):
            ids = self.all_rs > 0
            h, r, t = self.all_hs[ids], self.all_rs[ids], self.all_ts[ids]
            _, ix, count = torch.unique(
                h * self.n_relations + r, return_inverse=True, return_counts=True
            )
            return torch.sparse_coo_tensor(
                torch.stack([h, t]),
                count[ix].float().reciprocal(),
                self.matrix_size,
                device=self.device,
            ).coalesce()

    return CooKGAT(c, CooView())
