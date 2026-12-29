"""Generate reviewable proposals, never a registration or release anchor."""

from copy import deepcopy
import json
from study_inventory import ROOT, SCIENCE, CODE, read, compile_plan, digest
from r01_block import R01Block, SUPPORTED_METHODS
from ctr_study import CTRStudy, PARAMETERS

MEMORY = 8 * 1024**3
SEEDS = [17, 29, 43, 61, 89]


def grids():
    memory = dict(max_bytes=MEMORY)
    core = dict(**memory, k=50, rank=64, alpha=40.0, reg=0.1, steps=30, lr=0.01)
    graph = dict(**memory, block_items=256)
    cluster = dict(**memory, clusters=100, n_init=5, steps=100, tolerance=1.0e-4)
    adam = dict(
        **memory,
        device="cpu",
        threads=1,
        dtype="float32",
        epochs=50,
        batch_size=256,
        optimizer="adam",
        learning_rate=0.001,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1.0e-8,
        l2=1.0e-5,
        catalog_policy="all_input_columns",
    )
    dae = dict(**adam, input_dropout=0.5, weight_init="xavier_uniform", bias_std=0.001)
    bpr = dict(
        **adam,
        sampling="uniform_user_positive",
        negative_sampling="uniform_unobserved",
        loss="bpr",
        samples_per_epoch=1000000,
    )
    light = dict(**bpr, layers=3, rank=64, layer_weights=[0.25] * 4)
    result = {}

    def pair(method, base, field, alternate):
        result[method] = {"primary": base, "second": dict(base, **{field: alternate})}

    result["Random"] = {"fixed": {}}
    result["MostPopular"] = {"fixed": core}
    for m in ("ItemKNN", "UserKNN"):
        pair(m, core, "k", 100)
    for m in ("iALS", "BPR-MF", "PureSVD"):
        pair(m, core, "rank", 128)
    pair("EASE", dict(core, reg=100.0), "reg", 500.0)
    pair("SLIM", dict(**memory, l1=0.01, l2=0.1, max_iter=500, tolerance=1.0e-5), "l1", 0.1)
    pair("P3α", dict(**graph, alpha=1.0), "alpha", 0.7)
    pair("RP3β", dict(**graph, alpha=1.0, beta=0.5), "beta", 0.8)
    pair("ItemKNN-BM25", dict(**graph, k=50, k1=1.2, b=0.75), "k", 100)
    pair("AsymKNN", dict(**graph, k=50, alpha=0.3), "alpha", 0.7)
    pair("KMeans-Pop", cluster, "clusters", 200)
    pair("KMeans-UserKNN", dict(**cluster, k=50), "clusters", 200)
    pair(
        "RecentPop",
        dict(**memory, quantile=0.8, timestamp_rule="latest_contact", quantile_rule="linear"),
        "quantile",
        0.95,
    )
    pair(
        "MultiDAE", dict(**dae, loss="multinomial_nll", hidden_dims=[600, 200, 600]), "learning_rate", 0.0005
    )
    pair(
        "MultiVAE",
        dict(
            **dae,
            loss="negative_elbo",
            encoder_dims=[600, 200],
            decoder_dims=[600],
            kl_warmup_updates=200000,
            kl_max_weight=0.2,
        ),
        "learning_rate",
        0.0005,
    )
    pair("LightGCN", dict(**light, graph_augmentation="none", embedding_std=0.1), "learning_rate", 0.0005)
    pair(
        "Two-Tower",
        dict(
            **bpr,
            input_encoding="canonical_id",
            user_hidden_dims=[128],
            item_hidden_dims=[128],
            output_dim=64,
            activation="relu",
            weight_init="xavier_uniform",
            normalization_epsilon=1.0e-12,
            bias_std=0.001,
            l2_scope="all_parameters",
            empty_user_policy="error",
            saturated_user_policy="error",
        ),
        "learning_rate",
        0.0005,
    )
    pair(
        "SGL",
        dict(
            light,
            weight_init="xavier_uniform",
            samples_per_epoch="positive_edge_count",
            graph_augmentation="edge_dropout",
            edge_sampling="uniform_fixed_size_without_replacement",
            view_resampling="epoch",
            ssl_groups="separate_users_items",
            ssl_direction="view1_to_view2",
            ssl_anchors="batch_occurrences",
            loss="bpr_plus_infonce",
            loss_reduction="sum",
            contrastive_anchor_chunk=128,
            contrastive_candidate_chunk=2048,
            init_gain=1.0,
            ssl_temperature=0.2,
            ssl_ratio=0.1,
            ssl_normalization_epsilon=1.0e-12,
            ssl_weight=0.1,
        ),
        "ssl_ratio",
        0.2,
    )
    pair(
        "IRGAN",
        dict(
            **memory,
            device="cpu",
            threads=1,
            dtype="float32",
            optimizer="sgd",
            variant="pointwise_mf",
            initialization="uniform_zero_bias",
            pretraining="generator_bpr_dns",
            pretrain_selection="last_epoch",
            d_loss_reduction="sum_bce_plus_batch_l2",
            g_reward="two_sigmoid_minus_one",
            g_proposal="model_positive_mixture",
            catalog_policy="all_input_columns",
            returned_model="generator",
            rounds=30,
            d_batch_pairs=256,
            d_epochs=1,
            d_rank=64,
            d_init_scale=0.05,
            d_l2=0.001,
            d_learning_rate=0.001,
            d_sample_refresh=1,
            d_temperature=0.2,
            g_rank=64,
            g_init_scale=0.05,
            g_l2=0.001,
            g_learning_rate=0.001,
            g_epochs=1,
            g_samples_per_positive=2,
            g_positive_mixture=0.2,
            g_pretrain_candidates=5,
            g_pretrain_epochs=20,
            g_pretrain_l2=0.001,
            g_pretrain_learning_rate=0.01,
        ),
        "d_temperature",
        0.5,
    )
    library = dict(
        learner="adam",
        learning_rate=0.001,
        weight_decay=0.0,
        clip_grad_norm=None,
        enable_amp=False,
        enable_scaler=False,
        shuffle=True,
        train_neg_sample_args=None,
    )
    negative = dict(distribution="uniform", sample_num=1, alpha=1.0, dynamic=False, candidate_num=0)
    settings = {
        "NeuMF": dict(
            train_neg_sample_args=negative,
            mf_embedding_size=64,
            mlp_embedding_size=64,
            mlp_hidden_size=[128, 64, 32],
            dropout_prob=0.1,
            mf_train=True,
            mlp_train=True,
            use_pretrain=False,
            mf_pretrain_path=None,
            mlp_pretrain_path=None,
        ),
        "NGCF": dict(
            train_neg_sample_args=negative,
            embedding_size=64,
            hidden_size_list=[64] * 3,
            node_dropout=0.1,
            message_dropout=0.1,
            reg_weight=1.0e-5,
        ),
        "RecVAE": dict(
            hidden_dimension=600,
            latent_dimension=200,
            dropout_prob=0.5,
            beta=0.2,
            gamma=0.005,
            mixture_weights=[0.15, 0.75, 0.10],
            n_enc_epochs=3,
            n_dec_epochs=1,
        ),
        "DiffRec": dict(
            noise_schedule="linear-var",
            noise_scale=0.1,
            noise_min=0.0001,
            noise_max=0.02,
            sampling_noise=False,
            sampling_steps=0,
            reweight=True,
            mean_type="x0",
            steps=10,
            history_num_per_term=10,
            beta_fixed=True,
            dims_dnn=[1000],
            embedding_size=16,
            norm=False,
            mlp_act_func="tanh",
            w_min=0.1,
            w_max=1.0,
            **{"time-aware": False},
        ),
    }
    for m, model in settings.items():
        result[m] = {
            label: dict(epochs=50, batch=256, gpu=False, params=dict(library, **model, learning_rate=lr))
            for label, lr in (("primary", 0.001), ("second", 0.0005))
        }
    if set(result) != SUPPORTED_METHODS:
        raise ValueError("R01_GRID_SCOPE")
    for m, grid in result.items():
        for params in grid.values():
            R01Block._check_params(m, params)
    return result


def ctr(profile):
    info = read(CODE / "full_sources.json")[profile]
    n = info["counts"]["labeled"]
    av = profile == "AV"
    a, b, c, d = (14102100, 14102900, 14103000, 14103100) if av else (0, n * 8 // 10, n * 9 // 10, n)
    config = dict(
        source=dict(profile=profile, archive_sha256=info["sha"], expected_records=n),
        split=dict(
            axis="column" if av else "row",
            column=1 if av else None,
            train_start=a,
            validation_start=b,
            test_start=c,
            test_stop=d,
            out_of_range="reject",
            require_monotone=True,
            group_columns=[],
            group_policy="reject_cross_partition",
        ),
        features=dict(
            categorical_columns=list(range(2, 23) if av else range(14, 40)),
            numeric_columns=[] if av else list(range(1, 14)),
            ignored_columns=[1] if av else [],
            min_category_count=10,
            rare_category="zero",
            categorical_missing="category",
            unknown_category="zero",
            hashing="none",
            numeric_missing="mean",
            numeric_transform="standardize",
            zero_variance="unit",
            missing_indicators=True,
        ),
        shard_rows=65536,
        max_model_bytes=MEMORY,
        validation_seed=17,
        final_seeds=SEEDS,
        grids={},
    )
    for name in PARAMETERS:
        if name == "PriorCTR":
            grid = {"fixed": {}}
        elif name == "LightGBM":
            grid = {str(n): dict(lr=0.05, rounds=200, leaves=n, min_leaf=100) for n in (31, 63)}
        else:
            grid = {str(lr): dict(lr=lr, epochs=10, batch=512, rank=8, clip_norm=5.0) for lr in (0.01, 0.05)}
        config["grids"][name] = grid
    CTRStudy(ROOT, deepcopy(config), digest("contract-check"))
    return config


def proposal():
    plan = compile_plan(read(ROOT / "checked/scope.json"))
    windows = {}
    for p, info in read(SCIENCE / "windows.json").items():
        end = info["end"]
        windows[p] = dict(
            validation_cut=end - 60 * 86400,
            validation_end=end - 30 * 86400,
            final_cut=end - 30 * 86400,
            final_end=end,
        )
    grid = grids()
    stochastic = {
        "Random",
        "iALS",
        "BPR-MF",
        "PureSVD",
        "KMeans-Pop",
        "KMeans-UserKNN",
        "NeuMF",
        "NGCF",
        "RecVAE",
        "DiffRec",
        "MultiVAE",
        "MultiDAE",
        "LightGCN",
        "SGL",
        "Two-Tower",
        "IRGAN",
    }
    return dict(
        status="DRAFT",
        plan_sha256=digest(plan),
        R01=dict(
            windows=windows,
            k=10,
            grids=grid,
            validation_seeds={m: 17 for m in grid},
            final_seeds={m: SEEDS if m in stochastic else [17] for m in grid},
            analysis=dict(
                baseline="MostPopular",
                contrasts=["ItemKNN", "iALS", "EASE"],
                alpha=0.05 / 15,
                draws=100000,
                seed=17,
            ),
        ),
        X05={p: ctr(p) for p in ("AV", "CR")},
    )


if __name__ == "__main__":
    from approved_design import expand
    data = expand(proposal())
    path = ROOT / "project/STUDY_PROPOSAL.json"
    payload = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode()
    import sys

    if "--check" in sys.argv:
        if path.read_bytes() != payload:
            raise SystemExit("PROPOSAL_DRIFT")
    else:
        path.write_bytes(payload)
    print("DESIGN APPROVED, REGISTRATION INCOMPLETE", digest(data), len(data["R01"]["grids"]), len(data["X05"]))
