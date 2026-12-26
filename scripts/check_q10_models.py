from q10_inputs import out, root, need, np
from q10_models import run, PolicyGame, T
from check_q10_replay import replay
import json, sys, traceback

T.set_num_threads(1)
spec = {
    "ML1": {"GC-MC": ""},
    "MB": {"VBPR": "images", "MMGCN": "images language", "FREEDOM": "images language"},
    "NY": {"STAN": "seq clock coords"},
    "AB": {"TextEncoder-Cos": "text"},
    "TF": {"DREAM": "orders"},
    "EP": {"SocialMF": "trust", "TrustSVD": "trust"},
    "WE": {"GroupIM": "individual members"},
    "TM": {"MBGCN": "events"},
    "CD": {"EMCDR": "source", "CoNet": "source"},
}


def main():
    rows = []
    fails = []
    for p, names in spec.items():
        data = np.load(out / (p + ".npz"))
        for name, attrs in names.items():
            d = {"x": data["R"] if p == "EP" or name == "GC-MC" else data["mask"]}
            d.update({k: data[k] for k in attrs.split()})
            try:
                rows.append(
                    replay(
                        name,
                        p,
                        lambda path, stop: run(
                            name, d, rank=12, seed=8, epochs=6, path=path, stop=stop
                        ),
                    )
                )
            except Exception:
                fails.append(name)
                traceback.print_exc()
    (out / "models.json").write_text(json.dumps(rows, indent=2))
    need(not fails, str(fails))


if __name__ == "__main__":
    main()
