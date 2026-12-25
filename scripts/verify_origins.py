"""Public upstream provenance check. Never imports or runs upstream repositories."""

import urllib.request, json, hashlib, concurrent.futures, sys


def inspect(repo):
    def get(url):
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "MAG-review"}),
            timeout=30,
        ) as f:
            return f.read(5000000)

    try:
        sha = json.loads(get("https://api.github.com/repos/" + repo + "/commits/HEAD"))[
            "sha"
        ]
        data = get(f"https://raw.githubusercontent.com/{repo}/{sha}/README.md")
        print(repo, sha, "README", len(data))
        return dict(
            repo=repo,
            commit=sha,
            readme_sha256=hashlib.sha256(data).hexdigest(),
            links=[
                line[:300]
                for line in data.decode("utf-8", "replace").splitlines()
                if any(
                    s in line.lower()
                    for s in ("pretrain", "weight", "checkpoint", "download")
                )
            ][:10],
        )
    except Exception as e:
        print(repo, type(e).__name__)
        return dict(repo=repo, error=type(e).__name__)


with concurrent.futures.ThreadPoolExecutor(5) as pool:
    records = list(
        pool.map(
            inspect,
            [
                "jeykigung/P5",
                "THUDM/KBRD",
                "Lancelot39/KGSF",
                "Applied-Machine-Learning-Lab/KuaiSim",
                "RUCAIBox/RecBole",
                "NonameUntitled/tiger",
            ],
        )
    )
with open(sys.argv[1], "x", encoding="utf8") as f:
    json.dump(records, f, indent=2)
