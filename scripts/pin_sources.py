"""Non-executing source inventory for independent formula review. No weights."""

from pathlib import Path
import urllib.request, json, hashlib, ast, sys
from concurrent.futures import ThreadPoolExecutor


def get(url):
    with urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": "MAG-source-review"}),
        timeout=30,
    ) as f:
        return f.read(5000000)


def check(r):
    repo, sha = r["repo"], r["commit"]
    try:
        tree = json.loads(
            get(
                "https://api.github.com/repos/"
                + repo
                + "/git/trees/"
                + sha
                + "?recursive=1"
            )
        )
        assert tree["sha"] == sha and not tree["truncated"]
        paths = [x["path"] for x in tree["tree"] if x["path"].endswith(".py")]
        print(
            repo,
            [
                x
                for x in paths
                if any(
                    w in x.lower()
                    for w in ("model", "ddpg", "agent.py", "rqvae", "tiger.py", "p5.py")
                )
            ][:15],
            flush=True,
        )
        return repo, paths
    except Exception as e:
        print(repo, type(e).__name__)
        return repo, []


records = json.loads(Path(sys.argv[1]).read_text())
with ThreadPoolExecutor(5) as pool:
    tree = dict(
        pool.map(
            check, [r for r in records if "commit" in r and "RecBole" not in r["repo"]]
        )
    )
Path(sys.argv[2]).write_text(json.dumps(tree))
sources = {
    "jeykigung/P5": ["src/modeling_p5.py", "src/pretrain_model.py"],
    "THUDM/KBRD": ["parlai/agents/kbrd/modules.py", "parlai/agents/kbrd/kbrd.py"],
    "Lancelot39/KGSF": ["model.py", "models/graph.py"],
    "Applied-Machine-Learning-Lab/KuaiSim": ["code/model/agent/DDPG.py"],
    "NonameUntitled/tiger": ["tiger/modeling/models/tiger.py"],
}


def fetch(pair):
    repo, path = pair
    r = next(r for r in records if r["repo"] == repo)
    assert path in tree[repo]
    uri = f"https://raw.githubusercontent.com/{repo}/{r['commit']}/{path}"
    code = get(uri)
    mod = ast.parse(code)
    print(repo, path, len(code), flush=True)
    return dict(
        url=uri,
        readme_sha256=r["readme_sha256"],
        sha256=hashlib.sha256(code).hexdigest(),
        symbols=[
            i.name
            for i in ast.walk(mod)
            if isinstance(i, (ast.ClassDef, ast.FunctionDef))
        ],
        status="SOURCE_ONLY",
    )


with ThreadPoolExecutor(5) as pool:
    checked = list(pool.map(fetch, [(r, p) for r in sources for p in sources[r]]))
Path(sys.argv[3]).write_text(json.dumps(checked, indent=2) + "\n")
