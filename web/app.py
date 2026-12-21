"""Web interface for this project.

    python web/app.py            (then the browser opens at http://127.0.0.1:8768)

Reads this repository's results and runs its code live. Nothing outside web/ is written.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import types
import webbrowser
from functools import lru_cache
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.dont_write_bytecode = True          # no __pycache__ next to the project's code
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NEEDED = ["numpy", "networkx", "scipy"]
LEARNED_NEEDS = ["torch", "torch_geometric"]


def can_import(python, mods):
    try:
        return subprocess.run([python, "-c", "import " + ",".join(mods)], capture_output=True, timeout=90).returncode == 0
    except Exception:
        return False


def pick_python():
    """If this interpreter lacks packages, look for a Jupyter kernel or project venv that has them and restart in it."""
    import importlib.util
    missing = [m for m in NEEDED + LEARNED_NEEDS if importlib.util.find_spec(m) is None]
    if not missing or os.environ.get("WEBDEMO_PICKED"):
        return
    candidates = []
    for base in [os.environ.get("APPDATA"), Path.home() / ".local/share", os.environ.get("PROGRAMDATA")]:
        if base:
            for spec in glob.glob(str(Path(base) / "jupyter" / "kernels" / "*" / "kernel.json")):
                try:
                    candidates.append(json.loads(Path(spec).read_text(encoding="utf-8"))["argv"][0])
                except Exception:
                    pass
    for p in [ROOT]:
        candidates += [str(p / ".venv/Scripts/python.exe"), str(p / ".venv/bin/python")]
    here_has_core = all(importlib.util.find_spec(m) for m in NEEDED)
    wanted = [NEEDED + LEARNED_NEEDS] + ([] if here_has_core else [NEEDED])
    for mods in wanted:
        for c in candidates:
            if Path(c).is_file() and can_import(c, mods):
                print("Restarting with", c)
                os.environ["WEBDEMO_PICKED"] = "1"
                raise SystemExit(subprocess.call([c, str(Path(__file__).resolve()), *sys.argv[1:]]))


# ---------------------------------------------------------------- shared helpers
def read_csv(path):
    def num(v):
        try:
            f = float(v)
            return f if f == f else None
        except ValueError:
            return v
    with open(path, newline="", encoding="utf-8") as fh:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(fh)]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def finite(o):
    """NaN is not valid JSON; some result files contain it."""
    if isinstance(o, float):
        return o if o == o and abs(o) != float("inf") else None
    if isinstance(o, dict):
        return {k: finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    return o


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ---------------------------------------------------------------- Project 3
K, EPS = 4, 0.05                 # same as configs/default.yaml
HIDDEN, LAYERS, INTERACT = 64, 2, True
CLASSICAL = ["random", "greedy", "bfs_fill", "spectral", "spectral_repair", "kl_bisect"]
LEARNED = ["gnn_ppo", "mlp_ppo", "gnn_ppo_noctx", "gnn_sup_repair"]
TORCH_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def has_learned():
    if not list((ROOT / "checkpoints").glob("*_constrained_s0.pt")):
        print("Trained models disabled: no checkpoints/ (train them with scripts/run_all.py)")
        return False
    try:
        import torch  # noqa
        import torch_geometric  # noqa
        return True
    except Exception as e:
        print("Trained models disabled:", e)
        return False


def p3_path():
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    stubbed = False
    try:
        import torch  # noqa
    except ImportError:          # graphs.py imports torch only for batching
        sys.modules["torch"] = types.ModuleType("torch")
        stubbed = True
    import gnnrl.baselines.classical  # noqa
    import gnnrl.data.graphs  # noqa
    if stubbed:
        del sys.modules["torch"]


def p3_key(q):
    fam = q.get("family", "sbm")
    if fam not in ("sbm", "ba", "rgg"):
        raise ValueError("unknown family")
    return fam, clamp(int(q.get("n", 80)), 30, 300), clamp(int(q.get("seed", 3)), 0, 999)


@lru_cache(maxsize=24)
def p3_graph_obj(family, n, seed):
    import networkx as nx
    import numpy as np
    p3_path()
    from gnnrl.data.graphs import gen_graph, make_record
    G = gen_graph(family, n, np.random.default_rng(seed))
    rec = make_record(G, family)
    k = {} if family == "rgg" else {"k": 1.2 / np.sqrt(G.number_of_nodes())}
    pos = nx.spring_layout(G, seed=1, iterations=200 if family == "rgg" else 150, **k)
    return rec, [[float(pos[i][0]), float(pos[i][1])] for i in range(G.number_of_nodes())]


def p3_graph(q):
    rec, pos = p3_graph_obj(*p3_key(q))
    return {"n": rec["n"], "pos": pos, "edges": rec["edges"].tolist(), "order": rec["order"].tolist()}


@lru_cache(maxsize=16)
def p3_model(method, run_seed):
    import torch
    p3_path()
    from gnnrl.models.policy import ActorCritic, GNNSup
    stem = "gnn_sup" if method == "gnn_sup_repair" else method
    if stem == "gnn_sup":
        model = GNNSup(K, HIDDEN, LAYERS)
    else:
        model = ActorCritic(K, "mlp" if stem == "mlp_ppo" else "gnn", HIDDEN, LAYERS,
                            use_ctx=stem != "gnn_ppo_noctx", interact=INTERACT)
    state = torch.load(ROOT / "checkpoints" / f"{stem}_constrained_s{run_seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


def assign_for(method, rec, seed, run_seed):
    import numpy as np
    from gnnrl.baselines import classical as c
    if method == "random":
        return c.random_balanced(rec, K, np.random.default_rng(seed))
    if method == "greedy":
        return c.greedy_ldg(rec, K, EPS)
    if method == "bfs_fill":
        return c.bfs_fill(rec, K, EPS)
    if method == "spectral":
        return c.spectral(rec, K, seed=seed)
    if method == "spectral_repair":
        return c.repair(rec, c.spectral(rec, K, seed=seed), K, EPS)
    if method == "kl_bisect":
        return c.kl_recursive(rec, K, seed=seed)
    if method in LEARNED and has_learned():
        import torch
        from gnnrl.data.graphs import Batch
        from gnnrl.envs.partition_env import rollout
        with TORCH_LOCK, torch.no_grad():
            model = p3_model(method, run_seed)
            b = Batch([rec], torch.device("cpu"))
            if method == "gnn_sup_repair":
                return c.repair(rec, model(b).argmax(-1).numpy()[0, :rec["n"]], K, EPS)
            assign, _ = rollout(model, b, K, EPS, 0.0, sample=False)
            return assign.numpy()[0, :rec["n"]]
    raise ValueError("method not available")


def p3_partition(q):
    p3_path()
    from gnnrl.utils.metrics import partition_metrics
    key = p3_key(q)
    rec, _ = p3_graph_obj(*key)
    method = q.get("method", "greedy")
    t0 = time.perf_counter()
    a = assign_for(method, rec, key[2], clamp(int(q.get("run", 0)), 0, 4))
    ms = (time.perf_counter() - t0) * 1000
    return {"assign": [int(x) for x in a], "ms": ms, **partition_metrics(rec["edges"], a, rec["n"], K, EPS)}


def p3_results():
    t = ROOT / "results" / "tables"
    curves = {}
    for f in sorted((ROOT / "results" / "runs").glob("*/log.csv")):
        rows = read_csv(f)
        if rows and "env_steps" in rows[0]:
            method = f.parent.name.split("_constrained_")
            if len(method) == 2:
                curves.setdefault(method[0], {})[method[1]] = [[r["env_steps"], r["val_cut"]] for r in rows]
    return {"main": {s: read_csv(t / f"main_{s}.csv") for s in ("id", "n200", "n500")},
            "family": {s: read_csv(t / f"family_{s}.csv") for s in ("id", "n200", "n500")},
            "beta": read_csv(t / "sensitivity_beta.csv"), "curves": curves,
            "figures": [p.name for p in sorted((ROOT / "results" / "figures").glob("*.png"))],
            "learned": has_learned()}


API = {"graph": p3_graph, "partition": p3_partition, "results": lambda q: p3_results()}
FIGURES = ROOT / "results" / "figures"


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".woff2": "font/woff2"}

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE / "static"), **kw)

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        url = urlparse(self.path)
        path = unquote(url.path).lstrip("/")
        if self.headers.get("Host", "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self.send(403, b"forbidden", "text/plain")
        if path.startswith("api/"):
            try:
                fn = API[path[4:]]
                data = fn({k: v[0] for k, v in parse_qs(url.query).items()})
                return self.send(200, json.dumps(finite(data), allow_nan=False).encode(), "application/json")
            except Exception as e:
                print(f"error in /{path}: {type(e).__name__}: {e}")
                return self.send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode(), "application/json")
        if path.startswith("fig/"):
            base = FIGURES
            f = (base / path[4:]).resolve()
            if f.suffix != ".png" or base.resolve() not in f.parents or not f.is_file():
                return self.send(404, b"not found", "text/plain")
            return self.send(200, f.read_bytes(), "image/png")
        return super().do_GET()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8768)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    pick_python()
    import importlib.util
    missing = [m for m in NEEDED if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}\nInstall with:  pip install {' '.join(missing)}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print("Serving", url, "(Ctrl+C to stop)")
    threading.Thread(target=has_learned, daemon=True).start()     # warm up the torch import
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
