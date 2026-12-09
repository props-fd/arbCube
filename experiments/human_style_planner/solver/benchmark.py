"""Paired scramble-to-solved baselines, macro search, and warm CPU timings."""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from cube import FRAMES, FACES, GOAL, apply, display, parse
from planner import MarkovScore, Oracle, PolicyScore, search, walk, viewed

HERE = Path(__file__).resolve().parent


def machine_short_candidates(scramble, k):
    import kociemba

    s = apply(GOAL, scramble)
    out = []
    for q in FRAMES[:k]:
        t = time.perf_counter()
        cl = np.argsort(GOAL[q][4::9])
        rotated = cl[s[q]]
        spec = "".join(FACES[i] for i in rotated)
        if np.array_equal(rotated, GOAL):
            sol = ()
        else:
            sol = parse(kociemba.solve(spec))
        inv = np.argsort(cl)
        res = [3 * int(inv[m // 3]) + m % 3 for m in sol]
        assert np.array_equal(apply(s, res), GOAL)
        out.append(
            {"moves": res, "time_s": time.perf_counter() - t, "source": "Kociemba"}
        )
    return out


def raw(path, source):
    return dict(
        moves=list(path),
        notation=display(path),
        instructions=[],
        stage_steps=None,
        staged=False,
        cross=None,
        verified=True,
        score=None,
        candidate_count=1,
        rotations=None,
        regrips=None,
        source=source,
    )


def result(base, method, plan, timer, extra=0.0, beta=None):
    return {
        **base,
        "method": method,
        **plan,
        "timing_s": time.perf_counter() - timer + extra,
        "offline_generation_s": extra,
        "beta": beta,
        "htm": len(plan["moves"]),
    }


def rerank(pool, start, guide):
    walks = []
    for r in pool:
        w = walk(start, r["moves"])
        assert np.array_equal(w[2], GOAL)
        walks.append(viewed(w, r["cross"], True) if r.get("cross") else w)
    nll = guide.assess(walks)
    # Average human surprisal and a 0.01-nat per HTM penalty; no partial solve intervention.
    ranks = [
        h / max(1, len(w[1])) + 0.01 * len(s["moves"])
        for (h, _, _), w, s in zip(nll, walks, pool)
    ]
    i = int(np.argmin(ranks))
    r = pool[i].copy()
    r.update(score=ranks[i], candidate_count=len(pool))
    return r


def run_one(
    r, methods, oracle, guide, flat, deep, beta, beam, variants, ksize, stage_weight=0.0
):
    scramble = r["scramble_moves"]
    start = apply(GOAL, scramble)
    base = {
        k: r[k] for k in ["id", "scramble_moves", "competition_id", "solver"] if k in r
    }
    base["scramble"] = display(scramble)
    shortpool = []
    rulepool = []
    shorttime = 0.0
    ruletime = 0.0
    result_rows = []
    if any(
        m in methods for m in ["kociemba", "deepcube", "rerank_short", "rerank_pool"]
    ):
        tick = time.perf_counter()
        kcs = machine_short_candidates(scramble, ksize)
        shorttime = time.perf_counter() - tick
        for c in kcs:
            plan = raw(c["moves"], c["source"])
            if "kociemba" in methods and not shortpool:
                result_rows.append(
                    {
                        **base,
                        **plan,
                        "method": "kociemba",
                        "timing_s": c["time_s"],
                        "offline_generation_s": 0.0,
                        "htm": len(plan["moves"]),
                    }
                )
            if all(path["moves"] != plan["moves"] for path in shortpool):
                shortpool.append(plan)
        pool = deep.get(r["id"], {})
        base_deep = [raw(c["moves"], "DeepCubeA") for c in pool.get("candidates", [])]
        shorttime += pool.get("total_generation_s", 0.0)
        for d in base_deep:
            assert np.array_equal(apply(start, d["moves"]), GOAL)
            if all(p["moves"] != d["moves"] for p in shortpool):
                shortpool.append(d)
        if "deepcube" in methods:
            if base_deep:
                plan = base_deep[0]
                result_rows.append(
                    {
                        **base,
                        **plan,
                        "method": "deepcube",
                        "timing_s": pool["candidates"][0]["time_s"],
                        "htm": len(plan["moves"]),
                    }
                )
            else:
                result_rows.append(
                    {
                        **base,
                        "method": "deepcube",
                        "moves": [],
                        "verified": False,
                        "staged": False,
                        "htm": None,
                        "timing_s": pool.get("total_generation_s"),
                        "reason": "no available solved candidate",
                    }
                )
    if any(m in methods for m in ["rule", "rerank_pool", "rerank_cfop"]):
        if "rule" in methods:
            tick = time.perf_counter()
            plan = search(scramble, oracle, None, rule=True)
            result_rows.append(result(base, "rule", plan, tick))
        if any(m in methods for m in ["rerank_cfop", "rerank_pool"]):
            tick = time.perf_counter()
            for cross in FACES:
                p = search(scramble, oracle, None, rule=True, fixed_cross=cross)
                p["source"] = "CFOP-" + cross
                rulepool.append(p)
            ruletime = time.perf_counter() - tick
    for label, pool, cost in [
        ("rerank_short", shortpool, shorttime),
        ("rerank_cfop", rulepool, ruletime),
        ("rerank_pool", shortpool + rulepool, shorttime + ruletime),
    ]:
        if label in methods:
            guide.cache.clear()
            tick = time.perf_counter()
            plan = rerank(pool, start, guide)
            result_rows.append(result(base, label, plan, tick, cost))
    for label in methods:
        if label.startswith(("guided", "flat", "markov")) or label == "length":
            value = float(label.split("@")[-1].split("~")[0]) if "@" in label else beta
            gamma = float(label.split("~")[-1]) if "~" in label else stage_weight
            model = (
                flat
                if label.startswith("flat")
                else None
                if label == "length"
                else guide
            )
            if model:
                model.cache.clear()
            tick = time.perf_counter()
            plan = search(
                scramble,
                oracle,
                model,
                beta=value,
                beam=beam,
                variants=variants,
                stage_weight=gamma,
            )
            result_rows.append(
                result(
                    base, label, plan, tick, beta=0.0 if label == "length" else value
                )
            )
    return result_rows


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("out")
    p.add_argument("--guide")
    p.add_argument("--flat")
    p.add_argument("--deep-pools")
    p.add_argument("--methods", default="rule,guided,length")
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--beam", type=int, default=3)
    p.add_argument("--variants", type=int, default=2)
    p.add_argument("--ksize", type=int, default=4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--stage-weight", type=float, default=0.0)
    p.add_argument("--tag", default="")
    p.add_argument(
        "--markov",
        action="store_true",
        help="use empirical history frequencies from --guide",
    )
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    methods = a.methods.split(",")
    if not a.guide and any(m.startswith(("guided", "rerank")) for m in methods):
        p.error("provide learned --guide checkpoint")
    if not a.flat and any(m.startswith("flat") for m in methods):
        p.error("provide learned --flat checkpoint")
    oracle = Oracle()
    guide = (
        (MarkovScore(a.guide) if a.markov else PolicyScore(a.guide))
        if a.guide
        else None
    )
    flat = PolicyScore(a.flat) if a.flat else None
    if guide:
        guide.add([GOAL])
        guide.cache.clear()
    if flat:
        flat.add([GOAL])
        flat.cache.clear()
    oracle.many([])
    deep = {r["id"]: r for r in load_rows(a.deep_pools)} if a.deep_pools else {}
    rows = load_rows(a.dataset)[a.offset :]
    rows = rows[: a.limit]
    output = Path(a.out)
    try:
        with output.open("w") as f:
            for row in rows:
                results = run_one(
                    row,
                    methods,
                    oracle,
                    guide,
                    flat,
                    deep,
                    a.beta,
                    a.beam,
                    a.variants,
                    a.ksize,
                    a.stage_weight,
                )
                for item in results:
                    item["method"] += a.tag
                    f.write(json.dumps(item, separators=(",", ":")) + "\n")
                f.flush()
    finally:
        oracle.close()


if __name__ == "__main__":
    main()
