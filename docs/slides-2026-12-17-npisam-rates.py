"""Mask/flip of NPI-SAM's learner input (best round's repaired subset) before and after repair, per fold."""
import glob, json, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from benchmark.algorithm_adapters.lamanna.realised_rates import gt_trajectory_lookup, realised_corruption
from src.utils.gt_setup import GtSetup

E = "large-corpora__image__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
C = "large2500__vlm=qwen3.8-27b__reason=on__fs=shared__setup=init_final"
ARM = "pisam_milp_loop__gt=all_gt_states__schema=pre_and_add__m=4"

def one(fold_dir: str):
    fd = Path(fold_dir); d = fd.parts[2]; arm = fd / ARM
    rounds = json.load(open(arm / "milp_loop_rounds.json"))
    best = next(r for r in rounds["rounds"] if r["round"] == rounds["best_round"])
    corpus = Path(f"benchmark/data/{d}/{C}")
    gt = gt_trajectory_lookup(corpus)
    probs = sorted(p.name[len("final_observation_"):-len(".trajectory")] for p in (arm / "final_observations").glob("*.trajectory"))
    def tuples(kind):
        return [(arm / f"{kind}_observations/{kind}_observation_{p}.trajectory", arm / f"{kind}_observations/{kind}_observation_{p}.masking_info",
                 corpus / f"training/image_trajectories/{p}/{p}.pddl") for p in probs]
    out = {"domain": d, "n": int(re.search(r"numtrajs(\d+)", fold_dir).group(1)), "fold": int(re.search(r"fold(\d)_", fold_dir).group(1)),
           "learner_input_size": best["learner_input_size"], "n_final": len(probs)}
    for kind in ("original", "final"):
        t = realised_corruption(tuples(kind), fd / "domain_reference.pddl", gt, GtSetup.INIT_FINAL).total
        out[kind] = {"atoms": t.n_atoms, "masked": t.n_masked, "flipped": t.n_flipped}
    return out

if __name__ == "__main__":
    dirs = sorted(glob.glob(f"benchmark/running_results/*/{E}/testing/fold*_numtrajs*_gtrate0"))
    dirs = [x for x in dirs if (Path(x) / ARM / "final_observations").is_dir()]
    res = []
    with ProcessPoolExecutor(8) as ex:
        for r in ex.map(one, dirs):
            res.append(r)
    json.dump(res, open(sys.argv[1], "w"))
    print(len(res), "folds", Counter((r["learner_input_size"], r["n_final"]) for r in res))
