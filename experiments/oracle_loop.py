"""scripts/closed_loop_batch.py --oracle, writing beside --out one line per decision: slot, iterations, converged, the plan's info. Same decisions."""
import json
import sys
sys.path.insert(0, "scripts")
import closed_loop_batch as C

make, OUT = C.make_oracle_planner, sys.argv[sys.argv.index("--out") + 1]
def logged(*a, **k):
    planner = make(*a, **k)
    plain = planner.plan
    def plan(situation, storage):
        p = plain(situation, storage)
        with open(OUT.removesuffix(".json") + "_decisions.jsonl", "a") as f:
            f.write(json.dumps({"t": int(situation.t), **{n: float(v) for n, v in p.info.items() if "oracle" in n or n == "feasible"}}) + "\n")
        return p
    planner.plan = plan
    return planner
C.make_oracle_planner = logged
if __name__ == "__main__":
    C.main()
