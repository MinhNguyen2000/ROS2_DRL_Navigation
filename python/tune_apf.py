"""P6 stage 1: Optuna TPE search over the six APF gains in MuJoCo (protocol: personal_hub
projects/springer_autonomous_robots_2026/notes/apf_tuning_protocol_20261110.md, amended by
notes/apf_tuning_protocol_v2_20261110.md, which adds the time cap).

Usage, from the repo root with the repo .venv (resumable: rerunning continues the study up to --trials):
    .venv/bin/python python/tune_apf.py [--trials 100] [--storage python/environments/results/apf_tuning/p6_apf_study_v2.db]

Every trial is scored by eval_apf.evaluate() on the same 100 episodes (10 and 20 obstacles, map seeds 11 to 15,
10 episodes each) with 0.02 m LiDAR noise; trial 0 is the default gain set. At the end the script writes the trial
table (CSV) and the 5 best distinct gain sets (JSON) next to the study database.

Time cap (v2): before the first trial the default gains are evaluated once on the tuning set as the time reference.
A trial whose median per-episode time ratio to the defaults (episodes both reach) exceeds --time-cap is infeasible,
like a collision rate above 1 %. The first study (p6_apf_mujoco, c0444bc) ran without the cap.
"""
import argparse, csv, json, multiprocessing as mp, os, subprocess, sys, time

import optuna

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval_apf  # noqa: E402
from apf_policy import DEFAULT_GAINS, TUNED_KEYS  # noqa: E402

# log-uniform ranges (protocol, "Gains searched")
RANGES = {"k_att": (1.0, 100.0), "att_cap": (1.0, 100.0), "k_rep": (0.03, 3.0), "d_safe": (0.3, 3.0),
          "k_v": (0.1, 10.0), "k_w": (0.3, 30.0)}


def code_state():
    try:
        head = subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip()
        return head + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def ranked(study):
    '''Completed trials, best first: score, then mean SPL of successes, then lower trial number.'''
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    return sorted(done, key=lambda t: (-t.value, -t.user_attrs["spl_success"], t.number))


def top_distinct(study, k=5):
    out, seen = [], set()
    for t in ranked(study):
        key = tuple(round(t.params[g], 9) for g in TUNED_KEYS)
        if key not in seen:
            seen.add(key)
            out.append(t)
        if len(out) == k:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--study-name", default="p6_apf_mujoco_v2")
    ap.add_argument("--storage", default=os.path.join(HERE, "environments", "results", "apf_tuning", "p6_apf_study_v2.db"))
    ap.add_argument("--time-cap", type=float, default=eval_apf.TIME_CAP)
    ap.add_argument("--sampler-seed", type=int, default=11)
    ap.add_argument("--obstacles", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 12, 13, 14, 15])
    ap.add_argument("--episodes-per-seed", type=int, default=10)
    ap.add_argument("--lidar-noise", type=float, default=0.02)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    storage = os.path.abspath(args.storage)
    os.makedirs(os.path.dirname(storage), exist_ok=True)
    settings = {"obstacles": args.obstacles, "seeds": args.seeds, "episodes_per_seed": args.episodes_per_seed,
                "lidar_noise": args.lidar_noise, "noise_seed": args.noise_seed, "sampler_seed": args.sampler_seed,
                "ranges": RANGES, "control_dt": eval_apf.CONTROL_DT, "episode_s": eval_apf.EPISODE_S,
                "collision_cap": eval_apf.COLLISION_CAP, "time_cap": args.time_cap}
    url = f"sqlite:///{storage}"
    try:
        n_before = len(optuna.load_study(study_name=args.study_name, storage=url).trials)
    except KeyError:
        n_before = 0
    # a fresh sampler at the same seed would repeat the first trials' gains after a resume, so a resumed run seeds it
    # with sampler_seed + trials so far (recorded in the study's "resumes"); an uninterrupted study uses sampler_seed
    sampler_seed = args.sampler_seed + n_before
    study = optuna.create_study(study_name=args.study_name, storage=url, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=sampler_seed), load_if_exists=True)
    if not study.trials:
        study.set_user_attr("settings", settings)
        study.set_user_attr("code_state", code_state())
        study.set_user_attr("optuna_version", optuna.__version__)
        study.enqueue_trial(dict(DEFAULT_GAINS))
    elif study.user_attrs.get("settings") != json.loads(json.dumps(settings)):
        sys.exit(f"study {args.study_name} was created with other settings: {study.user_attrs.get('settings')}")
    if n_before:
        study.set_user_attr("resumes", study.user_attrs.get("resumes", []) + [
            {"at_trial": n_before, "sampler_seed": sampler_seed, "code_state": code_state()}])
    n_left = args.trials - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"study {args.study_name} in {storage}: {len(study.trials)} trials so far, {max(n_left, 0)} to run", flush=True)

    n_units = len(args.obstacles) * len(args.seeds)
    with mp.get_context("spawn").Pool(args.workers or min(n_units, os.cpu_count() or 1)) as pool:
        # time reference: the default gains on the same episodes (deterministic, so identical on every resume)
        ref_summary, ref_rec = eval_apf.evaluate({}, args.obstacles, args.seeds, args.episodes_per_seed,
                                                 args.lidar_noise, args.noise_seed, pool=pool)
        ref = {k: ref_summary[k] for k in ("success", "collision", "spl_success", "median_time_s")}
        if "time_ref" not in study.user_attrs:
            study.set_user_attr("time_ref", ref)
        elif study.user_attrs["time_ref"] != json.loads(json.dumps(ref)):
            sys.exit(f"default-gain reference changed: {study.user_attrs['time_ref']} vs {ref}")
        print(f"time reference (default gains): {ref}", flush=True)

        def objective(trial):
            gains = {k: trial.suggest_float(k, lo, hi, log=True) for k, (lo, hi) in RANGES.items()}
            t0 = time.time()
            summary, rec = eval_apf.evaluate(gains, args.obstacles, args.seeds, args.episodes_per_seed,
                                           args.lidar_noise, args.noise_seed, pool=pool)
            tr = eval_apf.time_ratio(rec, ref_rec)
            score = eval_apf.objective(summary["success"], summary["collision"], summary["spl_success"],
                                       tr, args.time_cap)
            for k in ("success", "collision", "timeout", "spl_all", "spl_success", "median_time_s"):
                trial.set_user_attr(k, summary[k])
            trial.set_user_attr("time_ratio", tr)
            trial.set_user_attr("score_without_time_cap", summary["score"])
            trial.set_user_attr("by_obstacles", summary["by_obstacles"])
            trial.set_user_attr("wall_s", round(time.time() - t0, 1))
            print(f"trial {trial.number:3d}  score {score:.4f}  success {summary['success']:.2f}  "
                  f"collision {summary['collision']:.2f}  spl_s {summary['spl_success']:.3f}  time_ratio {tr}  "
                  + " ".join(f"{k}={v:.3g}" for k, v in gains.items()), flush=True)
            return score

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        if n_left > 0:
            study.optimize(objective, n_trials=n_left)

    base = os.path.splitext(storage)[0]
    with open(base + "_trials.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["success", "collision", "timeout", "spl_all", "spl_success", "median_time_s", "time_ratio",
                "score_without_time_cap"]
        w.writerow(["number", "state", "score", *TUNED_KEYS, *cols])
        for t in study.trials:
            w.writerow([t.number, t.state.name, t.value, *[t.params.get(k) for k in TUNED_KEYS],
                        *[t.user_attrs.get(c) for c in cols]])
    top = [{"trial": t.number, "score": t.value, "gains": t.params,
            **{k: t.user_attrs[k] for k in ("success", "collision", "timeout", "spl_success", "median_time_s",
                                            "time_ratio", "by_obstacles")}}
           for t in top_distinct(study)]
    default = study.trials[0]
    out = {"study": args.study_name, "storage": storage, "code_state": study.user_attrs.get("code_state"),
           "optuna_version": study.user_attrs.get("optuna_version"), "settings": study.user_attrs.get("settings"),
           "time_ref": study.user_attrs.get("time_ref"),
           "n_complete": len(ranked(study)),
           "default": {"trial": default.number, "score": default.value, "gains": default.params,
                       **{k: default.user_attrs.get(k) for k in ("success", "collision", "timeout", "spl_success",
                                                                  "median_time_s", "time_ratio")}},
           "top5": top}
    with open(base + "_top5.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({"n_complete": out["n_complete"], "default_score": default.value,
                      "top5": [(t["trial"], round(t["score"], 4)) for t in top]}))


if __name__ == "__main__":
    main()
