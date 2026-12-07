#!/usr/bin/env python
"""Build the pass-1 training pool (session 01). Run in tmux on EC2, env pcc-io.

Examples
  # one-month functional test (t3.large is fine)
  python scripts/build_pool.py --month 199801 --workers 2

  # throughput benchmark: reads only, nothing written (run on the batch type)
  python scripts/build_pool.py --benchmark 1,2,4,8

  # full build, resumable (re-run the same command after an interruption)
  python scripts/build_pool.py --workers 8

What it does
  1. Logs the working assumptions in force (provisional units) once.
  2. For every pool day not yet done: read, QA, write one parquet (in parallel).
  3. Month-boundary continuity checks (NOBM only) for every boundary in range.
  4. Collects QA tables and writes _manifest.json.
Days with QA errors are not written; they are listed in the QA tables and the log.
"""
import argparse
import json
import logging
import multiprocessing as mp
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from phyx.data_prep import pool as P
from phyx.data_prep import qa as Q
from phyx.data_prep import readers as R

log = logging.getLogger("build_pool")


def setup_logging(out: Path) -> Path:
    logdir = out / "_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    path = logdir / f"build_pool_{time.strftime('%Y%m%d_%H%M%S')}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path)):
        h.setFormatter(fmt)
        root.addHandler(h)
    return path


def instance_info() -> dict:
    """Instance type from the DMI product name (EC2 Nitro), no network call."""
    try:
        itype = Path("/sys/devices/virtual/dmi/id/product_name").read_text().strip()
    except OSError:
        itype = "unknown"
    return {"instance_type": itype, "vcpus": mp.cpu_count(), "host": platform.node()}


def _version(pkg: str):
    try:
        return version(pkg)
    except Exception:
        return None


def git_info() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(R.REPO_ROOT), *a], capture_output=True,
                                  text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def run_parallel(fn, jobs, workers, config_dir, label):
    """Run fn(*job) over jobs in `workers` spawned processes; yield results."""
    ctx = mp.get_context("spawn")            # s3fs/aiohttp are not fork-safe
    t0, n = time.time(), len(jobs)
    with ProcessPoolExecutor(workers, mp_context=ctx, initializer=P.init_worker,
                             initargs=(config_dir,)) as ex:
        futs = {ex.submit(fn, *j): j for j in jobs}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                yield fut.result()
            except Exception:
                log.exception("%s %s failed", label, futs[fut])
            if k % max(1, n // 20) == 0 or k == n:
                el = time.time() - t0
                log.info("%s %d/%d  %.0f s elapsed, ~%.0f s left", label, k, n, el, el / k * (n - k))


def benchmark(worker_counts, days, config_dir):
    """Read distinct days with 1..N workers; report aggregate MB/s and peak RSS."""
    rows, offset = [], 0
    for w in worker_counts:
        n = 2 * w
        jobs = [(r.yyyymm, int(r.day_index), None) for r in days.iloc[offset:offset + n].itertuples()]
        offset += n
        t0 = time.time()
        res = list(run_parallel(P.process_day, jobs, w, config_dir, f"bench w={w}"))
        el = time.time() - t0
        mbps = len(res) * P.BYTES_PER_DAY / 1e6 / el
        per_day = sum(r["read_s"] for r in res) / max(1, len(res))
        rss = max((r["peak_rss_gb"] for r in res), default=float("nan"))
        rows.append({"workers": w, "days": len(res), "wall_s": round(el, 1), "MB_s": round(mbps, 1),
                     "read_s_per_day": round(per_day, 1), "peak_rss_gb_per_worker": round(rss, 2)})
        log.info("benchmark %s", rows[-1])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default=str(R.CONFIG_DIR))
    ap.add_argument("--out", default=None, help="default: sampling.yaml pool.local_dir")
    ap.add_argument("--workers", type=int, default=None, help="default: sampling.yaml pool.workers")
    ap.add_argument("--month", default=None, help="only pool days in this YYYYMM (functional test)")
    ap.add_argument("--benchmark", default=None, help="comma-separated worker counts, e.g. 1,2,4,8")
    ap.add_argument("--skip-boundaries", action="store_true")
    ap.add_argument("--retry-errors", action="store_true", help="re-run days whose QA found errors")
    a = ap.parse_args()

    cfg = R.load_configs(a.config_dir)
    pcfg = cfg["sampling"]["pool"]
    out = Path(a.out or pcfg["local_dir"])
    out.mkdir(parents=True, exist_ok=True)
    logpath = setup_logging(out)
    workers = a.workers or int(pcfg["workers"])
    days = R.pool_days(cfg["sampling"])
    info = {**instance_info(), **git_info()}
    log.info("instance %s (%s vCPU), commit %s%s, log %s", info["instance_type"], info["vcpus"],
             (info["commit"] or "?")[:8], " (dirty)" if info["dirty"] else "", logpath)
    assumptions = R.assumptions_in_force(cfg["nobm"], list(pcfg["nobm_columns"]) + [pcfg["target"]])
    log.info("assumptions in force: %s", ", ".join(assumptions))

    if a.benchmark:
        bench_days = days[days.date.dt.year == days.date.dt.year.max()]     # distinct days, nothing written
        res = benchmark([int(x) for x in a.benchmark.split(",")], bench_days, a.config_dir)
        res.to_csv(out / "_logs" / f"benchmark_{info['instance_type']}.csv", index=False)
        print(res.to_string(index=False))
        return

    if a.month:
        days = days[days.yyyymm == a.month]
    todo = []
    for r in days.itertuples():
        done = P.day_done(out, r.date)
        if done and a.retry_errors and P.qa_day_path(out, r.date).exists():
            done = json.loads(P.qa_day_path(out, r.date).read_text()).get("written", False)
        if not done:
            todo.append((r.yyyymm, int(r.day_index), str(out)))
    log.info("pool days in range: %d, to do: %d, workers: %d", len(days), len(todo), workers)

    t0 = time.time()
    n_err = 0
    for rec in run_parallel(P.process_day, todo, workers, a.config_dir, "days"):
        if not rec["written"]:
            n_err += 1
            log.error("%s not written: %s", rec["date"],
                      "; ".join(f"{f['check']}/{f['var']}: {f['detail']}" for f in rec["flags"] if f["severity"] == "error"))
        elif rec["flags"]:
            log.warning("%s: %s", rec["date"], "; ".join(f"{f['check']}/{f['var']} {f['value']}" for f in rec["flags"]))
    t_days = time.time() - t0

    if not a.skip_boundaries:
        months = sorted(days.yyyymm.unique())
        pairs = Q.month_boundaries(f"{months[0][:4]}-{months[0][4:]}", f"{months[-1][:4]}-{months[-1][4:]}")
        if a.month:      # functional test: the boundary into the next month, if it is a training month
            nxt = (pd.Period(f"{a.month[:4]}-{a.month[4:]}", "M") + 1).strftime("%Y%m")
            pairs = [(a.month, nxt)] if int(nxt[:4]) <= cfg["sampling"]["split"]["train_years"][1] else []
        bjobs = [(x, y, str(out)) for x, y in pairs if not P.qa_boundary_path(out, x, y).exists()]
        log.info("month boundaries: %d, to do: %d", len(pairs), len(bjobs))
        for rec in run_parallel(P.process_boundary, bjobs, workers, a.config_dir, "boundaries"):
            for f in rec["flags"]:
                log.warning("boundary %s", f["detail"])

    qd, qf, qb = P.collect_qa(out)
    for name, df in (("qa_summary", qd), ("qa_flags", qf), ("boundaries", qb)):
        if len(df):
            df.to_parquet(out / "_qa" / f"{name}.parquet", index=False)
    digest = Q.summarize(qd, qf) if len(qd) else {}
    written = qd[qd.written == True] if len(qd) else qd
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "spec": pcfg, "split": cfg["sampling"]["split"],
        "columns": P.pool_columns(cfg, *R.bandset(pcfg["bandset"])),
        "assumptions_in_force": assumptions,
        "code": info, "workers": workers,
        "versions": {p: _version(p) for p in ("numpy", "pandas", "xarray", "h5netcdf", "h5py", "s3fs", "pyarrow")},
        "days_in_pool": int(len(written)), "rows": int(written["rows"].sum()) if len(written) else 0,
        "days_not_written": int((qd.written == False).sum()) if len(qd) else 0,
        "this_run": {"days_processed": len(todo), "days_with_errors": n_err, "wall_s": round(t_days, 1),
                     "MB_s": round(len(todo) * P.BYTES_PER_DAY / 1e6 / t_days, 1) if todo and t_days else None},
        "qa": digest,
    }
    P.write_json(out / "_manifest.json", manifest)
    log.info("done: %d days in pool, %d rows, %d days not written; manifest %s",
             manifest["days_in_pool"], manifest["rows"], manifest["days_not_written"], out / "_manifest.json")


if __name__ == "__main__":
    main()