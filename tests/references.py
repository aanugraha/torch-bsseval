"""Run the three original implementations on the test cases and store their results.

    python tests/references.py --matlab-dir DIR            # (re)compute what is missing
    python tests/references.py --matlab-dir DIR --check    # recompute and compare with the stored numbers
    python tests/references.py --only images/2src_2ch --force

References
----------
matlab     ``bss_eval_images.m`` and ``bss_eval_sources.m`` of BSS Eval 3.0 by
           Emmanuel Vincent (https://gitlab.inria.fr/bass-db/bss_eval), run in
           GNU Octave (or MATLAB with ``--engine matlab``).  The two files are
           GPL and are not part of this repository: ``--matlab-dir`` is the
           folder that holds them.  For a filter length other than 512, a
           temporary copy is made in which the constant 512 is replaced.  For
           frames, the function is called on each frame without a silent
           source.  If there is only one frame, it is always called.
mir_eval   ``mir_eval.separation`` (BSS Eval 3).
museval    ``museval.metrics.bss_eval`` (BSS Eval 4).

This file needs numpy, scipy, mir_eval and museval, but not torch or torch_bsseval.
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cases  # noqa: E402

REFERENCE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.json")
NAMES = ("sdr", "isr", "sir", "sar")
MODULES = {"museval": "museval.metrics", "mir_eval": "mir_eval.separation"}


def applicable(case):
    """The implementations that can evaluate this case."""
    call, signal = case["call"], case["signal"]
    out = ["museval"]
    mono_if_sources = not call["bsseval_sources_version"] or signal["n_chan"] == 1
    if call["framewise_filters"] and mono_if_sources:
        if call["compute_permutation"]:
            out.append("matlab")  # the MATLAB functions always search for the permutation
        fr = cases.frames(call["window"], call["hop"], signal["n_smp"])
        whole = fr == [(0, signal["n_smp"])]
        integers = all(np.isfinite(v) and float(v).is_integer() for v in (call["window"], call["hop"]))
        if call["filters_len"] == 512 and (whole or integers):
            out.append("mir_eval")
    return out


def _pack(sdr, isr, sir, sar, perm):
    out = {
        n: np.atleast_2d(np.asarray(v, dtype=float).T).T.tolist() for n, v in zip(NAMES, (sdr, isr, sir, sar))
    }
    perm = np.atleast_2d(np.asarray(perm, dtype=float).T).T
    out["perm"] = np.where(np.isnan(perm), -1, perm).astype(int).tolist()  # -1: not defined (silent frame)
    return out


def run_museval(case, ref, est):
    import museval.metrics

    return _pack(*museval.metrics.bss_eval(ref, est, **case["call"]))


def run_mir_eval(case, ref, est):
    import mir_eval.separation as sep

    call = case["call"]
    T = ref.shape[1]
    whole = cases.frames(call["window"], call["hop"], T) == [(0, T)]
    perm_flag = call["compute_permutation"]
    if call["bsseval_sources_version"]:
        r, e = ref[:, :, 0], est[:, :, 0]
        if whole:
            sdr, sir, sar, perm = sep.bss_eval_sources(r, e, perm_flag)
        else:
            sdr, sir, sar, perm = sep.bss_eval_sources_framewise(
                r, e, int(call["window"]), int(call["hop"]), perm_flag
            )
        isr = np.full_like(sdr, np.nan)
    elif whole:
        sdr, isr, sir, sar, perm = sep.bss_eval_images(ref, est, perm_flag)
    else:
        sdr, isr, sir, sar, perm = sep.bss_eval_images_framewise(
            ref, est, int(call["window"]), int(call["hop"]), perm_flag
        )
        isr = np.where(np.isnan(sdr), np.nan, isr)  # mir_eval leaves ISR unset in silent frames
    return _pack(sdr, isr, sir, sar, perm)


_OCTAVE_CODE = r"""
addpath('{mdir}'); load('{inp}');
n = size(frames, 1); S = size(ref, 1);
SDR = nan(S, n); ISR = nan(S, n); SIR = nan(S, n); SAR = nan(S, n); PERM = nan(S, n);
for t = 1:n
  if silent(t), continue; end
  a = frames(t, 1); b = frames(t, 2);
  if sources
    [sdr, sir, sar, perm] = bss_eval_sources(est(:, a:b), ref(:, a:b)); isr = nan(S, 1);
  else
    [sdr, isr, sir, sar, perm] = bss_eval_images(est(:, a:b, :), ref(:, a:b, :));
  end
  SDR(:, t) = sdr(:); ISR(:, t) = isr(:); SIR(:, t) = sir(:); SAR(:, t) = sar(:); PERM(:, t) = perm(:) - 1;
end
save('{out}', 'SDR', 'ISR', 'SIR', 'SAR', 'PERM', '-v6');
"""


def _matlab_copy(matlab_dir, filters_len, tmp):
    """The two MATLAB files.  For another filter length, the constant 512 is replaced."""
    for name in ("bss_eval_images.m", "bss_eval_sources.m"):
        text = open(os.path.join(matlab_dir, name), encoding="latin-1").read()
        text, n = re.subn(r"jtrue,512\)", f"jtrue,{filters_len})", text)
        assert n == 1, "expected exactly one 'jtrue,512)' in " + name
        open(os.path.join(tmp, name), "w", encoding="latin-1").write(text)


def run_matlab(case, ref, est, matlab_dir, engine="octave"):
    import scipy.io

    call = case["call"]
    fr = cases.frames(call["window"], call["hop"], ref.shape[1])
    # museval and mir_eval skip silent frames; a single frame is never skipped
    silent = cases.silent_frames(ref, est, call["window"], call["hop"]) if len(fr) > 1 else [False]
    with tempfile.TemporaryDirectory() as tmp:
        _matlab_copy(matlab_dir, call["filters_len"], tmp)
        inp, out = os.path.join(tmp, "in.mat"), os.path.join(tmp, "out.mat")
        scipy.io.savemat(
            inp,
            dict(
                ref=ref,
                est=est,
                frames=np.array([[a + 1, b] for a, b in fr], dtype=float),
                silent=np.array(silent, dtype=float),
                sources=float(call["bsseval_sources_version"]),
            ),
        )
        script = os.path.join(tmp, "run_reference.m")
        open(script, "w").write(_OCTAVE_CODE.format(mdir=tmp, inp=inp, out=out))
        if engine == "octave":
            cmd = ["octave-cli", "--no-init-file", "--quiet", script]
        else:
            cmd = ["matlab", "-batch", f"run('{script}')"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 or not os.path.exists(out):
            lines = [ln for ln in done.stderr.strip().splitlines() if ln.startswith("error")]
            return {"error": (lines[0] if lines else "the MATLAB code stopped with an error")[:200]}
        m = scipy.io.loadmat(out)
    return _pack(m["SDR"], m["ISR"], m["SIR"], m["SAR"], m["PERM"])


def run(case, impl, matlab_dir=None, engine="octave"):
    if impl != "matlab":
        importlib.import_module(MODULES[impl])  # an import error is not a result of the implementation
    ref, est = cases.signals(case)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.errstate(all="ignore"):
                if impl == "museval":
                    return run_museval(case, ref, est)
                if impl == "mir_eval":
                    return run_mir_eval(case, ref, est)
                return run_matlab(case, ref, est, matlab_dir, engine)
    except Exception as err:  # an error for this input is also a result
        return {"error": type(err).__name__}


def max_diff(a, b):
    """Largest difference in dB between two stored results.  Scores above PERFECT_DB count as equal.

    Returns inf if only one result is an error, or if the shapes or the positions of NaN differ.
    Returns zero if both results are errors.
    """
    if "error" in a or "error" in b:
        return 0.0 if ("error" in a and "error" in b) else float("inf")
    worst = 0.0
    for n in NAMES:
        x, y = np.array(a[n], dtype=float), np.array(b[n], dtype=float)
        if x.shape != y.shape or not np.array_equal(np.isnan(x), np.isnan(y)):
            return float("inf")
        both = np.minimum(x, y) > cases.PERFECT_DB
        with np.errstate(invalid="ignore"):
            d = np.abs(x - y)
        d[(x == y) | both] = 0.0
        if d.size:
            worst = max(worst, float(np.nanmax(np.nan_to_num(d, nan=0.0, posinf=np.inf))))
    return worst


def versions(matlab_dir, engine):
    import mir_eval
    import scipy

    meta = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        mir_eval=mir_eval.__version__,
    )
    try:
        from importlib.metadata import version

        meta["museval"] = version("museval")
    except Exception:
        pass
    if matlab_dir:
        meta["matlab_engine"] = engine
        if engine == "octave":
            meta["octave"] = subprocess.run(
                ["octave-cli", "--version"], capture_output=True, text=True
            ).stdout.splitlines()[0]
            blas = subprocess.run(
                ["octave-cli", "--no-init-file", "--quiet", "--eval", 'disp(version("-blas"))'],
                capture_output=True,
                text=True,
            )
            found = re.search(r"OpenBLAS [0-9.]+|MKL[^,)]*", blas.stdout)
            meta["octave_blas"] = found.group(0) if found else blas.stdout.strip()[:60]
        for name in ("bss_eval_images.m", "bss_eval_sources.m"):
            meta["sha256 " + name] = hashlib.sha256(
                open(os.path.join(matlab_dir, name), "rb").read()
            ).hexdigest()
    return meta


def load(path=REFERENCE_FILE):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--matlab-dir",
        default=os.environ.get("BSS_EVAL_MATLAB_DIR"),
        help="folder with bss_eval_images.m and bss_eval_sources.m (or set BSS_EVAL_MATLAB_DIR)",
    )
    ap.add_argument("--engine", choices=("octave", "matlab"), default="octave")
    ap.add_argument("--only", nargs="*", help="names of the cases to run (default: all)")
    ap.add_argument("--skip-large", action="store_true")
    ap.add_argument("--force", action="store_true", help="recompute results that are already stored")
    ap.add_argument(
        "--check", action="store_true", help="recompute and compare with the stored numbers, write nothing"
    )
    ap.add_argument(
        "--file", default=REFERENCE_FILE, help="file to read and write (default: tests/reference.json)"
    )
    args = ap.parse_args()

    stored = load(args.file) if os.path.exists(args.file) else {"meta": {}, "cases": {}}
    if args.matlab_dir and not shutil.which("octave-cli" if args.engine == "octave" else "matlab"):
        sys.exit(f"the {args.engine} program was not found")
    todo = [
        c
        for c in cases.CASES
        if (not args.only or c["name"] in args.only) and not (args.skip_large and c["large"])
    ]
    worst = 0.0
    for case in todo:
        ref, est = cases.signals(case)
        digest = cases.sha256(ref, est)
        entry = stored["cases"].get(case["name"])
        if (
            entry is None
            or entry["sha256"] != digest
            or entry["call"] != json.loads(json.dumps(case["call"]))
        ):
            if args.check:
                print(f"{case['name']:45s} not stored, or its signals or settings changed")
                worst = float("inf")
                continue
            entry = dict(sha256=digest, signal=case["signal"], call=case["call"], results={})
        for impl in applicable(case):
            if impl == "matlab" and not args.matlab_dir:
                continue
            if impl in entry["results"] and not (args.force or args.check):
                continue
            t0 = time.time()
            result = run(case, impl, args.matlab_dir, args.engine)
            if args.check:
                d = max_diff(result, entry["results"][impl]) if impl in entry["results"] else float("inf")
                worst = max(worst, d if case["level"] == "tight" else 0.0)
                text = f"differs from the stored result by {d:.1e} dB ({case['level']})"
            else:
                entry["results"][impl] = result
                text = "error: " + result["error"] if "error" in result else "ok"
            print(f"{case['name']:45s} {impl:8s} {text}  ({time.time() - t0:.1f} s)")
        if not args.check:
            stored["cases"][case["name"]] = entry
            stored["meta"].update(versions(args.matlab_dir, args.engine), date=time.strftime("%Y-%m-%d"))
            names = [c["name"] for c in cases.CASES]
            stored["cases"] = {n: stored["cases"][n] for n in names if n in stored["cases"]}
            with open(args.file + ".tmp", "w") as f:
                json.dump(stored, f, indent=1)
            os.replace(args.file + ".tmp", args.file)
    if args.check:
        print(f"largest difference in the tight cases: {worst:.1e} dB")
        sys.exit(0 if worst <= cases.TIGHT_TOL_DB else 1)


if __name__ == "__main__":
    main()
