"""Test signals and test cases.

The signals of the test cases are made from integers only (integer noise and
integer filters).  In float64, sums of products of these integers have no
rounding errors, so the signals are bitwise identical on all computers.  The
SHA-256 hash of each pair of signals is stored with the reference results, and
the tests check it.

A case is a dictionary:

    name     unique name
    signal   arguments of ``make_signals``
    call     arguments of ``bss_eval`` (names of museval)
    level    "tight"     The three implementations agree within rounding errors,
                         and this package must agree with them.
             "loose"     The correlation matrix is singular or nearly singular,
                         and the result depends on rounding errors.  ``tol`` has
                         the tolerance of each metric.
             "ill-posed" A frame has fewer samples than unknowns, so each
                         estimate is fitted perfectly.  The SIR, the SAR and the
                         permutation depend on rounding errors.  The scores are
                         compared with a dense least-squares solution.
    tol      tolerances in dB for the "loose" cases
    large    True for cases with a long computation time (``-m "not large"`` skips them)
    loading_matters
             True if the signals are so small that the diagonal loading of
             museval changes the result.  museval then differs from the MATLAB
             code and mir_eval.
"""

import hashlib

import numpy as np

INF = float("inf")
TIGHT_TOL_DB = 1e-8
#: Above this value, the error consists of rounding errors.  The stored results have no finite scores
#: between 110 dB and this value.
PERFECT_DB = 150.0


def _randint(rng, low, high, size):
    return rng.randint(low, high + 1, size=size, dtype=np.int64)


def make_signals(
    n_src,
    n_chan,
    n_smp,
    seed=0,
    mix="long",
    est="mixed",
    shuffle=True,
    silence=(),
    zero_channel=None,
    opposite=None,
    dc=0,
    scale=-30,
):
    """Return ``(reference, estimate)``, float64 arrays of shape (n_src, n_smp, n_chan).

    mix    "long"     mixing filters of 2400 taps, much longer than the 512 taps of BSS Eval
           "short"    mixing filters of 48 taps: short filters relate the channels of a
                      source, so that the correlation matrix is singular
           "instant"  one tap: the channels of a source are scaled copies
    est    "mixed"    filtered reference source + other sources + noise
           "perfect"  the references themselves
           "scaled"   three times the references
           "close"    the references plus very little noise, for scores near 100 dB
           "noise"    integer noise, with its range set by the level of the references
           ("delayed", d)  the references delayed by d samples (d < 0: advanced), plus noise
    shuffle        the order of the estimates is different from that of the references
    silence        tuples (which, source, start, stop) of zero samples, with which = "ref" or "est"
    zero_channel   (source, channel) of the references set to zero
    opposite       source whose second reference channel is the negative first channel
    dc             integer offset added to every signal
    scale          the integer signals are multiplied by 2 ** scale
    """
    rng = np.random.RandomState(seed)
    pre = 64
    sources = []
    for _ in range(n_src):
        color = _randint(rng, -4, 4, 6)
        color[0] = 8
        sources.append(np.convolve(_randint(rng, -1000, 1000, n_smp + pre), color)[: n_smp + pre])
    n_tap = {"long": 2400, "short": 48, "instant": 1}[mix]
    base = np.zeros((n_src, n_smp, n_chan), dtype=np.int64)
    for j in range(n_src):
        for c in range(n_chan):
            h = _randint(rng, -64, 64, n_tap)
            h = np.sign(h) * (np.abs(h) >> (np.arange(n_tap) // 400))  # halves every 400 taps
            h[0] = 64 - 8 * c
            base[j, :, c] = np.convolve(sources[j], h)[pre : pre + n_smp]
    if zero_channel is not None:
        base[zero_channel[0], :, zero_channel[1]] = 0
    if opposite is not None:
        base[opposite, :, 1] = -base[opposite, :, 0]
    for which, j, a, b in silence:
        if which == "ref":
            base[j, a:b] = 0
    ref = 128 * base

    level = int(np.abs(ref).max())

    def noise(amount):
        return _randint(rng, -(level // amount), level // amount, (n_src, n_smp, n_chan))

    if est == "mixed":  # gain close to 1, a 12-tap filter, the other sources 16 dB down, noise
        out = np.zeros_like(ref)
        for j in range(n_src):
            for c in range(n_chan):
                g = _randint(rng, -8, 8, 12)
                g[0] = 32
                out[j, :, c] = 4 * np.convolve(base[j, :, c], g)[:n_smp]
                for i in range(n_src):
                    if i != j:
                        out[j, :, c] += 20 * base[i, :, (c + 1) % n_chan]
        out += noise(40)
    elif est == "perfect":
        out = ref.copy()
    elif est == "scaled":
        out = 3 * ref
    elif est == "close":
        out = ref + noise(200000)
    elif est == "noise":
        out = noise(1)
    elif est[0] == "delayed":
        d = est[1]
        out = np.zeros_like(ref)
        if d >= 0:
            out[:, d:] = ref[:, : n_smp - d]
        else:
            out[:, :d] = ref[:, -d:]
        out += noise(40)
    else:
        raise ValueError(est)
    if shuffle and n_src > 1:
        out = out[np.roll(np.arange(n_src), 1)]
    for which, j, a, b in silence:
        if which == "est":
            out[j, a:b] = 0
    ref, out = ref + dc, out + dc
    return ref * 2.0**scale, out * 2.0**scale


def signals(case):
    return make_signals(**case["signal"])


def sha256(ref, est):
    return hashlib.sha256(ref.tobytes() + est.tobytes()).hexdigest()


def frames(window, hop, length):
    """The frames of museval, computed without the package."""
    n = int(np.floor((length - window + hop) / hop)) if window < length else 1
    out = []
    for t in range(n):
        start = t * hop
        start = 0 if not np.isfinite(start) else start
        stop = min(t * hop + window if t else window, length)
        stop = length if not np.isfinite(stop) else stop
        out.append((int(np.floor(start)), int(np.floor(stop))))
    return out


def silent_frames(ref, est, window, hop):
    """Frames in which museval gives NaN: the sum of the channels of a source is zero at all samples."""

    def any_silent(x):
        return bool(np.any(np.all(np.sum(x, axis=2) == 0, axis=1)))

    return [any_silent(ref[:, a:b]) or any_silent(est[:, a:b]) for a, b in frames(window, hop, ref.shape[1])]


# ---------------------------------------------------------------------------
# test cases
# ---------------------------------------------------------------------------
CASES = []
#: Tolerances in dB of the "loose" cases.  Nearly singular: similar numbers of unknowns and samples.
#: Singular: the matrix has no inverse, and each solver returns one of many solutions.
NEARLY_SINGULAR = dict(sdr=1e-8, isr=1e-5, sir=1e-5, sar=1e-5)
SINGULAR = dict(sdr=1e-8, isr=1e-2, sir=1e-2, sar=1e-2)


def _add(name, signal, level="tight", tol=None, large=False, loading_matters=False, **call):
    full = dict(
        window=INF,
        hop=INF,
        compute_permutation=True,
        filters_len=512,
        framewise_filters=True,
        bsseval_sources_version=False,
    )
    full.update(call)
    assert name not in [c["name"] for c in CASES], name
    CASES.append(
        dict(
            name=name,
            signal=signal,
            call=full,
            level=level,
            tol=tol,
            large=large,
            loading_matters=loading_matters,
        )
    )


def _sig(n_src, n_chan, n_smp, **more):
    return dict(n_src=n_src, n_chan=n_chan, n_smp=n_smp, **more)


# 1. BSS Eval 3 for images on the whole signal, 512 taps: sizes
for S, C, T in [
    (1, 1, 3000),
    (1, 2, 3000),
    (2, 1, 3000),
    (2, 2, 4000),
    (3, 1, 4000),
    (3, 2, 5000),
    (2, 3, 5000),
    (4, 1, 5000),
    (4, 2, 8000),
    (2, 7, 20000),
    (3, 4, 20000),
]:
    _add(f"images/{S}src_{C}ch", _sig(S, C, T, seed=S * 10 + C))
_add("images/4src_4ch", _sig(4, 4, 30000, seed=44), large=True)
_add("images/4src_7ch", _sig(4, 7, 48000, seed=47), large=True)
for seed in (101, 102, 103):
    _add(f"images/2src_2ch_seed{seed}", _sig(2, 2, 4000, seed=seed))
_add("images/no_permutation", _sig(3, 2, 5000, seed=5, shuffle=False), compute_permutation=False)
_add("images/no_permutation_wrong_order", _sig(3, 2, 5000, seed=5), compute_permutation=False)

# 2. the same function, special signals
_add("edge/perfect_estimate", _sig(2, 2, 4000, seed=1, est="perfect", shuffle=False))
_add("edge/perfect_estimate_permuted", _sig(3, 1, 4000, seed=2, est="perfect"))
_add("edge/scaled_estimate", _sig(2, 2, 4000, seed=3, est="scaled"))
_add("edge/close_estimate", _sig(2, 2, 4000, seed=5, est="close"))
_add("edge/noise_estimate", _sig(2, 2, 4000, seed=4, est="noise"))
for d in (1, 511, 512, -1):
    _add(f"edge/delay_{d}", _sig(2, 1, 4000, seed=6, est=("delayed", d)))
_add("edge/delay_100_stereo", _sig(1, 2, 4000, seed=7, est=("delayed", 100)))
_add("edge/dc_offset", _sig(2, 2, 4000, seed=8, dc=3000000))
_add("edge/amplitude_1e-4", _sig(2, 2, 4000, seed=9, scale=-43))
_add("edge/amplitude_1e-9", _sig(2, 2, 4000, seed=9, scale=-60), loading_matters=True)
_add("edge/amplitude_1e9", _sig(2, 2, 4000, seed=9, scale=0))
_add("edge/fft_size_power_of_two", _sig(2, 1, 4096 - 511, seed=10))
_add("edge/fft_size_power_of_two_plus_1", _sig(2, 1, 4096 - 510, seed=10))
_add("edge/odd_length", _sig(2, 2, 3333, seed=11))
_add("edge/shorter_than_filter", _sig(1, 1, 300, seed=12))
_add("edge/as_long_as_filter", _sig(1, 1, 512, seed=12))
_add("edge/two_samples", _sig(1, 1, 2, seed=12, mix="instant"))
_add("edge/one_sample", _sig(1, 1, 1, seed=12, mix="instant"))
_add("edge/just_enough_samples", _sig(2, 1, 513, seed=13))
_add("edge/barely_enough_samples", _sig(3, 4, 8000, seed=34), level="loose", tol=NEARLY_SINGULAR)
_add("edge/too_few_samples", _sig(2, 1, 400, seed=13), level="loose", tol=SINGULAR)
_add("edge/short_mixing_filters", _sig(2, 2, 4000, seed=14, mix="short"), level="loose", tol=SINGULAR)
_add("edge/short_mixing_filters_3src", _sig(3, 2, 5000, seed=15, mix="short"), level="loose", tol=SINGULAR)
_add("edge/instantaneous_mixing", _sig(2, 2, 4000, seed=16, mix="instant"), level="loose", tol=SINGULAR)
_add(
    "edge/zero_reference_channel", _sig(2, 2, 4000, seed=17, zero_channel=(1, 0)), level="loose", tol=SINGULAR
)
_add("edge/silent_reference", _sig(2, 2, 2000, seed=18, silence=(("ref", 1, 0, 2000),)))
_add("edge/silent_estimate", _sig(2, 2, 2000, seed=18, silence=(("est", 0, 0, 2000),)))
_add("edge/channels_cancel", _sig(2, 2, 2000, seed=19, opposite=0))

# 3. other filter lengths (museval's ``filters_len``; in the MATLAB code the constant 512)
for L in (1, 2, 3, 16, 129, 700):
    _add(f"filters_len/{L}", _sig(2, 2, 3000, seed=20 + L % 7), filters_len=L)
_add("filters_len/32_short_mixing", _sig(2, 2, 3000, seed=27, mix="short"), filters_len=32)
_add(
    "filters_len/64_short_mixing",
    _sig(2, 2, 3000, seed=27, mix="short"),
    filters_len=64,
    level="loose",
    tol=SINGULAR,
)

# 4. BSS Eval 3 for sources (mono for the MATLAB code and mir_eval, all channel numbers for museval)
for S, T in [(1, 3000), (2, 3000), (3, 4000), (4, 5000)]:
    _add(f"sources/{S}src", _sig(S, 1, T, seed=30 + S), bsseval_sources_version=True)
_add("sources/perfect_estimate", _sig(2, 1, 3000, seed=35, est="perfect"), bsseval_sources_version=True)
_add("sources/delay_100", _sig(2, 1, 3000, seed=36, est=("delayed", 100)), bsseval_sources_version=True)
_add(
    "sources/no_permutation",
    _sig(2, 1, 3000, seed=37, shuffle=False),
    bsseval_sources_version=True,
    compute_permutation=False,
)
_add("sources/2src_2ch", _sig(2, 2, 4000, seed=38), bsseval_sources_version=True)
_add("sources/filters_len_64", _sig(3, 1, 3000, seed=39), bsseval_sources_version=True, filters_len=64)

# 5. frames, with filters for each frame (BSS Eval 3) and for the whole signal (BSS Eval 4)
_frame_signal = _sig(2, 2, 6000, seed=40)
_windows = [
    (2000, 2000),
    (2000, 1000),
    (2000, 3000),
    (1500.5, 700.25),
    (6000, 1000),
    (6001, 1000),
    (5999, 1),
    (INF, INF),
    (7000, 100),
    (50, 1500),
    (64, 1489),
    (1000, 5000),
]
for framewise, tag in ((True, "v3"), (False, "v4")):
    for w, h in _windows:
        # with filters for each frame, a frame shorter than the filters has too few samples
        level = "ill-posed" if framewise and w <= 64 else "tight"
        _add(
            f"frames_{tag}/window_{w}_hop_{h}",
            _frame_signal,
            window=w,
            hop=h,
            filters_len=64,
            framewise_filters=framewise,
            level=level,
        )
    _add(
        f"frames_{tag}/512_taps",
        _sig(2, 2, 9000, seed=41),
        window=3000,
        hop=2000,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/512_taps_3src_1ch",
        _sig(3, 1, 9000, seed=42),
        window=4000,
        hop=2500,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/no_permutation",
        _sig(2, 2, 6000, seed=43, shuffle=False),
        window=2000,
        hop=1500,
        filters_len=64,
        framewise_filters=framewise,
        compute_permutation=False,
    )
    _add(
        f"frames_{tag}/sources_criteria",
        _sig(3, 1, 6000, seed=44),
        window=2000,
        hop=1500,
        filters_len=64,
        framewise_filters=framewise,
        bsseval_sources_version=True,
    )
    _add(
        f"frames_{tag}/sources_criteria_stereo",
        _sig(2, 2, 6000, seed=45),
        window=2000,
        hop=1500,
        filters_len=64,
        framewise_filters=framewise,
        bsseval_sources_version=True,
        compute_permutation=False,
    )
    _add(
        f"frames_{tag}/silent_reference_frame",
        _sig(2, 2, 6000, seed=46, silence=(("ref", 0, 2000, 4000),)),
        window=2000,
        hop=2000,
        filters_len=64,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/silent_estimate_frame",
        _sig(2, 2, 6000, seed=47, silence=(("est", 1, 1000, 3500),)),
        window=1000,
        hop=500,
        filters_len=64,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/silent_frame_no_permutation",
        _sig(2, 1, 6000, seed=48, shuffle=False, silence=(("ref", 1, 0, 2500),)),
        window=1000,
        hop=1000,
        filters_len=64,
        framewise_filters=framewise,
        compute_permutation=False,
    )
    _add(
        f"frames_{tag}/partly_silent_frame",
        _sig(2, 2, 6000, seed=49, silence=(("ref", 0, 2500, 3500),)),
        window=2000,
        hop=2000,
        filters_len=64,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/all_frames_silent_but_one",
        _sig(2, 1, 6000, seed=50, silence=(("est", 0, 0, 5000),)),
        window=1000,
        hop=1000,
        filters_len=64,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/window_shorter_than_filter_512",
        _sig(1, 2, 4000, seed=51),
        window=300,
        hop=1200,
        framewise_filters=framewise,
        level="loose" if framewise else "tight",
        tol=SINGULAR if framewise else None,
    )
    _add(
        f"frames_{tag}/window_shorter_than_filter_512_mono",
        _sig(1, 1, 4000, seed=51),
        window=300,
        hop=1200,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/perfect_estimate",
        _sig(2, 2, 6000, seed=52, est="perfect"),
        window=2000,
        hop=2000,
        filters_len=64,
        framewise_filters=framewise,
    )
    _add(
        f"frames_{tag}/4src_permutation",
        _sig(4, 1, 8000, seed=53),
        window=3000,
        hop=2500,
        filters_len=64,
        framewise_filters=framewise,
    )
_add(
    "frames_v4/museval_defaults",
    _sig(2, 2, 6000, seed=54),
    window=2 * 44100,
    hop=1.5 * 44100,
    framewise_filters=False,
)
_add(
    "frames_v4/musdb_like",
    _sig(4, 2, 12000, seed=55, shuffle=False),
    window=4000,
    hop=4000,
    framewise_filters=False,
    compute_permutation=False,
)

# 6. random settings (with a fixed seed)
_rng = np.random.RandomState(2026)
for _i in range(40):
    S, C = int(_rng.randint(1, 5)), int(_rng.randint(1, 4))
    L = int(_rng.choice([4, 8, 32, 64, 100]))
    framewise = bool(_rng.randint(2))
    T = int(_rng.randint(4 * S * C * L + 1000, 4 * S * C * L + 5000))
    w = float(_rng.randint(2 * S * C * L + 200, T + 500)) + float(_rng.choice([0.0, 0.0, 0.5]))
    h = float(_rng.randint(100, max(101, int(w * _rng.choice([0.5, 1.0, 2.0]))))) + float(
        _rng.choice([0.0, 0.0, 0.25])
    )
    silence = ()
    if _rng.randint(4) == 0:
        a = int(_rng.randint(0, T - 500))
        silence = (
            (str(_rng.choice(["ref", "est"])), int(_rng.randint(S)), a, a + int(_rng.randint(500, T))),
        )
    _add(
        f"random/{_i:02d}",
        _sig(S, C, T, seed=1000 + _i, shuffle=bool(_rng.randint(2)), silence=silence),
        window=w,
        hop=h,
        filters_len=L,
        framewise_filters=framewise,
        compute_permutation=bool(_rng.randint(3)),
        bsseval_sources_version=bool(_rng.randint(4) == 0),
    )

BY_NAME = {c["name"]: c for c in CASES}


def array_signals(n_chan, slope, n_src=2, n_smp=4000, seed=0):
    """Sources in a room, recorded with an array of a few centimeters: (reference, estimate).

    Far above 500 Hz, the spectrum of the sources decreases by about 6 * slope dB per
    octave (16 kHz sample rate).
    """
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(2 * n_smp, 1 / 16000)
    ref = np.zeros((n_src, n_smp, n_chan))
    for image in ref:
        source = np.fft.rfft(rng.normal(size=2 * n_smp)) / (1 + (f / 500) ** slope)
        for i in range(60):  # one plane wave for each reflection
            delays = 0.001 + 0.0005 * i * rng.random() + rng.uniform(-1e-4, 1e-4, n_chan)  # s
            wave = rng.normal() * 0.9**i * source[:, None] * np.exp(-2j * np.pi * f[:, None] * delays)
            image += np.fft.irfft(wave, axis=0)[:n_smp]
    ref /= np.abs(ref).max()
    return ref, 0.9 * ref + 0.1 * ref[::-1] + 0.01 * np.abs(ref)


def delayed(x, L):
    """The channels of x (T, C) with delays of 0 .. L - 1 samples, (T + L - 1, C * L)."""
    T, C = x.shape
    out = np.zeros((T + L - 1, C, L))
    for c in range(C):
        for a in range(L):
            out[a : a + T, c, a] = x[:, c]
    return out.reshape(T + L - 1, C * L)


def direct(ref, est, L, sources=False):
    """The metrics from their definitions, with projections from a dense least-squares solution."""
    S = len(ref)

    def project(A, y):
        A = A / np.linalg.norm(A, axis=0).clip(1e-300)
        return A @ np.linalg.lstsq(A, y, rcond=1e-13)[0]

    def db(a, b):
        with np.errstate(divide="ignore"):
            return 10 * np.log10(np.sum(a**2) / np.sum(b**2))

    own = [delayed(r, L) for r in ref]
    out = np.zeros((4, S))
    for j in range(S):
        s, e = (np.pad(x[j], ((0, L - 1), (0, 0))) for x in (ref, est))
        p, q = project(own[j], e), project(np.concatenate(own, axis=1), e)
        out[:, j] = (
            (db(p, e - p), np.nan, db(p, q - p), db(q, e - q))
            if sources
            else (db(s, e - s), db(s, p - s), db(p, q - p), db(q, e - q))
        )
    return out
