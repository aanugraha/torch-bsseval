# torch-bsseval

BSS Eval metrics for audio source separation in PyTorch, on GPU or CPU.

The package computes the source-to-distortion ratio (SDR), the source image-to-spatial distortion ratio (ISR), the source-to-interference ratio (SIR) and the sources-to-artifacts ratio (SAR), all in dB. With the same settings, the scores agree with three implementations: the original MATLAB toolbox [BSS Eval 3.0](https://gitlab.inria.fr/bass-db/bss_eval), [`mir_eval`](https://github.com/mir-evaluation/mir_eval) and [`museval`](https://github.com/sigsep/sigsep-mus-eval) (BSS Eval 4). You can select the settings of each implementation.

## Installation

```bash
pip install git+https://github.com/aanugraha/torch-bsseval
```

The package requires Python 3.9+, PyTorch 2.0+ and NumPy.

## Usage

```python
import torch_bsseval as bsseval

# reference, estimate: NumPy arrays or tensors of shape (n_src, n_samples, n_chan)
sdr, isr, sir, sar, permutation = bsseval.score(reference, estimate)
```

`reference` contains the reference sources, which are the true source signals. `estimate` contains the estimated sources of one separation method. Both have the same shape and must be aligned in time.

By default, `score` evaluates the whole signal with the default settings of `bss_eval_images`, the function for multichannel signals in BSS Eval 3.0 and `mir_eval`:

- It uses distortion filters of 512 taps. These filters divide the error of an estimated source into spatial distortion, interference and artifacts.
- It searches for the permutation of the estimated sources that has the highest mean SIR. `permutation[j]` is the index of the estimated source that belongs to reference source `j`.
- For each metric, it returns a NumPy array of shape `(n_src,)` with one score for each reference source.

The computation runs on the device of the tensors. For NumPy arrays, it runs on the GPU if there is one. The device must support float64, which Apple GPUs (MPS) do not.

### Settings

```python
bsseval.score(reference, estimate, criteria="sources")  # as bss_eval_sources
bsseval.score(reference, estimate, frame_length=16000, hop_length=8000, same_as="mir_eval")  # as mir_eval
bsseval.score(reference, estimate, frame_length=44100, same_as="museval")  # as museval.evaluate
```

`criteria` selects the definition of the metrics. The image of a source is its contribution to all channels of the mixture. `"images"` (default) compares the image of an estimated source with the image of the reference source, and each difference is an error. `"sources"` also accepts a filtered version of the reference source as correct, for any filter with delays of 0 to 511 samples (512 taps). The ISR is not defined for `"sources"`, and its scores are NaN.

`frame_length` and `hop_length` are in samples. Without `hop_length`, the frames do not overlap. With frames, each metric has the shape `(n_src, n_frames)`. `score` uses only the frames that are fully inside the signal. If the signal is shorter than one frame, the whole signal is one frame. With `same_as="mir_eval"`, this also applies to signals with fewer than two full frames. For frames, the default is to compute new distortion filters for each frame and not to search for the permutation. `find_permutation=True` turns the search on.

`same_as` selects the settings of one implementation: `"matlab"`, `"mir_eval"` or `"museval"`. It sets where the filters are computed, the permutation search and the diagonal loading (see [Variants of BSS Eval](#variants-of-bss-eval)). It also selects the rules for special cases, for example silent sources. It does not select the criteria, the frame length or the hop length. Arguments that you set yourself have priority. The docstring of `score` describes all arguments.

### Several estimates

To compare separation methods, put their estimates in a dictionary. One call for all estimates is faster than one call for each estimate. The result is a dictionary with the same keys:

```python
results = bsseval.score(reference, {"iva": iva, "ilrma": ilrma, "fastmnmf": fastmnmf})
results["fastmnmf"].sdr
```

### Training loss

Each metric can be a training loss. The loss is the negative metric, averaged over the sources and the batch. The inputs are batches of shape `(batch, n_src, n_samples, n_chan)`, and the estimates come first, as in the losses of PyTorch:

```python
loss = bsseval.BSSEvalLoss("sir")(estimates, references)
```

By default, the loss does not search for the permutation. `find_permutation=True` turns the search on.

### Functions of `mir_eval` and `museval`

The package also has functions with the same names and arguments as the original functions:

- from `mir_eval.separation`: `bss_eval_images`, `bss_eval_sources`, `bss_eval_images_framewise` and `bss_eval_sources_framewise`
- from `museval`: `evaluate` and `bss_eval` (`museval.metrics.bss_eval`)

## Variants of BSS Eval

Scores from different implementations of BSS Eval are not always comparable, because their default settings are different. This table shows the defaults of BSS Eval 3.0, `mir_eval` 0.8.2 and `museval` 0.4.1:

| | BSS Eval 3.0 (MATLAB) | `mir_eval` | `mir_eval` (`_framewise` functions) | `museval` (BSS Eval 4) |
|---|---|---|---|---|
| Filters computed on | whole signal | whole signal | each frame | whole signal |
| Scores computed on | whole signal | whole signal | each frame | each frame |
| Frame length / hop length | – | – | 30 s / 15 s | 1 s / 1 s (`evaluate`), 2 s / 1.5 s (`bss_eval`) |
| Permutation search | yes | yes | no | no |
| Diagonal loading | none | none | none | float64 epsilon |
| Silent source | no check: scores can be 0 dB, infinite or NaN | error | NaN for all sources in the frame (ISR: no defined value) | NaN for all sources in the frame |

- **Filters and scores:** each metric is the ratio in dB of the energy of a wanted signal to the energy of an error. The distortion filters separate the errors. With `criteria="sources"`, the spatial distortion does not count as an error. `museval` computes one set of filters on the whole signal and uses it in all frames. The `_framewise` functions compute new filters for each frame, and these filters can follow changes over time.
- **Frame lengths:** the implementations define them in samples. The times in the table are for a sample rate of 44.1 kHz.
- **Diagonal loading:** this small value is added to the diagonal of the linear system that gives the filters.
- **Silent source:** a reference source or an estimated source for which the sum of the channels is zero at all samples. If a source is silent in the whole signal, `mir_eval` and `museval` always give an error. Without `same_as="matlab"`, `score` also gives an error in this case, and NaN for all metrics in frames with a silent source.

The package does not include `bss_eval_mix` or the decomposition functions of BSS Eval 2.1 (for example, with a noise term or with time-varying gains).

### Report your settings

When you report scores, also report these settings:

- the implementation, the criteria (images or sources) and the sample rate
- the filter length, and if the filters are computed on the whole signal or on each frame
- the frame length and the hop length
- the permutation search and the diagonal loading
- the numerical precision of the signals
- the rules for silent sources and for the last samples that do not fill a frame
- how you combine the scores of all frames and sources, and how you treat NaN scores (`museval` users usually report the median over frames)

## Accuracy

The package computes all scores in float64. In the tests, scores up to 100 dB agree with the three implementations within 10⁻⁸ dB, unless the linear system below is nearly singular. Rounding errors have more effect on higher scores, because the error energy in the ratio is then very small. If the exact score is infinite, the computed score can be a large finite value, for example 300 dB. If this occurs in the permutation search, the selected permutation can be different from that of another implementation.

All metrics need the distortion filters, except the SDR of `criteria="images"`. These filters are the solution of a linear system. The system is nearly singular if the channels of the reference and their delayed copies are nearly linearly dependent. This occurs, for example, if multichannel signals have room impulse responses that are shorter than the filters, or if upsampling left an empty frequency band. In these cases, all implementations lose accuracy, and the scores of two implementations can differ by more than 1 dB.

The package gives a warning when it detects such a system. The metrics that need the filters can then be meaningless, and the computation takes longer. The absence of a warning does not guarantee accurate scores.

If an estimated source contains NaN or infinite samples, its scores are NaN, and the result of a permutation search has no meaning. If the filters are computed on each frame, this applies only to the frames with such samples.

## Speed

This table shows the time in seconds for 3 sources of reverberant speech (10 s at 16 kHz). `score` has its default settings, and `mir_eval` runs `bss_eval_images` without the permutation search, which is faster than its default. The GPU is an NVIDIA RTX A6000. The CPU is an Intel Xeon W-2145 with 8 threads.

| Channels | `score` on GPU, 1 estimate | `score` on GPU, 13 estimates in one call | `score` on CPU, 1 estimate | `mir_eval` on CPU, 1 estimate |
|---|---|---|---|---|
| 4 | 0.14 | 0.26 | 0.39 | 6.4 |
| 5 | 0.15 | 0.35 | 0.54 | 9.9 |
| 8 | 0.23 | 0.69 | 1.04 | 26.9 |

`benchmark.py` measures the time of this package for noise signals of any size.

## Development

```bash
pip install -e ".[test]" && pytest
python benchmark.py 4 7 10  # sources, channels, seconds
```

The tests compare the package with stored results of the three implementations. The results of BSS Eval 3.0 come from its MATLAB code in GNU Octave. `tests/references.py` explains how to compute all results again.

## Acknowledgements

The code in this repository was written and audited by Anthropic's Claude and OpenAI's Codex.

The metrics themselves are the work of the authors of BSS Eval. This package follows BSS Eval 3.0 by Emmanuel Vincent, `mir_eval` and `museval`. Please cite the original papers:

- E. Vincent, R. Gribonval, and C. Févotte, "Performance measurement in blind audio source separation," *IEEE Trans. Audio, Speech, Lang. Process.*, 14(4), 2006.
- E. Vincent, H. Sawada, P. Bofill, S. Makino, and J. P. Rosca, "First stereo audio source separation evaluation campaign: Data, algorithms and results," *Proc. ICA*, 2007.
- E. Vincent et al., "The signal separation evaluation campaign (2007–2010): Achievements and remaining challenges," *Signal Processing*, 92(8), 2012.
- F.-R. Stöter, A. Liutkus, and N. Ito, "The 2018 signal separation evaluation campaign," *Proc. LVA/ICA*, 2018.

## License

[MIT](LICENSE)
