# Project 7 follow-up protocol

The follow-up adds an eight-circuit comparison against published placer results, an evaluation on the eight original PEKO-MS benchmarks, and a three-seed experiment on adaptec1 and bigblue1. The [English technical report](placement_report.md) explains the comparisons and limitations.

## PEKO-MS

From the [original Project 7 archive](https://github.com/Motosuko/project7-flowmatching-placement/releases/tag/project7-colab-archive), download `Project7_Official_Complete.zip` and extract `checkpoints/medium_hybrid/best.pt` to `work/original-medium.pt`. The evaluated checkpoint SHA-256 is `77845138dc5c0991d5b98e59d6a35574f58fa5bc15299c8380d6282d7d9bbcb0`.

```bash
python -m pip install -r requirements_colab.txt
python -m scripts.prepare_peko --work_dir work
python -m scripts.evaluate_peko --work_dir work --checkpoint work/original-medium.pt
```

The preparation script retrieves the author archive at a pinned revision and keeps the original reference placements. Perl must be on the executable path. Use `--designs newblue1` to run a single-circuit check. Output is written under `work/peko-geometry`. The independent legality check uses each design's SCL geometry, and the official Perl HPWL script measures the same wirelength objective on both generated and supplied placements. The target-density column records the upstream target as metadata.

## Three seeds and Euler resolution

```bash
python -m scripts.robustness --work_dir work --device cpu
python -m scripts.robustness --work_dir work --device cuda
```

Run the CUDA command inside a GPU runtime. Defaults are seeds 7, 17 and 27, Small / Pure and Medium / Hybrid, and 1,200 optimizer updates per model. The run evaluates 12 steps for each seed. With the seed-7 Medium / Hybrid checkpoint and the same start, it also evaluates 32 and 64 steps. Use `--stage train` and `--stage evaluate` to run the two phases independently. Evaluation executes on CPU in both cases. Each score is checked against the random layout from the same design, seed and runtime.

For the same-Colab-host timing check, run each of the following commands sequentially. Timing includes validation and checkpoint writes.

```bash
python -m scripts.robustness --work_dir work --device cuda --stage train --train-steps 300 --seeds 7 --methods medium_hybrid
python -m scripts.robustness --work_dir work --device cpu --stage train --train-steps 300 --seeds 7 --methods medium_hybrid
```

## Colab access

The remote MCP endpoint returned HTTP 403 for `list_runtimes` under the authorized Google account. The service required a quota project for those credentials. The T4 trial used the authorized Google Colab CLI. [MCP reference](https://developers.google.com/colab/api/reference/mcp) and [Google Cloud quota project documentation](https://docs.cloud.google.com/docs/authentication/troubleshoot-adc).
