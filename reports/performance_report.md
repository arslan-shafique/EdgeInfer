# EdgeInfer CPU baseline

Measured on the Intel Core i7-10510U Windows x64 host, with 4 physical cores and 8 logical CPUs. Each run requested one intra-op thread and one inter-op thread. ONNX Runtime used its CPU execution provider and sequential execution. Runtime and model versions are recorded in `results/m5_baseline/metadata.json`.

## Results

The workload was one fixed review padded to 64 tokens. Each configuration ran in a fresh process for each of three trials. Each trial ran 10 warm-ups and 50 timed calls. The table pools the 150 timed calls per configuration. Peak RSS is the maximum lifetime peak working set across the three processes. Model setup and tokenization are outside the latency measurements.

| Configuration | Mean ms | Median ms | P95 ms | Reviews/s | File MB | Peak RSS MB | SST-2 accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 106.93 | 92.52 | 179.79 | 9.35 | 267.83 | 648.29 | 91.06% |
| ONNX FP32, optimization enabled | 94.36 | 84.96 | 143.64 | 10.60 | 268.75 | 426.30 | 91.06% |
| ONNX INT8, optimization enabled | 79.13 | 62.09 | 146.11 | 12.64 | 139.70 | 298.09 | 90.37% |
| ONNX FP32, optimization disabled | 97.10 | 90.12 | 163.58 | 10.30 | 268.75 | 426.25 | — |

The accuracy column comes from the separate 872-row GLUE SST-2 validation run in `results/m4_sst2.json`. The disabled-optimization configuration was timed only. File sizes use decimal MB and count weights and any required graph files. Peak RSS includes imports, setup, weights, inputs and inference buffers.

## Interpretation

- With graph optimization enabled in both ONNX sessions, INT8 achieved a 1.37× pooled median speedup, about 19% higher pooled throughput, and a 48.02% smaller artifact. Accuracy fell by 0.69 percentage points on SST-2.
- INT8 P95 was slightly higher than ONNX FP32. INT8 median latencies for the three trials were 58.47, 57.15 and 116.12 ms. The matching FP32 medians were 83.51, 80.23 and 109.09 ms. INT8 was slower in trial 3.
- ONNX FP32 graph optimization lowered the pooled median from 90.12 to 84.96 ms. It was faster in trial 1 and slower in trials 2 and 3. The results do not establish a consistent benefit under these conditions.
- Trial order rotated, but power, temperature, frequency and background load were not instrumented. Results apply to this host and workload.

Reproduce using the [CPU benchmark commands](../README.md#6-benchmark-cpu-inference). Per-trial metrics and raw samples are in `results/m5_baseline/`. A separate quick run is in `results/m5_quick/`.

## CPU scaling spot checks

The cases below use a fresh quick baseline. Each configuration ran one trial with five warm-ups and 20 timed calls per backend. The models used the same fixed review, repeated for batch four. The table shows the optimized ONNX sessions. PyTorch and ONNX FP32 with optimization disabled are included in the CSVs under `results/m5_scaling/`.

| Case | Batch | Length | Threads | FP32 median ms | FP32 reviews/s | INT8 median ms | INT8 reviews/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1 | 64 | 1 | 87.52 | 10.22 | 60.21 | 16.48 |
| Two threads | 1 | 64 | 2 | 47.15 | 20.63 | 33.47 | 29.46 |
| Batch four | 4 | 64 | 1 | 394.72 | 9.99 | 247.64 | 15.41 |
| Shorter input | 1 | 32 | 1 | 51.62 | 17.39 | 34.34 | 27.57 |

Both ONNX models had lower median latency with two requested threads and with shorter inputs. Batch four increased latency per call and gave slightly lower aggregate throughput for both in this run. One trial per case shows how these settings behaved in this run. Repeated trials with stable power and background load would help establish how reliably the differences recur.

## Operator profiling

Each ONNX model ran ten calls on the same fixed batch of one review padded to 64 tokens used in the CPU benchmark. These were separate ONNX Runtime 1.32.0 CPU sessions with one thread and graph optimization enabled. The trace includes the first call. Times below are sums of complete node kernel spans across all ten calls. Session, fence, and wrapper durations were excluded.

| Model | Operator | Calls | Summed kernel ms | Share of summed kernel time |
|---|---|---:|---:|---:|
| FP32 | MatMul | 420 | 1,118.74 | 83.0% |
| FP32 | SkipLayerNormalization | 120 | 76.90 | 5.7% |
| INT8 | DynamicQuantizeMatMul | 200 | 507.27 | 57.9% |
| INT8 | MatMulIntegerToFloat | 180 | 175.46 | 20.0% |

The FP32 graph had 311 saved nodes and 280 distinct nodes executed in this trace. INT8 had 453 saved nodes and 263 distinct nodes executed. The traces include fused operators such as SkipLayerNormalization. A saved graph node count can differ from the number of distinct optimized nodes executed.

Matrix multiplication is the first place to investigate under this workload. A controlled follow-up is to profile the same models and inputs with graph optimization disabled, then check which fused operators disappear. To measure the latency effect, repeat the separate benchmark with profiling disabled. The trace contains no hardware counters to determine whether the operators are limited by memory traffic or computation. Summed kernel times are not end-to-end inference latency.

## Verification limits

The standalone C++ matrix multiplication lab built on Windows. Application Control prevented execution in both tested sessions, leaving C++ correctness and performance unmeasured. These CPU results characterize the Python and ONNX workflows using the existing local environment and model artifacts. A clean dependency installation has yet to be verified.
