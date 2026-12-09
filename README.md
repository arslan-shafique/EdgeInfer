# EdgeInfer

EdgeInfer is a CPU-first project for comparing pretrained DistilBERT inference in PyTorch FP32, ONNX Runtime FP32, and ONNX Runtime INT8.

The goal is to measure what changes when the same model moves from PyTorch to another runtime and then to reduced precision. The tokenizer produces input IDs and attention masks for all three backends. PyTorch serves as the FP32 reference, the ONNX export is checked against it, and the same exported graph supplies the weights for dynamic INT8 quantization. Quality, model-only latency, process memory, and operator profiling are measured separately.

| Measured result | ONNX FP32 | ONNX INT8 |
|---|---:|---:|
| Accuracy on 872 SST-2 validation reviews | 91.06% | 90.37% |
| Model artifact | 268.75 MB | 139.70 MB |
| Median batch latency | 84.96 ms | 62.09 ms |
| P95 batch latency | 143.64 ms | 146.11 ms |

Latency uses batch 1, length 64, one CPU thread, and ONNX Runtime graph optimization on an Intel Core i7-10510U. These measurements are specific to this host and workload. See the [performance report](reports/performance_report.md) for the protocol and trial variability.

INT8 reduced model size by 48% and median latency by 27% in this comparison. Accuracy fell by 0.69 percentage points, and P95 latency increased by 2.47 ms.

<img src="assets/edgeinfer-overview.jpg" width="620" alt="EdgeInfer workflow from PyTorch FP32 through ONNX FP32 to ONNX INT8, with model size, CPU latency, and SST-2 accuracy results.">

The pretrained checkpoint is [DistilBERT fine-tuned on SST-2](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) at revision `714eb0fa89d2f80546fda750413ed43d93601a13`. Labeled data comes from the validation split of [GLUE SST-2](https://huggingface.co/datasets/nyu-mll/glue). The local model weights and raw profiling traces are excluded from version control.

## 1. Set up the environment

Run from the project folder in PowerShell with a working 64-bit Python 3.12 interpreter. If `python` resolves to a Windows Store alias, use the full path to a working interpreter in the first command.

```powershell
python -m venv .venv
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
& $edgePython -m pip install -r requirements.txt -c requirements-lock.txt
& $edgePython -m pip install -e .
& $edgePython -m pip check
& $edgePython -c 'import torch, transformers, numpy, onnx, onnxruntime, onnxscript, sklearn, psutil, pytest; value=torch.tensor([1, 2], device="cpu").sum(); assert value.item() == 3; assert "CPUExecutionProvider" in onnxruntime.get_available_providers(); print("CPU sum:", value.item())'
& $edgePython -m edgeinfer.cli hardware --output results/hardware.json
```

The lock file records the installed versions from the measured environment, including packages used in earlier experiments. For recreation, install CPU PyTorch from the CPU index using its recorded version. The commands require access to the PyTorch wheel index and PyPI. A fresh dependency installation has yet to be verified.

The smoke check above was verified in the benchmark environment. On the Windows test host, the editable build succeeded after setting `TEMP` and `TMP` to a directory inside `.venv`. The evaluation workflow reads cached JSON pages directly.

### Offline hardware check

The hardware command can run from the source tree before package installation. The optional psutil fields are null until psutil is installed.

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = 'src'
& $edgePython -m edgeinfer.cli hardware --output results/hardware.json
Remove-Item Env:PYTHONPATH
```

## 2. Download the checkpoint and run inference

The official model weights are about 268 MB. From a PowerShell terminal with Hugging Face access, fetch only the files needed for CPU prediction. The command pins the model revision and stores the files in the ignored `models/` directory.

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -c 'from huggingface_hub import snapshot_download; from edgeinfer.pytorch_backend import MODEL_ID, MODEL_REVISION; snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_dir="models/distilbert-sst2", allow_patterns=["config.json", "tokenizer_config.json", "vocab.txt", "model.safetensors"])'
& $edgePython -m edgeinfer.cli predict --backend torch --text 'I loved this movie.'
& $edgePython -m edgeinfer.cli predict --backend torch --text 'I loved this movie.' --text 'Awful.'
```

The predictor loads local files only. Its JSON shows token IDs and an attention mask as `[batch, tokens]`, and two raw class scores per review as `[batch, 2]`. The largest score determines the label using the model's label map.

## 3. Export and verify ONNX FP32

After the checkpoint is available, run from the project folder:

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m edgeinfer.cli export
& $edgePython -m edgeinfer.cli inspect --model models/model_fp32.onnx
```

The export command builds a graph with dynamic batch and sequence dimensions. It checks the file and compares the PyTorch and ONNX Runtime scores for batches of 1 and 4 at sequence lengths 32 and 64 before replacing the final ONNX file. The comparison uses `rtol=1e-3` and `atol=1e-4`. The report in `results/m2_onnx_parity.json` includes shapes, scores' maximum absolute differences, and label agreement. The inspect command counts operators in the saved graph.

## 4. Quantize the ONNX model to INT8

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m edgeinfer.int8_demo
& $edgePython -m edgeinfer.cli quantize
& $edgePython -m edgeinfer.cli inspect --model models/model_int8.onnx
```

The quantizer runs ONNX shape inference, then targets MatMul with per-channel signed INT8 weights and reduced range. The original FP32 artifact remains the comparison baseline. The full-range trial changed several labels on this CPU. Reduced range was chosen after a diagnostic comparison, and the final smoke test uses the same four shapes as the FP32 export checks. Reduced range limits the integer magnitudes used by the weights while storing them in INT8.

The report in `results/m3_int8.json` records model sizes, the saved graph's operator and tensor counts, and agreement with FP32. The graph contains a mixture of precisions. Its smoke test measures agreement on a few examples. Dataset accuracy and timing are separate measurements.

## 5. Evaluate accuracy on SST-2

The Hugging Face dataset viewer serves the full GLUE SST-2 validation split as JSON. This avoids importing PyArrow. In PowerShell, download the nine pages and check their dataset revision before running the three models:

```powershell
$dataset = 'https://datasets-server.huggingface.co/rows?dataset=nyu-mll%2Fglue&config=sst2&split=validation'
$revision = 'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c'
New-Item -ItemType Directory -Force -Path '.cache/sst2' | Out-Null
$downloads = @('--silent', '--show-error', '--fail', '--location', '--write-out', '%{http_code} %header{x-revision}\n')
foreach ($offset in 0,100,200,300,400,500,600,700,800) {
    $downloads += @('--output', ".cache/sst2/page-$offset.json", "$dataset&offset=$offset&length=100")
}
$headers = & curl.exe @downloads
if ($LASTEXITCODE -ne 0 -or @($headers).Count -ne 9 -or ($headers | Where-Object { $_ -ne "200 $revision" })) {
    throw 'Unexpected SST-2 response or revision'
}
& .\.venv\Scripts\python.exe -m edgeinfer.cli evaluate
```

`results/m4_sst2.json` records the exact indices and a SHA-256 fingerprint of the concatenated page bytes. All three models use the same tokens, batch size of 16, and padded or truncated length of 64. Accuracy is the share of correct dataset labels. Macro F1 averages the two class-specific F1 scores equally. Agreement compares predictions against PyTorch on the same rows.

## 6. Benchmark CPU inference

Run with the three local model artifacts from M1–M3:

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m edgeinfer.cli benchmark
& $edgePython -m edgeinfer.cli benchmark --warmups 10 --iterations 50 --trials 3 --output results/m5_baseline
```

The default workload is one fixed review padded to 64 tokens, with one CPU thread. The benchmark tries PyTorch FP32, ONNX FP32, ONNX INT8, and ONNX FP32 with ONNX Runtime graph optimization disabled. It measures model calls after warm-up using pre-tokenized, contiguous inputs. Batch latency measures one full inference call. Throughput counts reviews per second. CSV rows contain per-trial metrics and peak process RSS. JSON contains the hardware, settings, and raw timing samples.

The scaling experiment uses quick runs with five warm-ups and 20 measurements per backend. Run these consecutively to vary one setting from the baseline:

```powershell
& $edgePython -m edgeinfer.cli benchmark --output results/m5_scaling/baseline
& $edgePython -m edgeinfer.cli benchmark --threads 2 --output results/m5_scaling/threads2
& $edgePython -m edgeinfer.cli benchmark --batch-size 4 --output results/m5_scaling/batch4
& $edgePython -m edgeinfer.cli benchmark --sequence-length 32 --output results/m5_scaling/seq32
```

Compare batch latency and reviews per second together when changing batch size. These short runs are separate from the three-trial main comparison.

## 7. Profile ONNX operators

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m edgeinfer.cli profile
```

The command profiles both ONNX artifacts on the CPU with the same fixed `[1,64]` input as the CPU benchmark. It captures ten calls in separate profiling sessions, including the first call, with graph optimization enabled. Raw traces are written to `results/traces/m6/`. The JSON and operator CSV in `results/m6_profile/` summarize complete node kernel spans. The durations are sums across kernel calls, measured in microseconds, and should be interpreted separately from wall-clock latency.

To see how the executed operators change with graph optimization disabled, use `profile --no-optimize --output results/m6_no_opt --trace-dir results/traces/m6_no_opt`.

## Optional C++ matrix multiplication benchmark

The standalone lab compares `ijk` and `ikj` over row-major FP32 data. Both calculate the same product and use the same compiler flags. In `ijk`, stepping through `k` accesses a column of the right-hand matrix with a stride of one row. In `ikj`, the inner loop walks adjacent values in that matrix and in the output row. This changes memory locality without changing the number of multiplications.

From the project root with a C++17-capable GCC toolchain:

```powershell
New-Item -ItemType Directory -Force -Path '.cache', 'results' | Out-Null
g++ -std=c++17 -O3 -Wall -Wextra -pedantic kernels/matmul.cpp -o .cache/matmul.exe
if ($LASTEXITCODE -ne 0) { throw 'C++ build failed' }
$measurement = & .\.cache\matmul.exe
if ($LASTEXITCODE -ne 0) { throw 'C++ lab failed' }
$measurement | Set-Content -Encoding utf8 results/m7_matmul.csv
```

With a portable Zig toolchain, use its `zig c++` command in place of `g++` with the same flags. A portable toolchain can be kept under `.cache`.

The program first checks a known rectangular product. It then checks each output against a double-precision reference using an absolute and relative tolerance of `1e-4`. Each kernel gets two warm-ups and seven trials per shape. Trial order alternates. The timer covers the multiplication loop. Allocations, zeroing, validation and checksum calculation happen outside the timed region. Output includes median milliseconds, approximate GFLOP/s, maximum absolute error and checksum. Verified timings require a successful local build and run.

The Windows executable was built, but Application Control blocked execution in both tested PowerShell sessions. Correctness and performance for the C++ lab await execution in an environment that permits this binary.

## Run the tests

Run the fast tests from the project directory. Run the integration tests after preparing the three local artifacts in steps 2 through 4. The integration tests use those files offline and exercise the four supported smoke-test shapes.

```powershell
$edgePython = '.\.venv\Scripts\python.exe'
& $edgePython -m pytest -q -m 'not integration'
& $edgePython -m pytest -q -m integration
& $edgePython -m edgeinfer.cli predict --text 'I loved this movie.' --text 'Awful.'
```

The integration tests check FP32 parity and verify that the INT8 model returns finite scores with the expected shapes on CPU.

## Result files

| Output | What it records |
|---|---|
| [FP32 export checks](results/m2_onnx_parity.json) | Score parity and output shapes for four input configurations |
| [INT8 model checks](results/m3_int8.json) | Quantization configuration, graph operators, and artifact sizes |
| [SST-2 evaluation](results/m4_sst2.json) | Accuracy, macro F1, and agreement on the validation split |
| [CPU timings](results/m5_baseline/timings.csv) | Per-trial latency, throughput, and peak process memory |
| [Raw benchmark samples](results/m5_baseline/metadata.json) | Timing samples, workload settings, hardware, and package versions |
| [Operator profile](results/m6_profile/operators.csv) | Aggregated ONNX operator timings |
