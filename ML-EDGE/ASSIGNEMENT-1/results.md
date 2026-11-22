# Lab Experiment 1: Experimental Results

## Model training and conversion

| Metric | Recorded result | Source |
|---|---:|---|
| Keras model test accuracy (MNIST test set) | 97.97% | Step 1 |
| Original Keras archive size | 637,645 bytes (622.7 KiB) | Step 2 |
| Dynamic-range quantized TFLite model size | 55,960 bytes (54.6 KiB) | Step 2 |
| Compression ratio (Keras archive / TFLite file) | 11.39x | Step 2 |
| Validation accuracy after epoch 5 (training accuracy) | 98.55% (98.34%) | Step 1 |
| Keras test loss | 0.0593 | Step 7 |
| Dynamic-range TFLite test-set accuracy | 97.98% (9,798 of 10,000) | Step 7 |
| Unquantized (FP32) TFLite test-set accuracy | 97.97% (9,797 of 10,000) | Step 7 |
| Unquantized (FP32) TFLite size | 206,040 bytes (201.2 KiB), built in memory | Step 7 |
| Size ratios: Keras / FP32 TFLite; FP32 TFLite / dynamic-range | 3.09; 3.68 | Step 7 |
| FP32 TFLite inference latency | Not measured | Baseline evaluated for size and accuracy only |

## Inference benchmarks

The standalone runs (Steps 3 and 4b) and the unified run (Step 5) used the same saved MNIST image (true label: 7). Each path used one untimed warm-up and 100 timed inferences. The cloud endpoint was on localhost, not a remote host.

| Metric | Standalone edge (Step 3) | Standalone cloud (Step 4b) | Unified edge (Step 5) | Unified cloud (Step 5) |
|---|---:|---:|---:|---:|
| Mean latency (ms) | 0.0076 | 17.7325 | 0.0071 | 17.0738 |
| Median latency (ms) | 0.0075 | Not measured | 0.0068 | 15.7066 |
| p95 latency (ms) | 0.0079 | 30.6178 | 0.0079 | 29.4010 |
| Maximum latency (ms) | 0.0102 | Not measured | Not measured | Not measured |
| Throughput (inferences/s) | 132,433 | Not measured | 141,043.7 | 58.6 |
| Predicted digit | 7 | 7 | 7 | 7 |
| Confidence | 0.9996 | 0.9996 | Not printed | Not printed |

Edge latency includes copying the input tensor and executing the model. Cloud latency in this table is the full client round-trip time (RTT). "Not measured" indicates that the run did not report the statistic; no value has been inferred from a different run.

## Server compute, upload, and speedup

| Metric | Recorded result | Source |
|---|---:|---|
| Server inference latency, mean | 0.0692 ms | Step 4b |
| Server inference latency, p95 | 0.0943 ms | Step 4b |
| Mean request overhead (RTT minus server inference) | 17.6633 ms | Step 4b, paired requests |
| Network transit time alone | Not measured | Not isolated by the benchmark |
| Upload per inference (edge / cloud) | 0 / 5,687 bytes | Step 5; cloud value is the serialized JSON body |
| Cloud upload required at 30 FPS | 166.61 KiB/s | Steps 4b and 5; calculated from request-body bytes, not measured link traffic |
| Edge speedup (mean cloud RTT / mean edge latency) | 2,408.2x | Step 5, calculated before rounding the means |

The measured request overhead includes HTTP handling and serialization as well as local transport. It is not a measurement of network transit alone.

## Connectivity test with the cloud server stopped (Step 6)

| Program | Observed result |
|---|---|
| `cloud_client.py` | Failed at the health check with a connection-refused error (`WinError 10061`); no prediction; exit code 1 |
| `local_inference.py` | Completed; predicted digit 7, confidence 0.9996; exit code 0 |

Local inference in this run: mean 0.0109 ms, median 0.0108 ms, p95 0.0114 ms, maximum 0.0192 ms, throughput 91,424 inferences/s. This run demonstrates availability and is not used in the comparison tables. Server shutdown messages: Not recorded.

## Hardware

| Item | Recorded result |
|---|---|
| CPU | 13th Gen Intel(R) Core(TM) i7-13850HX |
| Physical cores | 20 |
| Logical processors | 28 |
| Installed memory | 63.6 GB |