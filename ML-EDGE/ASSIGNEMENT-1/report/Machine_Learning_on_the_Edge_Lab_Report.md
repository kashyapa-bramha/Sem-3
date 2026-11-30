# LAB EXPERIMENT 1

## Build → Convert → Deploy → Compare: The Foundations of Edge AI

**Birla Institute of Technology & Science, Pilani**
**Work Integrated Learning Programmes Division**

| Field              | Details                                                                                                                                        |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| Student Name       | Karthik S Kashyap                                                                                                                              |
| BITS ID            | 2025AA05388                                                                                                                                    |
| Course             | AIML ZG535 / AML ZC421 — Machine Learning on the Edge                                                                                         |
| Lab Assignment     | Lab Assignment 1 — Module 1                                                                                                                   |
| Experiment         | Experiment 1 (EC-1)                                                                                                                            |
| Lab Duration       | 90–120 minutes                                                                                                                                |
| Date of Experiment | 28 Nov 2026                                                                                                                                    |
| Tools Used         | Python 3.12.10, TensorFlow 2.21.0, TensorFlow Lite, FastAPI 0.165.0, Uvicorn 0.54.0, Requests 2.34.2, NumPy 2.5.5, Edge Impulse Studio, Netron |
| Lab Type           | Build → Convert → Deploy → Measure → Compare                                                                                               |

---

# 1. Introduction

Edge AI runs machine-learning inference on or near the device that collects the data [2]. Cloud AI sends input data to a remote service for processing. The choice affects response time, bandwidth, privacy exposure, connectivity requirements, and the compute resources available to the model.

This experiment follows the assignment's Build → Convert → Deploy → Compare workflow using two models. Task 1 trains a compact convolutional neural network (CNN) on MNIST, converts it to TensorFlow Lite (TFLite), and measures local inference against a FastAPI HTTP service running on localhost. Task 2 develops an accelerometer-based gesture classifier in Edge Impulse and tests it in the platform and on a mobile browser.

The Task 1 cloud server ran on the same laptop as the client. Accordingly, its round-trip measurements include local HTTP, serialization, and process communication, but not a remote WAN connection. Task 2's training validation and cloud test screenshots show different model formats (int8 and float32); their scores are reported separately and are not treated as a like-for-like comparison.

# 2. Objectives

The experiment objectives were:

1. Build and train a lightweight MNIST model with TensorFlow/Keras.
2. Convert the trained model to the TFLite format and quantify file-size changes.
3. Run local TFLite inference as a laptop-based edge simulation.
4. Serve the model through a FastAPI REST API and measure client RTT and server compute time.
5. Compare paired edge and cloud-simulation measurements, including latency, throughput, and payload size.
6. Analyze bandwidth, privacy, connectivity, and Edge–Cloud placement trade-offs.
7. Collect accelerometer samples for four gestures, train a classifier in Edge Impulse, download and inspect the TFLite model, and test the classifier in the cloud interface and on a mobile device.

# 3. Experimental Setup

## 3.1 Hardware

| Parameter          | Details                                                                             |
| ------------------ | ----------------------------------------------------------------------------------- |
| Computer           | Windows laptop                                                                      |
| Processor          | 13th Gen Intel Core i7-13850HX                                                      |
| Physical cores     | 20                                                                                  |
| Logical processors | 28                                                                                  |
| Installed RAM      | 63.6 GB                                                                             |
| Operating system   | Windows 11 Enterprise, version 10.0.26200, 64-bit                                   |
| Mobile device      | Phone used with `phone.edgeimpulse.com`; device model and OS version not recorded |

The laptop CPU was used for both local inference and the localhost FastAPI server. It simulates an edge processor but is not dedicated embedded hardware.

## 3.2 Software and Tools

| Software/tool      | Version or details                                                        |
| ------------------ | ------------------------------------------------------------------------- |
| Python             | 3.12.10, 64-bit, assignment `.venv`                                     |
| TensorFlow         | 2.21.0                                                                    |
| TensorFlow Lite    | Interpreter bundled with TensorFlow 2.21.0; XNNPACK CPU delegate reported |
| NumPy              | 2.5.5                                                                     |
| FastAPI            | 0.165.0                                                                   |
| Uvicorn            | 0.54.0                                                                    |
| Requests           | 2.34.2                                                                    |
| Edge Impulse       | Web platform; project `Magic_Wand_Gesture_Classification`               |
| Netron             | `netron.app`; version not recorded                                      |
| Mobile application | Edge Impulse mobile web client in a phone browser                         |

## 3.3 Experimental Methodology

Task 1 was run in the prescribed order: build, convert, edge inference, start the FastAPI server, run the cloud client, and compare. The same saved MNIST test image (true class 7) was used for inference. Each benchmark used one untimed warm-up and 100 timed requests or inferences. The edge timer covers copying the input tensor and invoking TFLite. The server timer covers its input-tensor copy and inference. Client RTT covers sending the HTTP request and receiving its response. RTT minus server compute includes serialization, HTTP handling, and local process communication; it is not pure network-transit time.

The notebook's Stage 5 comparison is the primary paired comparison because both paths were measured sequentially in the same session using the same model and sample. The standalone Stage 3, Step 4 client, and Step 6 terminal captures are retained as separate observations and are not mixed into calculations based on Stage 5.

Task 2 collected four-second windows of three-axis accelerometer data at 62.5 Hz, generated spectral features, trained a neural-network classifier, exported the trained model in an int8 TensorFlow Lite format, inspected the model architecture, evaluated it in Edge Impulse Studio, and demonstrated live inference using a mobile browser. The available screenshots do not document the gesture performed during the mobile capture or its latency.

# 4. Task 1 — Foundations of Edge AI

## 4.1 Task Objective

The objective was to train a compact CNN on MNIST, convert it to TFLite, execute it locally, expose the same TFLite model through FastAPI, and compare local inference with an HTTP round trip. The experiment also records the serialized cloud request size and discusses privacy and resilience implications.

## 4.2 Dataset Description

### MNIST Dataset

| Parameter         | Details                                                                 |
| ----------------- | ----------------------------------------------------------------------- |
| Dataset           | MNIST handwritten digits                                                |
| Training samples  | 60,000; 54,000 used to update weights and 6,000 reserved for validation |
| Testing samples   | 10,000                                                                  |
| Image dimensions  | 28 × 28 pixels, one grayscale channel                                  |
| Number of classes | 10                                                                      |
| Classes           | Digits 0–9                                                             |
| Model input       | `float32`, shape `[1, 28, 28, 1]`, pixels scaled to 0–1            |

MNIST consists of grayscale images of handwritten digits with labels 0 through 9. Pixel values were converted to `float32`, divided by 255, and reshaped to add the single channel dimension required by the CNN.

## 4.3 Build — Model Development and Training

### Model Architecture

| Layer       | Configuration                                    |
| ----------- | ------------------------------------------------ |
| Input       | 28 × 28 × 1 grayscale image                    |
| Convolution | 8 filters, 3 × 3 kernel, `same` padding       |
| Activation  | ReLU on convolution and dense layers             |
| Pooling     | 2 × 2 max pooling                               |
| Flatten     | 14 × 14 × 8 features flattened to 1,568 values |
| Dense       | 32 units, ReLU                                   |
| Output      | 10 units, softmax                                |

The implemented CNN contains 50,618 trainable parameters according to the Keras model summary. This is higher than the approximately 5,900 parameters stated in the assignment's introductory description.

The discrepancy arises primarily from the fully connected layer following the Flatten operation. The implemented architecture produces 1,568 flattened features, which are connected to 32 dense neurons; this results in 50,208 parameters in that layer alone. Therefore, the implemented model is consistent with the Keras summary, while the approximately 5,900-parameter figure in the assignment appears inconsistent with the specified architecture. The convolution and pooling layers produce a feature vector of 1,568 elements, which is connected to 32 dense neurons.

The parameter count is:

- Convolution layer: (3 * 3 * 1 * 8) + 8 = 80
- Dense layer: (1,568 * 32) + 32 = 50,208
- Output layer: (32 * 10) + 10 = 330

**Total: 80 + 50,208 + 330 = 50,618**

Therefore, the model implementation and Keras summary are consistent with the specified architecture. The discrepancy appears to be in the approximate parameter count stated in the assignment.

### Training Configuration

| Parameter        | Value                                          |
| ---------------- | ---------------------------------------------- |
| Optimizer        | Adam                                           |
| Loss function    | Sparse categorical cross-entropy               |
| Metric           | Accuracy                                       |
| Epochs           | 5                                              |
| Batch size       | 64                                             |
| Validation split | 10% of the 60,000 training images              |
| Learning rate    | Adam default; not explicitly set in the script |

### Training Results (Notebook Run)

| Epoch | Training accuracy | Training loss | Validation accuracy | Validation loss |
| ----: | ----------------: | ------------: | ------------------: | --------------: |
|     1 |            0.9090 |        0.3263 |              0.9690 |          0.1159 |
|     2 |            0.9668 |        0.1103 |              0.9753 |          0.0823 |
|     3 |            0.9751 |        0.0803 |              0.9838 |          0.0614 |
|     4 |            0.9804 |        0.0655 |              0.9852 |          0.0582 |
|     5 |            0.9831 |        0.0558 |              0.9852 |          0.0559 |

The final notebook test accuracy was **98.00%**. The first test sample was saved with true label 7. A separate terminal training run in `output/Step1.txt` reported 97.55%; this was a different training run. The notebook output is the source for the result reported here.

### Screenshot 1 — Model Training

![Figure 1: Task 1 MNIST model summary, five training epochs, test accuracy and saved sample](../Screenshots/Task1_Screenshots/T1_01_Model_Training.png)

**Figure 1:** Standalone terminal execution of `build_model.py`. The image is an execution record from a separate run; the notebook's 98.00% is used in the results tables.

### Observations

Training accuracy increased across epochs while training loss decreased. Validation accuracy reached 98.52% in epoch 4 and remained there in epoch 5, with validation loss decreasing to 0.0559. The notebook's held-out test accuracy was 98.00%, close to its final validation accuracy. The architecture summary reported 50,618 parameters.

## 4.4 Convert — TensorFlow Lite Model Conversion

### Conversion Method

`convert_to_tflite.py` loads `mnist_model.keras`, creates a `TFLiteConverter`, enables `tf.lite.Optimize.DEFAULT`, converts the model, and saves the resulting FlatBuffer as `model.tflite`. The original Keras model is not modified [3].

### Quantization

| Parameter             | Details                                                                                                                                                                                    |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Original model format | Keras archive (`mnist_model.keras`)                                                                                                                                                      |
| Converted format      | TensorFlow Lite (`model.tflite`)                                                                                                                                                         |
| Optimization          | `tf.lite.Optimize.DEFAULT`                                                                                                                                                               |
| Quantization type     | Dynamic-range quantization was applied to eligible model weights. The input and output tensors remained floating-point, while eligible weight tensors were quantized to reduced precision. |

### Model Size Comparison Across Formats

| Model                 |                 File size |
| --------------------- | ------------------------: |
| Original Keras model  | 637,645 bytes (622.7 KiB) |
| TensorFlow Lite model |   55,960 bytes (54.6 KiB) |
| Compression ratio     |                   11.39× |
| File-size reduction   |                    91.22% |

$$
\text{Compression ratio} = \frac{637{,}645}{55{,}960} = 11.39
$$

$$
\text{Reduction} = \left(1 - \frac{55{,}960}{637{,}645}\right) \times 100\% = 91.22\%
$$

The ratio compares two complete files (a Keras archive and a TFLite FlatBuffer), not quantization alone. No FP32 TFLite size or quantized-model test accuracy was recorded in the current notebook run.
The observed 11.39× size reduction represents the difference between the complete Keras model archive and the converted TFLite model. It should not be interpreted as the size reduction caused solely by quantization because the two formats also differ in model representation, metadata, and storage overhead. A direct comparison against an unquantized FP32 TFLite model would be required to isolate the effect of quantization.

### Screenshot 2 — Model Conversion

![Figure 2: TensorFlow Lite conversion output with sizes and compression ratio](../Screenshots/Task1_Screenshots/T1_03_TFLite_Conversion.png)

**Figure 2:** Standalone `convert_to_tflite.py` execution. Its measured sizes agree with the notebook run.

### Observations

The converted model is substantially smaller than the Keras archive and can be loaded by the TFLite interpreter. This run measures the file-size difference; it does not, by itself, establish an inference speed improvement or quantized-model accuracy.

The 98.00% test accuracy reported in Section 4.3 belongs to the original Keras model. The converted TFLite model was verified through inference on the saved test sample, but its accuracy across the complete MNIST test set was not independently evaluated in this experiment.

## 4.5 Deploy — Local Edge Inference

### Deployment Method

The notebook loads the same `model.tflite` file and `test_sample.npy`, allocates TFLite tensors, performs one untimed warm-up, and then times 100 local inferences. Each timing includes copying the input tensor and invoking the interpreter. The standalone Step 3 benchmark was not successfully recorded in the saved notebook. Consequently, the paired Stage 5 benchmark is used as the primary source for local inference measurements. The separate standalone execution is retained as supplementary evidence.

### Inference Configuration

| Parameter            | Value                                                 |
| -------------------- | ----------------------------------------------------- |
| Model                | `model.tflite`                                      |
| Runtime              | TensorFlow Lite Interpreter with XNNPACK CPU delegate |
| Device               | Laptop CPU, used as an edge simulation                |
| Number of inferences | 100 in Stage 5                                        |
| Warm-up runs         | 1 untimed run                                         |

### Local Inference Results (Paired Stage 5 Run)

| Metric          |                                      Result |
| --------------- | ------------------------------------------: |
| Prediction      |                            7 (true label 7) |
| Mean latency    |                                   0.0219 ms |
| Median latency  |                                   0.0189 ms |
| P95 latency     |                                   0.0321 ms |
| Maximum latency | Not reported in the Stage 5 notebook output |
| Throughput      |                       45,699.7 inferences/s |

A separate standalone terminal run in `output/Step3.txt` reports mean 0.0160 ms, median 0.0152 ms, p95 0.0194 ms, maximum 0.0299 ms, and throughput 62,563 inferences/s. The screenshot below shows yet another standalone run (mean 0.0089 ms). These separate runs are not mixed with the paired Stage 5 results.

### Screenshot 3 — Local Inference

![Figure 3: Standalone local TensorFlow Lite inference output](../Screenshots/Task1_Screenshots/T1_05_Local_Inference.png)

**Figure 3:** Standalone local inference terminal capture. Its values differ from the notebook's paired Stage 5 run because the measurements were taken in separate runs.

### Observations

Local inference returned class 7, matching the saved image's true label. The paired Stage 5 mean was 0.0219 ms on the laptop CPU. Although the TFLite runtime simulates the local inference workflow of an edge device, the laptop's processor, memory subsystem, and available CPU optimizations are substantially different from those of a typical microcontroller or embedded processor. Therefore, this result demonstrates the execution path and relative overhead of local inference on the test system, rather than representative embedded-device performance.

## 4.6 Cloud Inference

### Architecture

The cloud simulation consists of a FastAPI server, the same TFLite model, a REST endpoint, and a Python client. The server loads and allocates its interpreter at startup. `GET /` reports service health; `POST /infer` accepts 784 normalized pixel values in a JSON `data` list. The server converts the data to `float32`, reshapes it to `[1, 28, 28, 1]`, invokes the model, and returns prediction, confidence, server latency, and decoded tensor bytes.

### Cloud Inference Workflow

The client flattens the saved image, serializes it as JSON, and sends an HTTP POST. The server reconstructs the input array and performs inference, then returns a JSON response. Client RTT covers the HTTP request and receipt of its response. Server compute time covers only the tensor transfer into the interpreter and model invocation. The measured JSON request body was 5,687 bytes; this differs from the 3,136 bytes occupied by 784 decoded `float32` values. Because the server and client run on localhost, these results do not include WAN latency.

The server-side `<span>payload_bytes</span>` field represents the size of the decoded input tensor in memory (784 × 4 = 3,136 bytes). It does not represent the serialized JSON request-body size, which was measured separately by the client as 5,687 bytes.

### Screenshot 4 — Cloud Server

![Figure 4: FastAPI cloud-simulation server started on localhost](../Screenshots/Task1_Screenshots/T1_06_Cloud_Server.png)

**Figure 4:** Server startup and localhost endpoint. This is a local simulation, not a remote cloud deployment.

### Screenshot 5 — Cloud Client

![Figure 5: Cloud client benchmark output](../Screenshots/Task1_Screenshots/T1_07_Cloud_Inference.png)

**Figure 5:** Standalone `cloud_client.py` terminal output. The report's primary cloud values are from the notebook's Stage 5 paired run; the standalone Stage 4 notebook output is separately listed below.

## 4.7 Measure — Performance Measurements

### Measurement Evidence and Run Selection

Multiple execution captures were available for the local inference and cloud API benchmarks. Since the measurements were obtained during separate executions, they are not directly combined.

The **paired Stage 5 notebook execution** is selected as the primary comparison because the edge and cloud paths were measured sequentially using the same saved test sample, model, and benchmark session.

The standalone terminal screenshots are retained as supplementary evidence of successful execution and reproducibility. Their results are reported separately and are not used in the calculations or conclusions based on the paired comparison.

The benchmark consists of 100 timed iterations following a single warm-up. The measurements were obtained on the same laptop under the available system conditions; repeated independent benchmark sessions, confidence intervals, and controlled CPU-load measurements were not performed. The results therefore characterize this execution environment rather than providing a statistically validated performance estimate for a general edge device.

Minor differences between runs are expected because of CPU scheduling, interpreter initialization, background system activity, and measurement variation.

### Edge Inference — Paired Stage 5 Notebook Run

| Metric             |                                 Value |
| ------------------ | ------------------------------------: |
| Mean latency       |                             0.0219 ms |
| Median latency     |                             0.0189 ms |
| P95 latency        |                             0.0321 ms |
| Maximum latency    | Not reported in the paired comparison |
| Throughput         |                 45,699.7 inferences/s |
| Network dependency |                   No; local inference |
| Prediction         |                                     7 |

### Cloud Inference — Standalone Stage 4 Notebook Run

| Metric                       |                  Value |
| ---------------------------- | ---------------------: |
| Server compute latency, mean |              0.0722 ms |
| Server compute latency, p95  |              0.1214 ms |
| Mean round-trip time         |             18.3410 ms |
| P95 RTT                      |             30.3498 ms |
| Mean request overhead        |             18.2688 ms |
| Throughput                   | Not printed in Stage 4 |
| JSON payload                 |    5,687 bytes/request |
| Upload estimate at 30 FPS    |           166.61 KiB/s |
| Prediction                   |                      7 |

The Stage 4 standalone values and Stage 5 paired comparison are distinct runs. The notebook computes Step 4 overhead from paired request timings; its printed means satisfy $18.3410 - 0.0722 = 18.2688$ ms. This overhead includes HTTP and serialization work and local transport, not network transit alone.

## 4.8 Compare — Edge vs Cloud

### Performance Comparison (Paired Stage 5 Notebook Run)

| Measurement                     |                  Edge |                                                   Cloud RTT |
| ------------------------------- | --------------------: | ----------------------------------------------------------: |
| Mean latency                    |             0.0219 ms |                                                  17.6163 ms |
| Median latency                  |             0.0189 ms |                                                  16.0181 ms |
| P95 latency                     |             0.0321 ms |                                                  29.8846 ms |
| Maximum latency                 |          Not reported |                                                Not reported |
| Throughput                      | 45,699.7 inferences/s |                                           56.8 inferences/s |
| Network dependency              |                    No | Yes (HTTP/localhost dependency; no WAN connection involved) |
| Data transmission per inference |               0 bytes |                                        5,687-byte JSON body |
| Prediction                      |                     7 |                                                           7 |

### Derived Measurements

| Parameter                                                |                            Result |
| -------------------------------------------------------- | --------------------------------: |
| Edge speedup factor (mean cloud RTT / mean edge latency) | 805.1× (script, unrounded means) |
| Difference in mean latency (cloud RTT − edge)           |                        17.5944 ms |
| Bandwidth per request                                    |                       5,687 bytes |
| Equivalent upload at 30 FPS                              |                      166.61 KiB/s |
| Edge prediction matches cloud prediction                 |                               Yes |

The speedup is calculated from unrounded benchmark arrays. Dividing the displayed rounded means gives a slightly different ratio: $17.6163 / 0.0219 \approx 804.4$, whereas the script reports 805.1 from unrounded means.

The ratio is specific to the measured localhost benchmark and should not be interpreted as an 805.1× speedup over a geographically remote cloud deployment.

**Interpretation of the Speedup:** The reported 805.1× speedup represents a comparison between local TFLite inference and the complete cloud-simulation request path running on the same laptop. The cloud RTT includes JSON serialization, HTTP request/response processing, server-side data handling, and local communication between the client and server. Since the server was hosted on localhost, this experiment does not include actual WAN latency, remote cloud infrastructure, network congestion, or cloud-side queuing. Therefore, the measured speedup should be interpreted as the performance advantage of local inference over the tested HTTP-based cloud simulation, rather than as a direct measurement of speedup over a real remote cloud deployment.

$$
\text{Edge advantage} = 17.6163 - 0.0219 = 17.5944\ \text{ms}
$$

$$
\text{Upload at 30 FPS} = \frac{5{,}687\ \text{bytes/request} \times 30\ \text{requests/s}}{1024} = 166.61\ \text{KiB/s}
$$

### Screenshot 6 — Comparison Results

![Figure 6: Paired Edge versus cloud RTT comparison from the notebook](../Screenshots/Task1_Screenshots/T1_08_Performance_Comparison.png)

**Figure 6:** **Standalone Edge versus cloud RTT benchmark results.** The screenshot reports a separate run with edge mean latency of 0.0089 ms, cloud RTT mean of 14.3982 ms, and a reported ratio of 1,611.6×. These values are not used in the primary paired comparison, which is based on the notebook Stage 5 run.

### Analysis

- **Latency:** In the paired notebook run, edge mean latency was 0.0219 ms and cloud RTT mean was 17.6163 ms. The latter is the complete localhost request path, not just model execution.
- **Network/request overhead:** The separate Stage 4 notebook run measured 0.0722 ms mean server compute within 18.3410 ms mean RTT. The remaining 18.2688 ms is request overhead by the script's definition; it includes serialization, HTTP handling, local transport, and server-side parsing, and is not pure network transit.
- **Bandwidth:** The cloud client sent 5,687 bytes of JSON per request, corresponding to 166.61 KiB/s of request-body upload at 30 requests per second. Local inference sends no image over HTTP.
- **Throughput:** The paired script reports sequential throughput of 45,699.7 edge inferences/s and 56.8 cloud requests/s. This is not a concurrency or multi-camera scalability test. The reported throughput is the reciprocal of the mean latency for the sequential benchmark. It does not represent sustained throughput under concurrent requests, multiple clients, queueing, or production workload conditions.
- **Reliability and connectivity:** Local inference can run without the API service. A prior server-stopped test recorded a connection-refused cloud-client error and a successful local inference; that diagnostic was separate from this notebook comparison.
- **Privacy:** The cloud request contains the raw normalized image values. Local inference leaves the image on the device. The localhost setup did not send data to a remote host.
- **Scalability:** No concurrent requests or remote server were tested. This experiment cannot quantify cloud scaling or WAN behavior.

---

# 5. Task 1 — Results and Performance Analysis

## 5.1 Latency Analysis

For the factory scenario, 600 parts per minute is 10 parts per second, or a nominal 100 ms decision interval. Both measured mean latencies are below 100 ms: the paired edge mean is 0.0219 ms and the paired localhost cloud RTT mean is 17.6163 ms. The paired cloud p95 is 29.8846 ms, also below 100 ms; the benchmark does not report the maximum cloud RTT, so it does not guarantee every request meets the deadline.

The automotive scenario specifies a theoretical requirement below 10 ms. The paired cloud RTT mean exceeds this limit, while the paired local MNIST inference mean is below it. This is only an implication about the measured paths: the experiment uses MNIST on a laptop and does not test pedestrian detection, vehicle hardware, camera capture, or an end-to-end automotive system. It therefore cannot certify an automotive safety function.

## 5.2 Bandwidth Analysis

The measured request body is 5,687 bytes. At 30 requests per second, the estimated upload is 166.61 KiB/s. This is a calculation from the JSON body size, excluding HTTP headers, responses, and retransmissions. It is not a measurement of traffic on a network link. Edge inference sends zero image bytes through the network in this implementation. The estimate represents application-level request payload volume and not actual network-layer bandwidth utilization.

For the assignment's CCTV scenario, assuming every 1080p H.264 frame is 50 KB and using decimal units ($1\ \text{KB}=1{,}000$ bytes):

$$
50{,}000\ \text{B/frame} \times 25\ \text{frames/s} \times 8 = 10\ \text{Mb/s per camera}
$$

$$
10\ \text{Mb/s} \times 500 = 5\ \text{Gb/s for all cameras}
$$

If each camera sends a one-byte class label per frame:

$$
1\ \text{B/frame} \times 25\ \text{frames/s} \times 8 \times 500 = 100\ \text{kb/s total}
$$

Thus the payload-rate saving is $5\ \text{Gb/s} - 0.0001\ \text{Gb/s} = 4.9999\ \text{Gb/s}$, or $99.998\%$. This is a scenario calculation, not an experiment measurement. Protocol headers and the meaning of the assignment's “50 KB per keyframe” assumption can change actual provisioned rates. The calculation assumes that every frame transmitted at 25 FPS is 50 KB. If 50 KB applies only to keyframes and intermediate frames are smaller, the actual average bitrate would be lower and would depend on the encoding and keyframe interval.

## 5.3 Privacy Analysis

In the cloud simulation, the JSON request contains all 784 normalized image values. In a real deployment, those pixels would leave the originating device and could expose personal or sensitive content. Local inference avoids transmitting the raw image for classification, though any later diagnostic uploads, logs, backups, or stored predictions could still create privacy obligations.

| Application                                     | Privacy risk                                                               | Relevant regulation                                                                      | Architectural exposure reduction from edge inference                                                |
| ----------------------------------------------- | -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| Hospital bedside fall detection (United States) | Video may identify a patient and reveal health status or intimate care     | HIPAA Privacy and Security Rules when handled by covered entities or business associates | Classify locally and send only an alert/location; do not upload or retain room video for inference  |
| Always-on smart speaker in the EU               | Pre-activation audio may capture conversations and bystanders              | GDPR Article 25, where GDPR applies                                                      | Detect the wake word locally with a short overwritten buffer; pre-activation audio need not be sent |
| Singapore workplace facial access control       | Face images and linked access logs reveal identity and attendance patterns | Singapore PDPA                                                                           | Match locally against a protected template and send an access decision rather than raw face images  |

These are architectural risk-reduction examples, not legal determinations. On-device inference does not by itself establish regulatory compliance.
Local inference reduces the amount of raw data transmitted outside the originating device, supporting data-minimization principles. However, privacy risks can remain through device storage, logs, telemetry, model outputs, or subsequent communication [7]-[9].

## 5.4 Connectivity Analysis

The cloud client requires a reachable, running service; without it the health check fails and no prediction is returned. The local TFLite script loads its model and sample from disk and does not contact the server. In the previously supplied server-stopped test, the cloud client returned a connection-refused error (WinError 10061) with exit code 1, while local inference returned class 7 with exit code 0.

That test demonstrates a stopped localhost service, not a physical network outage. It supports the availability distinction between the two paths but does not implement automatic retry or fallback. Offline operation is especially important in underground mines, aircraft in flight, and air-gapped facilities, where connectivity may be unavailable or external communication prohibited. A true connectivity experiment would require disconnecting the network interface or blocking communication between independently hosted client and server systems.

## 5.5 Overall Edge vs Cloud Comparison

| Factor       | Edge AI                                                 | Cloud-style path measured here                                |
| ------------ | ------------------------------------------------------- | ------------------------------------------------------------- |
| Latency      | Paired mean 0.0219 ms on the laptop CPU                 | Paired mean RTT 17.6163 ms to localhost                       |
| Bandwidth    | 0 image bytes transmitted per inference                 | 5,687-byte JSON request body; 166.61 KiB/s at 30 FPS          |
| Privacy      | Raw image remains in the local inference path           | Raw normalized pixel values are sent to the server process    |
| Connectivity | No API/network connection needed                        | Requires HTTP endpoint and running server                     |
| Scalability  | No concurrency test was performed                       | No concurrency or remote-cloud scaling test was performed     |
| Deployment   | Model file and TFLite runtime must be available locally | Server, API, model, and client/network path must be available |

# 6. Task 1 — Reflection Questions

## R1 — Latency and Real-Time Constraints

The factory budget is a theoretical 100 ms per part. The paired Stage 5 measurements were 0.0219 ms mean for local TFLite inference and 17.6163 ms mean for localhost cloud RTT. Both means are below 100 ms. The cloud p95 of 29.8846 ms is also below the budget, but a cloud maximum was not reported, so the benchmark cannot guarantee that every request meets it.

The benchmark evaluates inference and request-response time only. It does not include camera capture, image acquisition, preprocessing, actuator response, or production-line control delay. Therefore, meeting the 100 ms inference budget in this experiment does not establish that a complete factory inspection system can meet its end-to-end deadline.

The automotive target is a theoretical under-10-ms pedestrian-detection requirement. The measured cloud RTT mean exceeds 10 ms, even on localhost. The laptop edge benchmark is below 10 ms, but it classifies MNIST, not pedestrians. The result suggests that a remote request path is a poor fit for a hard sub-10-ms safety decision; it does not establish that an automotive model or vehicle meets that requirement.

## R2 — Privacy and Data Sovereignty

Edge AI reduces privacy exposure by processing sensitive data locally and transmitting only the minimum information required for the application. However, local inference does not automatically guarantee privacy; data stored on the device, diagnostic logs, model outputs, and subsequent communication must also be protected.

For the three application scenarios:

- **Hospital bedside fall detection:** Video may contain identifiable patients and sensitive medical or personal information. Local inference can detect a fall and transmit only an alert and location instead of continuously uploading video. HIPAA requirements may apply when the data is handled by covered entities or business associates.
- **Always-on smart speaker:** Local wake-word detection can prevent pre-activation audio from being transmitted to the cloud. This reduces exposure of conversations involving the user and bystanders. GDPR data-protection principles, including privacy by design under Article 25, may be relevant in applicable jurisdictions.
- **Workplace facial access control:** Local face matching can reduce the transmission of biometric data by sending only an access decision. However, biometric data and associated access logs remain sensitive and must be protected in accordance with applicable data-protection requirements, such as Singapore's PDPA.

Therefore, Edge AI supports data minimization and privacy-by-design by reducing the amount of raw sensitive data transmitted to external systems. Nevertheless, compliance depends on the complete system architecture, data retention, security controls, access management, and the applicable legal framework.

## R3 — Bandwidth Economics

Using the assignment scenario, 500 cameras each send 25 frames/s of 50 KB after compression. Per camera this is $50{,}000 \times 25 = 1{,}250{,}000$ bytes/s = 10 Mb/s. For 500 cameras this is 5 Gb/s.

With one-byte labels, the total is $1 \times 25 \times 500 = 12{,}500$ bytes/s = 100 kb/s. The payload saving is 4.9999 Gb/s, a 99.998% reduction. This assumes every transmitted frame is 50 KB, although the assignment describes 50 KB as a keyframe size; the calculation excludes protocol overhead. Lower uplink and central storage/inference demand may reduce infrastructure costs, while edge devices require compute, power, and model maintenance. Labels cannot replace recorded footage needed for later review.

## R4 — Connectivity and Resilience

| Scenario             | Observed result                                                                                                        |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Cloud server running | Health endpoint reported healthy; cloud inference completed in the benchmark                                           |
| Cloud server stopped | In the prior diagnostic, the cloud client received connection refused (WinError 10061), exit code 1, and no prediction |
| Local inference      | In that diagnostic, local inference continued and predicted 7, exit code 0                                             |

This demonstrates dependence on a running reachable server for cloud inference and the local model's ability to operate without that service. It tests a stopped local service rather than a physical network outage. Offline operation is essential in underground mines, aircraft in flight, and air-gapped industrial sites.

## R5 — Edge–Cloud Continuum

| Scenario                                                        | Recommended tier                           | Primary constraint | Justification and trade-off                                                                                                                                                                                                                                    |
| --------------------------------------------------------------- | ------------------------------------------ | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| (a) Always-on keyword spotting on a smart speaker               | Edge                                       | Privacy            | Wake-word detection can run locally, avoiding upload of pre-activation audio and remaining available offline. Fog still moves audio to another device; cloud detection exposes audio before activation.                                                        |
| (b) Monthly batch analysis of patient outcome records           | Cloud, in an approved research environment | Privacy            | If pooling is authorized, a governed cloud can analyze a large cohort; monthly timing tolerates delay. Edge preserves records locally but does not directly pool cross-site data. A hospital-controlled fog node is preferable if records must remain on-site. |
| (c) Industrial robot arm collision avoidance                    | Edge                                       | Latency            | The local controller must decide without waiting for a network round trip. Fog can coordinate robots but adds a link dependency; cloud is appropriate for later analysis, not the immediate stop action.                                                       |
| (d) Real-time credit card fraud detection at a payment terminal | Fog (regional payment-processing node)     | Latency            | A nearby service can meet the authorization workflow while using recent activity across terminals. Edge lacks a full cross-merchant view; a distant cloud may add delay and wide-area dependency.                                                              |

The recommendations are reasoned placements, not measured Task 1 results. The handout references a five-question module framework but does not include its exact questions; this analysis applies the four named constraints.

# 7. Task 2 — Edge Impulse Magic Wand Gesture Classification

## 7.1 Objective

Task 2 developed an accelerometer-based classifier for four gestures (circle, idle, left-right, and up-down), exported an int8 TensorFlow Lite model, inspected it in Netron, tested it in Edge Impulse Studio, and demonstrated live classification on a mobile browser [10].

## 7.2 Dataset Collection

| Gesture class   | Training samples | Test samples |         Total |
| --------------- | ---------------: | -----------: | ------------: |
| Circle          |               20 |            5 |            25 |
| Idle            |               20 |            5 |            25 |
| Left-right      |               20 |            5 |            25 |
| Up-down         |               20 |            5 |            25 |
| **Total** |     **80** | **20** | **100** |

Each sample is 4 seconds. The 80/20 split shown in Edge Impulse yields 80 training and 20 test windows, with 20 training and 5 test samples per class. These counts are derived from the displayed duration and sample length. The report does not establish whether the train/test split was performed at the recording-session or window level. If overlapping windows from the same recording were placed in both training and test sets, data leakage could occur and lead to optimistic evaluation results. A future experiment should split recordings or recording sessions before generating overlapping windows.

![Figure 7: Training dataset distribution across four gesture classes](../Screenshots/Task2_Screenshots/T2_01_Dataset_Collection.png)

![Figure 8: Test dataset split across four gesture classes](../Screenshots/Task2_Screenshots/T2_02_Dataset_Split.png)

**Data collection screenshot evidence.** The charts show the class durations and an 80/20 training/test split.

| Parameter             | Recommended Information                                                   |
| --------------------- | ------------------------------------------------------------------------- |
| Device                | SM-M356B/DS                                                               |
| OS                    | Android Version 17                                                        |
| Sensor                | STMicroelectronics - LSM6DSVTR                                            |
| Sampling frequency    | 62.5 Hz                                                                   |
| Orientation           | The user was seated on a chair and phone was moved in necessary direction |
| Recording environment | Indoor, Stationary                                                        |
| User Count            | 2                                                                         |

## 7.3 Impulse Design

| Component              | Configuration                                                |
| ---------------------- | ------------------------------------------------------------ |
| Input                  | Three-axis accelerometer time-series data (accX, accY, accZ) |
| Window size            | 4,000 ms                                                     |
| Window stride/increase | 200 ms                                                       |
| Sampling frequency     | 62.5 Hz                                                      |
| Zero padding           | Enabled                                                      |
| Processing block       | Spectral Analysis                                            |
| Learning block         | Classification                                               |
| Output classes         | circle, idle, left-right, up-down                            |

A four-second window at 62.5 Hz contains 250 readings per axis, or 750 raw axis values in total. The configured classifier receives 39 spectral features.

![Figure 9: Edge Impulse impulse configuration](../Screenshots/Task2_Screenshots/T2_03_Impulse_Design.png)

## 7.4 Feature Generation

Feature generation completed successfully for 80 training windows. Feature normalization was set to “Do not normalize data”; feature importance calculation was enabled. The feature explorer screenshot shows spatially separated groups for the four training classes. This visualizes training features and does not alone establish generalization to unseen samples.

![Figure 10: Generated spectral features and feature explorer](../Screenshots/Task2_Screenshots/T2_04_Feature_Generation.png)

## 7.5 Neural Network Training

| Training setting |              Value |
| ---------------- | -----------------: |
| Training cycles  |                 30 |
| Learning rate    |             0.0005 |
| Processor        |                CPU |
| Input features   |                 39 |
| Hidden layers    | Dense 20, Dense 10 |
| Output classes   |                  4 |
| Parameter count  |              1,054 |

The parameter count is derived from the dense-layer sizes: $(39\times20+20)+(20\times10+10)+(10\times4+4)=1{,}054$.

The validation results shown for the quantized int8 model are:

| Metric               | Value |
| -------------------- | ----: |
| Accuracy             | 75.0% |
| Loss                 |  0.70 |
| Area under ROC curve |  0.94 |
| Weighted precision   |  0.83 |
| Weighted recall      |  0.75 |
| Weighted F1 score    |  0.76 |

![Figure 11: Neural network training settings and architecture](../Screenshots/Task2_Screenshots/T2_05_Neural_Network_Training.png)

![Figure 12: Quantized int8 validation performance and confusion matrix](../Screenshots/Task2_Screenshots/T2_06_Training_Results.png)

The displayed percentages are consistent with 16 validation windows (four circle, four idle, three left-right, and five up-down), of which 12 were correct. The validation set is small, and its class distribution is not perfectly balanced. The resulting 75.0% validation accuracy is therefore an initial estimate of model performance on this dataset rather than a statistically reliable estimate of generalization performance. This sample count is inferred from the confusion matrix and is not explicitly shown in the screenshot. Since the validation sample count was inferred rather than explicitly recorded, the reconstructed sample count should be treated as an estimate based on the displayed confusion matrix.

## 7.6 Cloud Model Testing

Edge Impulse Studio tested the **unoptimized float32** model on 20 held-out samples. These results must be kept separate from the int8 validation results above because they are a different data split and model version.

| Metric               |            Value |
| -------------------- | ---------------: |
| Accuracy             | 45.00% (9 of 20) |
| Area under ROC curve |             0.78 |
| Weighted precision   |             0.68 |
| Weighted recall      |             0.55 |
| Weighted F1 score    |             0.52 |

| True class | Circle | Idle | Left-right | Up-down | Uncertain |
| ---------- | -----: | ---: | ---------: | ------: | --------: |
| Circle     |   100% |   0% |         0% |      0% |        0% |
| Idle       |     0% |  80% |        20% |      0% |        0% |
| Left-right |    60% |   0% |         0% |      0% |       40% |
| Up-down    |     0% |   0% |        20% |      0% |       80% |

With five samples per class, each sample corresponds to 20 percentage points within that class. Circle was correct on all five samples, idle on four of five, and neither left-right nor up-down had a correct result. The sample list in the screenshot shows nine of the 20 tests; it is not a full list.

![Figure 13: Edge Impulse Studio cloud test results and confusion matrix](../Screenshots/Task2_Screenshots/T2_07_Model_Testing_Cloud.png)

## 7.7 Model Deployment and Download

The Edge Impulse library was downloaded for a Cortex-M4F target. The exported TFLite file is `tflite-model/tflite-model/tflite_learn_1174867_3.tflite`, with a size of 3,528 bytes (3.45 KiB). Project metadata reports int8 input/output and a largest tensor arena of 2,982 bytes. A separate deployment configuration screenshot was not supplied; target and model properties are taken from the Studio header and downloaded project files.

The model was exported using the Cortex-M4F deployment target configuration. The downloaded model artifact was inspected using Netron to verify its input/output dimensions, quantization properties, and network architecture.

The available evidence confirms model export for the selected target configuration. However, execution on a physical Cortex-M4F board was not performed or documented in this experiment. Therefore, the reported model size and tensor-arena estimates should not be interpreted as measured deployment performance on physical hardware.

![Figure 14: Downloaded model opened in Netron](../Screenshots/Task2_Screenshots/T2_08_TFLite_Netron.png)

Netron shows an int8 input tensor of shape `[1, 39]`, fully connected layers of 20, 10, and 4 units (ReLU after the first two), and an int8 output tensor of shape `[1, 4]`, followed by softmax. Netron reports 1,054 parameters. Input quantization is linear with scale 0.8518418 and zero point -108; output quantization uses scale 0.00390625 and zero point -128 [11].

## 7.8 Mobile Inference

The mobile screenshot shows a live session at `phone.edgeimpulse.com` while sampling was in progress (11 seconds displayed). Five probability rows are visible:

| Window row | Circle | Idle | Left-right | Up-down | Highest score | At least 0.6 |
| ---------: | -----: | ---: | ---------: | ------: | ------------- | ------------ |
|          6 |   0.08 | 0.92 |       0.00 |    0.00 | Idle          | Yes          |
|          5 |   0.74 | 0.04 |       0.13 |    0.10 | Circle        | Yes          |
|          4 |   0.41 | 0.06 |       0.31 |    0.22 | Circle        | No           |
|          3 |   0.81 | 0.03 |       0.11 |    0.05 | Circle        | Yes          |
|          2 |   0.37 | 0.08 |       0.34 |    0.21 | Circle        | No           |

The mobile screenshot demonstrates that the model was executed through the Edge Impulse mobile browser interface and produced probability outputs during a live session.

However, the screenshot does not provide a ground-truth label for each performed gesture, a controlled test protocol, a complete test dataset, or a measured inference latency. Consequently, it supports a qualitative demonstration of mobile inference only. It does not establish mobile classification accuracy, latency, or reliability. The mobile demonstration also does not establish that the exact downloaded Cortex-M4F deployment artifact was executed on the phone. The mobile browser environment and the selected embedded deployment target are different execution environments unless explicitly verified.

![Figure 15: Live Edge Impulse classification on a mobile browser](../Screenshots/Task2_Screenshots/T2_09_Mobile_Inference.jpg)

## 7.9 Task 2 Observations and Limitations

Circle was the strongest class in both the displayed int8 validation and float32 test matrices. Left-right and up-down were weakest in the float32 test: neither was correctly classified, with left-right predicted as circle or uncertain and up-down predicted as left-right or uncertain. The small dataset (20 training and five test samples per class) makes each test example influential; results characterize this collection and should not be generalized to other users or devices.

The 75.0% validation score is for the quantized int8 model, whereas the 45.00% test score is for the unoptimized float32 model. Since both model version and data split differ, this report does not attribute the score difference to quantization. Accuracy of the downloaded int8 model on the held-out test set was not shown. No mobile latency measurement or labeled mobile test protocol was recorded.

The 45.00% test accuracy indicates that the classifier did not generalize consistently across the four gesture classes in the available held-out dataset. The confusion matrix shows strong performance for the circle gesture and relatively good performance for idle, while left-right and up-down gestures were frequently misclassified or assigned an uncertain result.

The small dataset is an important limitation. With only five test samples per class, one additional correct or incorrect prediction changes class accuracy by 20 percentage points. Therefore, the results should be interpreted as an initial feasibility demonstration rather than a reliable estimate of general gesture-classification performance.

Further improvement would require collecting more samples across different gesture speeds, orientations, users, device placements, and environmental conditions, followed by a consistent training, validation, and test protocol.

# 8. Overall Learning and Comparison

## 8.1 Comparison Between Task 1 and Task 2

| Parameter             | Task 1                                                   | Task 2                                                                       |
| --------------------- | -------------------------------------------------------- | ---------------------------------------------------------------------------- |
| Application           | Digit image classification                               | Four-class accelerometer gesture classification                              |
| Dataset               | MNIST images                                             | 100 accelerometer gesture windows (80 training, 20 test)                    |
| Input                 | 28 × 28 grayscale image                                 | Three-axis time-series transformed into 39 spectral features                 |
| Model                 | CNN, 50,618 parameters                                   | Dense network, 1,054 parameters                                              |
| Framework             | TensorFlow/Keras                                         | Edge Impulse                                                                 |
| Deployment format     | Dynamic-range TFLite                                     | int8 TFLite                                                                  |
| Inference environment | Laptop local inference and localhost REST API            | Edge Impulse validation/test and mobile live demonstration                   |
| Performance evidence  | 98.00% Keras test accuracy; paired latency, RTT, payload | 75.0% int8 validation, 45.00% float32 cloud test; no mobile accuracy/latency |
| Hardware evidence     | Laptop CPU                                               | Model exported for Cortex-M4F; mobile live execution demonstrated            |
| Accuracy              | 98.00% Keras test accuracy                               | 75.0% int8 validation; 45.0% float32 held-out test                           |
| Latency               | Paired measurements available                            | No mobile or physical MCU latency measurement                                |
| Key limitation        | Localhost cloud simulation                               | Small dataset and non-comparable validation/test results                     |

## 8.2 Key Learnings

The two tasks exercised model development and conversion for different input modalities: images in Task 1 and accelerometer time-series in Task 2. Task 1 demonstrated how request handling and JSON encoding can dominate a small model's localhost RTT. Task 2 showed the importance of representative training data and class-wise evaluation: circle performed strongly, while left-right and up-down were poorly classified in the small held-out set. Both tasks produced compact TFLite models, but the available measurements do not establish that quantization caused a speed improvement in either task.

## 8.3 Edge AI Applications

The results motivate local inference for applications with tight response budgets, privacy constraints, or intermittent connectivity. Task 1 measured no image upload for local inference; its cloud simulation transmitted the serialized image. Task 2's small quantized model and microcontroller target illustrate a potential embedded deployment, but the supplied mobile screenshot alone does not establish deployment speed or accuracy on a particular phone or microcontroller.

# 9. Conclusion

Task 1 trained a CNN on the MNIST dataset and achieved 98.00% test accuracy in the saved notebook run. The model was converted to TensorFlow Lite, reducing its file size from 637,645 bytes to 55,960 bytes, corresponding to an observed 11.39× reduction between the two model formats. This reduction should not be attributed solely to quantization because an unquantized FP32 TFLite model was not generated for direct comparison.

The paired Stage 5 benchmark used the same saved test image and produced digit 7 on both the local and HTTP inference paths. Mean local TFLite inference latency was 0.0219 ms, while the localhost FastAPI round-trip time was 17.6163 ms. The resulting 805.1× ratio represents the difference between direct local inference and the complete HTTP request path under the tested conditions, rather than a direct comparison with a remote cloud service. The measured JSON request body was 5,687 bytes, corresponding to approximately 166.61 KiB/s at 30 requests per second.

The experiment demonstrated that, for a lightweight model, request processing, serialization, and HTTP handling can contribute substantially more latency than local model inference. It also demonstrated that local inference avoids transmitting the raw image through the tested API path, reducing communication requirements and exposure of raw input data.

Task 2 collected accelerometer data for four gesture classes, generated 39 spectral features, and trained a classifier containing 1,054 parameters. The quantized int8 validation result was 75.0%, while the separate float32 held-out test result was 45.00%. Since the model formats and dataset partitions differ, these results cannot be used to isolate the impact of quantization. The limited dataset, possible overlap-related data leakage, and lack of labeled mobile testing restrict the conclusions that can be drawn regarding generalization.

The mobile demonstration showed that the classifier could execute through the Edge Impulse mobile browser interface and produce live probability outputs. However, it did not establish mobile classification accuracy, latency, or reliability. Similarly, the Cortex-M4F target export and model inspection demonstrate deployment preparation but do not establish performance on physical embedded hardware.

The principal learning from both tasks is that Edge AI must be evaluated holistically. Model accuracy, inference latency, memory footprint, communication overhead, power consumption, reliability, privacy, and target hardware characteristics all influence deployment suitability. These experiments provide an initial demonstration of the model-development, conversion, deployment, and evaluation workflow. Further validation using larger and more representative datasets, repeated benchmark runs, remote cloud infrastructure, and actual edge hardware would be required before making real-world deployment claims.

# 10. References

[1] Birla Institute of Technology & Science, Pilani, WILP Division, “Lab Experiment 1: Build, Convert, Deploy, Compare: The Foundations of Edge AI,” AIML ZG535 / AML ZC421, Machine Learning on Edge.

[2] W. Shi, J. Cao, Q. Zhang, Y. Li, and L. Xu, “Edge Computing: Vision and Challenges,” *IEEE Internet of Things Journal*, vol. 3, no. 5, pp. 637–646, 2016, doi: 10.1109/JIOT.2016.2579198.

[3] Google, “TensorFlow Lite Guide.”  https://www.tensorflow.org/lite/guide. Accessed: 30 Nov. 2026.

[4] FastAPI Documentation. https://fastapi.tiangolo.com/. Accessed: 30 Nov. 2026.

[5] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-based learning applied to document recognition,” *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.

[6] D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization,” arXiv:1412.6980, 2014.

[7] Regulation (EU) 2016/679 (General Data Protection Regulation), Article 25.

[8] U.S. Department of Health and Human Services, HIPAA Privacy Rule and Security Rule, 45 CFR Parts 160 and 164.

[9] Personal Data Protection Act 2012 (Singapore).

[10] Edge Impulse. https://edgeimpulse.com. Accessed: 30 Nov. 2026.

[11] Netron, neural network model viewer. https://netron.app. Accessed: 30 Nov. 2026.
