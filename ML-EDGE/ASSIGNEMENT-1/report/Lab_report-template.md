
# LAB EXPERIMENT 1

## Build → Convert → Deploy → Compare: The Foundations of Edge AI

**Birla Institute of Technology & Science, Pilani**
**Work Integrated Learning Programmes Division**

**Course:** AIML ZG535 / AML ZC421 — Machine Learning on the Edge
**Module:** Module 1 — Foundations of Edge AI
**Lab Number:** Experiment 1 (EC-1)

| Field              | Details                                                    |
| ------------------ | ---------------------------------------------------------- |
| Student Name       | [Enter name]                                               |
| BITS ID            | [Enter BITS ID]                                            |
| Course             | AIML ZG535 / AML ZC421                                     |
| Lab Assignment     | Lab Assignment 1 — Module 1                               |
| Experiment         | Experiment 1 (EC-1)                                        |
| Lab Duration       | 90–120 minutes                                            |
| Date of Experiment | [Enter date]                                               |
| Tools Used         | Python, TensorFlow, TensorFlow Lite, FastAPI, Edge Impulse |
| Lab Type           | Build → Convert → Deploy → Measure → Compare           |

---

# 1. Introduction

[Write a brief introduction to Edge AI and explain the motivation for performing inference locally instead of relying entirely on cloud-based AI services.]

---

# 2. Objectives

The objectives of this experiment were:

1. To build and train a lightweight machine learning model using TensorFlow/Keras.
2. To convert the trained model into TensorFlow Lite format.
3. To execute inference using TensorFlow Lite and simulate edge deployment.
4. To deploy the model through a cloud-style REST API using FastAPI.
5. To measure and compare local inference latency and cloud round-trip latency.
6. To evaluate bandwidth requirements and privacy implications of cloud inference.
7. To understand the Edge–Cloud continuum.
8. To develop an accelerometer-based gesture classification model using Edge Impulse.
9. To deploy and test the gesture classification model in TensorFlow Lite format.
10. To evaluate model performance through cloud and mobile testing.

---

# 3. Experimental Setup

## 3.1 Hardware

| Parameter         | Details                                |
| ----------------- | -------------------------------------- |
| Computer / Laptop | [Enter details]                        |
| Processor         | [Enter processor]                      |
| RAM               | [Enter RAM]                            |
| Operating System  | [Enter OS and version]                 |
| Mobile Device     | [Enter device used for Task 2 testing] |

## 3.2 Software and Tools

| Software / Tool    | Version / Details    |
| ------------------ | -------------------- |
| Python             | [Version]            |
| TensorFlow         | [Version]            |
| TensorFlow Lite    | [Version]            |
| NumPy              | [Version]            |
| FastAPI            | [Version]            |
| Uvicorn            | [Version]            |
| Edge Impulse       | Web platform         |
| Netron             | [Version / platform] |
| Mobile Application | [Application used]   |

## 3.3 Experimental Methodology

[Briefly describe the overall approach followed in the experiment.]

The experiment was divided into two tasks:

- Task 1: Build, convert, deploy, measure and compare an image classification model.
- Task 2: Collect accelerometer data, train a gesture classifier, deploy the model and test it on cloud and mobile platforms.

---

# 4. Task 1 — Foundations of Edge AI

## 4.1 Task Objective

[Describe the objective of Task 1.]

The objective was to develop a lightweight CNN model using the MNIST dataset, convert it into TensorFlow Lite format, execute inference locally, and compare its performance with cloud-based inference.

---

## 4.2 Dataset Description

### MNIST Dataset

| Parameter         | Details        |
| ----------------- | -------------- |
| Dataset           | MNIST          |
| Training Samples  | [Enter number] |
| Testing Samples   | [Enter number] |
| Image Dimensions  | 28 × 28       |
| Number of Classes | 10             |
| Classes           | Digits 0–9    |
| Input Format      | [Enter format] |

[Briefly explain the MNIST dataset.]

---

## 4.3 Build — Model Development and Training

### Model Architecture

[Describe the model architecture.]

| Layer             | Configuration |
| ----------------- | ------------- |
| Input Layer       | [Details]     |
| Convolution Layer | [Details]     |
| Activation        | [Details]     |
| Pooling Layer     | [Details]     |
| Flatten Layer     | [Details]     |
| Dense Layer       | [Details]     |
| Output Layer      | [Details]     |

### Training Configuration

| Parameter     | Value   |
| ------------- | ------- |
| Optimizer     | [Enter] |
| Loss Function | [Enter] |
| Epochs        | [Enter] |
| Batch Size    | [Enter] |
| Learning Rate | [Enter] |

### Training Results

| Metric            | Value   |
| ----------------- | ------- |
| Training Accuracy | [Enter] |
| Test Accuracy     | [Enter] |
| Training Loss     | [Enter] |
| Test Loss         | [Enter] |

### Screenshot 1 — Model Training

[Insert Screenshot]

**Figure 1:** Model training and evaluation output.

### Observations

[Describe the training behaviour and model performance.]

---

## 4.4 Convert — TensorFlow Lite Model Conversion

### Conversion Method

[Explain how the Keras model was converted to TensorFlow Lite.]

### Quantization

| Parameter             | Details                   |
| --------------------- | ------------------------- |
| Original Model Format | [Keras / SavedModel]      |
| Converted Format      | TensorFlow Lite (.tflite) |
| Optimization          | [Enter]                   |
| Quantization Type     | [Enter]                   |

### Model Size Comparison

| Model                 | File Size |
| --------------------- | --------: |
| Original Model        |   [Enter] |
| TensorFlow Lite Model |   [Enter] |
| Compression Ratio     |   [Enter] |

### Screenshot 2 — Model Conversion

[Insert Screenshot]

**Figure 2:** TensorFlow Lite model conversion output.

### Observations

[Describe the conversion process and reduction in model size.]

---

## 4.5 Deploy — Local Edge Inference

### Deployment Method

[Explain how the TensorFlow Lite model was loaded and executed using the TFLite Interpreter.]

### Inference Configuration

| Parameter            | Value                       |
| -------------------- | --------------------------- |
| Model                | [Enter model filename]      |
| Runtime              | TensorFlow Lite Interpreter |
| Device               | [Enter device]              |
| Number of Inferences | [Enter]                     |
| Warm-up Runs         | [Enter]                     |

### Local Inference Results

| Metric              |     Result |
| ------------------- | ---------: |
| Mean Latency        | [Enter] ms |
| Median Latency      | [Enter] ms |
| P95 Latency         | [Enter] ms |
| Maximum Latency     | [Enter] ms |
| Throughput          |    [Enter] |
| Prediction Accuracy |    [Enter] |

### Screenshot 3 — Local Inference

[Insert Screenshot]

**Figure 3:** Local inference execution and performance measurement.

### Observations

[Explain local inference performance.]

---

## 4.6 Cloud Inference

### Architecture

[Describe the cloud inference architecture.]

The cloud inference setup consisted of:

- FastAPI server
- TensorFlow Lite model
- REST API endpoint
- Python client
- HTTP request and response mechanism

### Cloud Inference Workflow

[Explain the flow of data from the client to the server and back.]

### Screenshot 4 — Cloud Server

[Insert Screenshot]

**Figure 4:** FastAPI cloud inference server running.

### Screenshot 5 — Cloud Client

[Insert Screenshot]

**Figure 5:** Cloud client sending inference requests and receiving predictions.

---

## 4.7 Measure — Performance Measurements

### Edge Inference

| Metric          |      Value |
| --------------- | ---------: |
| Mean Latency    | [Enter] ms |
| Median Latency  | [Enter] ms |
| P95 Latency     | [Enter] ms |
| Maximum Latency | [Enter] ms |
| Throughput      |    [Enter] |

### Cloud Inference

| Metric                 |      Value |
| ---------------------- | ---------: |
| Server Compute Latency | [Enter] ms |
| Mean Round-Trip Time   | [Enter] ms |
| Median RTT             | [Enter] ms |
| P95 RTT                | [Enter] ms |
| Throughput             |    [Enter] |

---

## 4.8 Compare — Edge vs Cloud

### Performance Comparison

| Measurement           |    Edge |   Cloud |
| --------------------- | ------: | ------: |
| Mean Latency          | [Enter] | [Enter] |
| Median Latency        | [Enter] | [Enter] |
| P95 Latency           | [Enter] | [Enter] |
| Maximum Latency       | [Enter] | [Enter] |
| Throughput            | [Enter] | [Enter] |
| Network Dependency    |      No |     Yes |
| Data Transmission     |      No |     Yes |
| Bandwidth per Request | [Enter] | [Enter] |

### Derived Measurements

| Parameter                      |        Result |
| ------------------------------ | ------------: |
| Edge Speedup Factor            |       [Enter] |
| Bandwidth per Request          | [Enter] bytes |
| Equivalent Bandwidth at 30 FPS |       [Enter] |
| Edge Prediction Matches Cloud  |    [Yes / No] |

### Screenshot 6 — Comparison Results

[Insert Screenshot]

**Figure 6:** Edge versus cloud inference comparison.

### Analysis

[Explain the differences observed between local inference and cloud inference.]

Discuss:

- Latency
- Network overhead
- Bandwidth
- Throughput
- Reliability
- Privacy
- Scalability

---

# 5. Task 1 — Results and Performance Analysis

## 5.1 Latency Analysis

[Explain the measured latency differences between edge and cloud inference.]

## 5.2 Bandwidth Analysis

[Explain the data transmission requirements of cloud inference.]

## 5.3 Privacy Analysis

[Discuss what information is transmitted during cloud inference and how local inference reduces data exposure.]

## 5.4 Connectivity Analysis

[Discuss the impact of network availability on cloud inference.]

## 5.5 Overall Edge vs Cloud Comparison

| Factor       | Edge AI    | Cloud AI   |
| ------------ | ---------- | ---------- |
| Latency      | [Analysis] | [Analysis] |
| Bandwidth    | [Analysis] | [Analysis] |
| Privacy      | [Analysis] | [Analysis] |
| Connectivity | [Analysis] | [Analysis] |
| Scalability  | [Analysis] | [Analysis] |
| Deployment   | [Analysis] | [Analysis] |

---

# 6. Task 1 — Reflection Questions

## R1 — Latency and Real-Time Constraints

The factory assembly line in the opening story runs at 600 parts per minute (one part every 100 ms). Using your measured edge mean latency and cloud RTT, which system meets this requirement?

Now consider an autonomous vehicle that requires pedestrian detection in under 10 ms. What does your experiment imply for cloud AI in automotive safety applications?

### Answer

[Write your answer here.]

Include:

- Measured Edge latency
- Measured Cloud RTT
- Comparison with 100 ms requirement
- Comparison with 10 ms automotive requirement
- Implications for safety-critical applications

---

## R2 — Privacy and Data Sovereignty

In the cloud scenario, raw image pixel values are serialised and transmitted to the server.

Identify three real-world applications — beyond factory inspection — where this would create unacceptable privacy risks.

For each:

1. Identify the application.
2. Identify the applicable regulation (GDPR Article 25, HIPAA, or PDPA).
3. Explain the privacy risk.
4. Explain how on-device inference architecturally eliminates the compliance exposure.

### Answer

| Application   | Privacy Risk | Applicable Regulation | How Edge AI Reduces Exposure |
| ------------- | ------------ | --------------------- | ---------------------------- |
| Application 1 | [Enter]      | [Enter]               | [Enter]                      |
| Application 2 | [Enter]      | [Enter]               | [Enter]                      |
| Application 3 | [Enter]      | [Enter]               | [Enter]                      |

### Discussion

[Write your explanation.]

---

## R3 — Bandwidth Economics

Your 28 × 28 MNIST image requires approximately 6 KB of JSON payload.

A smart city deploys 500 CCTV cameras capturing 1080p video at 25 FPS. Assume H.264 compression produces 50 KB per keyframe.

### Calculation 1 — Cloud Inference Bandwidth

Calculate the total uplink bandwidth required if all inference is done in the cloud.

**Given:**

- Number of cameras = 500
- Frame rate = 25 FPS
- Compressed keyframe size = 50 KB

**Calculation:**

[Show calculation.]

**Total bandwidth required:**

[Enter result.]

### Calculation 2 — Edge AI Bandwidth

Calculate how much bandwidth edge AI would save if each camera transmitted only a 1-byte class label.

**Calculation:**

[Show calculation.]

**Bandwidth required with Edge AI:**

[Enter result.]

**Bandwidth saved:**

[Enter result.]

### Economic and Infrastructure Implications

[Discuss the infrastructure and economic implications of this reduction.]

Include:

- Network infrastructure
- Cloud storage
- Data transmission cost
- Network congestion
- Scalability
- Processing requirements

---

## R4 — Connectivity and Resilience

Stop your cloud server (Ctrl+C). Attempt to run cloud_client.py and observe the error. Now run local_inference.py and observe it succeeds.

### Experimental Observation

| Scenario             | Result         |
| -------------------- | -------------- |
| Cloud Server Running | [Enter result] |
| Cloud Server Stopped | [Enter result] |
| Local Inference      | [Enter result] |

### Answer

What does this demonstrate about the availability requirements of edge vs cloud AI?

[Write your answer.]

Give three operational environments — beyond a network outage — where offline operation is non-negotiable.

| Environment   | Why Offline Operation Is Required |
| ------------- | --------------------------------- |
| Environment 1 | [Enter]                           |
| Environment 2 | [Enter]                           |
| Environment 3 | [Enter]                           |

---

## R5 — Edge–Cloud Continuum

Module 1 introduced a five-question decision framework for choosing the appropriate AI tier.

Apply it to each of the following scenarios.

State which tier (Edge / Fog / Cloud) you recommend and which of the four constraints (latency, bandwidth, privacy, connectivity) is the primary decision driver.

### Scenario Analysis

| Scenario                                                        | Recommended Tier     | Primary Constraint | Justification |
| --------------------------------------------------------------- | -------------------- | ------------------ | ------------- |
| (a) Always-on keyword spotting on a smart speaker               | [Edge / Fog / Cloud] | [Enter]            | [Enter]       |
| (b) Monthly batch analysis of patient outcome records           | [Edge / Fog / Cloud] | [Enter]            | [Enter]       |
| (c) Industrial robot arm collision avoidance                    | [Edge / Fog / Cloud] | [Enter]            | [Enter]       |
| (d) Real-time credit card fraud detection at a payment terminal | [Edge / Fog / Cloud] | [Enter]            | [Enter]       |

### Discussion

[Explain the reasoning behind your selections.]

---

# 7. Task 2 — Edge Impulse Magic Wand Gesture Classification

## 7.1 Objective

[Describe the objective of Task 2.]

The objective was to collect accelerometer time-series data for four gesture classes, develop a classification model using Edge Impulse, generate a TensorFlow Lite model, and evaluate the model through cloud and mobile inference.

---

## 7.2 Dataset Collection

### Gesture Classes

| Class           | Description         | Training Samples | Test Samples |   Total |
| --------------- | ------------------- | ---------------: | -----------: | ------: |
| Circle          | Circular movement   |          [Enter] |      [Enter] | [Enter] |
| Idle            | No movement         |          [Enter] |      [Enter] | [Enter] |
| Left-right      | Horizontal movement |          [Enter] |      [Enter] | [Enter] |
| Up-down         | Vertical movement   |          [Enter] |      [Enter] | [Enter] |
| **Total** |                     |          [Enter] |      [Enter] | [Enter] |

### Data Collection Methodology

[Describe the device used, how gestures were performed, sample duration, and how the samples were collected.]

### Screenshot 7 — Dataset Collection

[Insert Screenshot]

**Figure 7:** Gesture dataset collected in Edge Impulse.

### Observations

[Describe the data collection process.]

---

## 7.3 Impulse Design

### Impulse Configuration

| Component        | Configuration                  |
| ---------------- | ------------------------------ |
| Input Block      | Accelerometer Time-Series Data |
| Input Axes       | X, Y, Z                        |
| Window Size      | [Enter] ms                     |
| Window Stride    | [Enter] ms                     |
| Frequency        | [Enter] Hz                     |
| Processing Block | Spectral Features              |
| Learning Block   | Classification                 |

### Screenshot 8 — Impulse Design

[Insert Screenshot]

**Figure 8:** Edge Impulse Impulse configuration.

### Observations

[Explain the selected configuration.]

---

## 7.4 Feature Generation

### Processing Configuration

| Parameter                | Value                |
| ------------------------ | -------------------- |
| Processing Block         | Spectral Features    |
| Scale Axes               | [Enter]              |
| Input Decimation Ratio   | [Enter]              |
| Filter Type              | [Enter]              |
| Analysis Type            | [Enter]              |
| FFT Length               | [Enter]              |
| Log Spectrum             | [Enabled / Disabled] |
| Overlap FFT Frames       | [Enabled / Disabled] |
| Low Frequency Resolution | [Enabled / Disabled] |

### Screenshot 9 — Spectral Feature Parameters

[Insert Screenshot]

**Figure 9:** Spectral feature configuration.

### Screenshot 10 — Feature Explorer

[Insert Screenshot]

**Figure 10:** Feature Explorer showing gesture class distribution.

### Observations

[Explain the feature distribution and class separation.]

---

## 7.5 Neural Network Training

### Training Configuration

| Parameter                   | Value   |
| --------------------------- | ------- |
| Number of Training Cycles   | [Enter] |
| Learning Rate               | [Enter] |
| Training Processor          | [Enter] |
| Neural Network Architecture | [Enter] |
| Input Features              | [Enter] |
| Hidden Layers               | [Enter] |
| Output Classes              | 4       |

### Training Results

| Metric              |   Value |
| ------------------- | ------: |
| Training Accuracy   | [Enter] |
| Validation Accuracy | [Enter] |
| Loss                | [Enter] |
| F1 Score            | [Enter] |

### Screenshot 11 — Neural Network Training

[Insert Screenshot]

**Figure 11:** Neural network training configuration.

### Screenshot 12 — Training Results

[Insert Screenshot]

**Figure 12:** Model training results and validation performance.

### Observations

[Discuss the training performance.]

---

## 7.6 Model Testing

### Test Dataset

| Gesture Class   | Number of Test Samples |
| --------------- | ---------------------: |
| Circle          |                [Enter] |
| Idle            |                [Enter] |
| Left-right      |                [Enter] |
| Up-down         |                [Enter] |
| **Total** |                [Enter] |

### Testing Results

| Metric                     |   Value |
| -------------------------- | ------: |
| Accuracy                   | [Enter] |
| Weighted Average Precision | [Enter] |
| Weighted Average Recall    | [Enter] |
| Weighted Average F1 Score  | [Enter] |
| Area Under ROC Curve       | [Enter] |

### Confusion Matrix

[Insert confusion matrix.]

### Screenshot 13 — Model Testing Results

[Insert Screenshot]

**Figure 13:** Model testing results and confusion matrix.

### Analysis

[Discuss the results.]

Explain:

- Which gestures were correctly classified?
- Which gestures were confused?
- Which classes achieved the best performance?
- Which classes achieved the poorest performance?
- What may have caused misclassification?

---

## 7.7 Model Deployment

### Deployment Configuration

| Parameter         | Details         |
| ----------------- | --------------- |
| Deployment Target | [Enter]         |
| Inference Engine  | [Enter]         |
| Model Format      | TensorFlow Lite |
| Optimization      | [Enter]         |
| Quantization      | [Enter]         |
| Model Filename    | [Enter]         |
| Model Size        | [Enter]         |

### Screenshot 14 — Deployment Configuration

[Insert Screenshot]

**Figure 14:** Edge Impulse deployment configuration.

### Screenshot 15 — Downloaded Model

[Insert Screenshot, if available.]

**Figure 15:** Downloaded TensorFlow Lite model.

---

## 7.8 Model Architecture Inspection Using Netron

[Describe how the downloaded TensorFlow Lite model was opened and inspected using Netron.]

### Screenshot 16 — Netron Architecture

[Insert Screenshot]

**Figure 16:** TensorFlow Lite model architecture visualised using Netron.

### Observations

[Describe the model architecture and relevant layers/operators.]

---

## 7.9 Cloud Testing

### Testing Methodology

[Explain how the model was tested using the Edge Impulse cloud environment.]

### Cloud Testing Results

| Test   | Expected Class | Predicted Class | Correct / Incorrect |
| ------ | -------------- | --------------- | ------------------- |
| Test 1 | [Enter]        | [Enter]         | [Enter]             |
| Test 2 | [Enter]        | [Enter]         | [Enter]             |
| Test 3 | [Enter]        | [Enter]         | [Enter]             |
| Test 4 | [Enter]        | [Enter]         | [Enter]             |
| Test 5 | [Enter]        | [Enter]         | [Enter]             |

### Screenshot 17 — Cloud Testing

[Insert Screenshot]

**Figure 17:** Cloud-based model inference testing.

### Observations

[Describe the predictions and cloud test performance.]

---

## 7.10 Mobile Testing

### Mobile Testing Setup

| Parameter         | Details         |
| ----------------- | --------------- |
| Mobile Device     | [Enter]         |
| Operating System  | [Enter]         |
| Application       | [Enter]         |
| Model             | [Enter]         |
| Deployment Format | TensorFlow Lite |

### Testing Results

| Gesture    | Expected Prediction | Observed Prediction | Result  |
| ---------- | ------------------- | ------------------- | ------- |
| Circle     | Circle              | [Enter]             | [Enter] |
| Idle       | Idle                | [Enter]             | [Enter] |
| Left-right | Left-right          | [Enter]             | [Enter] |
| Up-down    | Up-down             | [Enter]             | [Enter] |

### Screenshot 18 — Mobile Testing

[Insert Screenshot]

**Figure 18:** Gesture classification running locally on a mobile device.

### Observations

[Describe the mobile inference results.]

---

# 8. Task 2 — Results and Observations

## 8.1 Model Performance

[Summarise the gesture classification performance.]

## 8.2 Class-wise Performance

| Gesture    | Performance | Observations |
| ---------- | ----------- | ------------ |
| Circle     | [Enter]     | [Enter]      |
| Idle       | [Enter]     | [Enter]      |
| Left-right | [Enter]     | [Enter]      |
| Up-down    | [Enter]     | [Enter]      |

## 8.3 Limitations

[Discuss dataset size, gesture consistency, class overlap, sensor variability, model limitations and possible improvements.]

## 8.4 Improvements

[Suggest improvements such as:]

- Increasing training samples
- Collecting samples from different users
- Varying gesture speed
- Improving gesture consistency
- Increasing test samples
- Tuning the impulse configuration
- Optimizing the neural network

---

# 9. Overall Learning and Comparison

## 9.1 Comparison Between Task 1 and Task 2

| Parameter             | Task 1                       | Task 2                          |
| --------------------- | ---------------------------- | ------------------------------- |
| Application           | Image Classification         | Gesture Classification          |
| Dataset               | MNIST                        | Accelerometer Data              |
| Input Type            | Image                        | Time-Series Sensor Data         |
| Model                 | CNN                          | [Enter model type]              |
| Framework             | TensorFlow / Keras           | Edge Impulse                    |
| Deployment Format     | TensorFlow Lite              | TensorFlow Lite                 |
| Inference Environment | Laptop CPU                   | Mobile Device                   |
| Main Objective        | Edge vs Cloud comparison     | Gesture classification          |
| Performance Metric    | Latency, bandwidth, accuracy | Accuracy, precision, recall, F1 |
| Deployment            | Local and cloud              | Cloud and mobile                |

## 9.2 Key Learnings

[Describe the key concepts learned through the two experiments.]

Include:

- Model development
- Model conversion
- Quantization
- Edge inference
- Cloud inference
- Latency
- Bandwidth
- Privacy
- Sensor data processing
- Feature extraction
- Deployment
- Model testing

## 9.3 Edge AI Applications

[Discuss potential real-world applications of Edge AI based on the two experiments.]

---

# 10. Conclusion

[Write your overall conclusion for Lab Experiment 1.]

The conclusion should summarise:

- What was accomplished in Task 1
- What was accomplished in Task 2
- Major experimental results
- Edge vs Cloud observations
- Gesture classification observations
- Limitations encountered
- Key learnings about Machine Learning on the Edge

---

# 11. References

1. [Reference 1]
2. [Reference 2]
3. [Reference 3]
4. TensorFlow Lite Documentation — https://www.tensorflow.org/lite
5. FastAPI Documentation — https://fastapi.tiangolo.com/
6. Edge Impulse Documentation — https://docs.edgeimpulse.com/
7. Netron — https://netron.app/

---

# 12. Appendix

## Appendix A — Task 1 Screenshots

### A.1 Model Training

[Insert screenshot]

### A.2 TFLite Conversion

[Insert screenshot]

### A.3 Local Inference

[Insert screenshot]

### A.4 Cloud Server

[Insert screenshot]

### A.5 Cloud Client

[Insert screenshot]

### A.6 Performance Comparison

[Insert screenshot]

---

## Appendix B — Task 2 Screenshots

### B.1 Data Collection

[Insert screenshot]

### B.2 Impulse Design

[Insert screenshot]

### B.3 Feature Generation

[Insert screenshot]

### B.4 Neural Network Training

[Insert screenshot]

### B.5 Model Testing

[Insert screenshot]

### B.6 Deployment

[Insert screenshot]

### B.7 Netron Architecture

[Insert screenshot]

### B.8 Cloud Testing

[Insert screenshot]

### B.9 Mobile Testing

[Insert screenshot]

---

## Appendix C — Supporting Files

| File       | Description   |
| ---------- | ------------- |
| [Filename] | [Description] |
| [Filename] | [Description] |
| [Filename] | [Description] |

---

**End of Lab Experiment 1 Report**
