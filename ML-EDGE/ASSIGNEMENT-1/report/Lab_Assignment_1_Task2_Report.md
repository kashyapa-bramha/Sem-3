# LAB EXPERIMENT 1

## Task 2: Edge Impulse Activity (Magic Wand Gesture Classification)

**Build → Convert → Deploy → Compare: The Foundations of Edge AI**

| Field           | Details                                                        |
| --------------- | -------------------------------------------------------------- |
| Name            | Karthik S Kashyap                                              |
| BITS ID         | 2025AA05388                                                    |
| Course Name     | AIML ZG535 / AML ZC421, Machine Learning on Edge               |
| Assignment      | Lab Assignment 1                                               |
| Module          | Module 1: Foundations of Edge AI                               |
| Lab Number      | Experiment 1 (EC-1)                                            |
| Duration        | 90 to 120 minutes                                              |
| Submission      | eLearn portal within 2 weeks of the session                    |
| Tools           | Edge Impulse Studio, Netron, mobile browser                    |
| Lab Type        | Build • Convert • Deploy • Measure • Compare                   |
| Primary Concept | Edge AI vs Cloud AI: latency, bandwidth, privacy               |

**Institution:** Birla Institute of Technology & Science, Pilani, Work Integrated Learning Programmes Division

# 1. Objective

Task 2 builds a motion-gesture classifier ("magic wand") with Edge Impulse and follows it from data collection to deployment. The assignment specifies these activities:

1. Collect 20 samples for each of four classes: **idle**, **up-down**, **left-right**, and **circle**.
2. Train the neural network.
3. Download the TensorFlow Lite model and view it in Netron.
4. Test the model and perform inference in the cloud and locally on a mobile device.

Every screenshot is pasted with a figure label. All values in this report were read from those screenshots or from the downloaded model files; values calculated from them are marked as derived.

# 2. Background

Edge Impulse is a platform for building machine-learning models for sensor data and deploying them to edge devices [1]. An **impulse** has three stages: raw time-series data, a signal-processing block that turns each window into features, and a learning block that classifies the features. This project uses **spectral analysis** for processing, which describes the signal by its power in frequency bands, and a small fully connected **neural network** for learning.

The model is exported as a TensorFlow Lite file in **int8** form, in which weights and activations are 8-bit integers. The same idea appeared in Task 1, where dynamic-range quantization reduced the MNIST model's weights to 8 bits. Netron is a viewer that displays the layers, tensors, and quantization parameters stored in a model file [2].

# 3. Setup

| Item             | Value                                                                           |
| ---------------- | ------------------------------------------------------------------------------- |
| Platform         | Edge Impulse Studio                                                             |
| Project          | Magic_Wand_Gesture_Classification                                               |
| Target           | Cortex-M4F (shown in the Studio header)                                         |
| Sensor           | Three-axis accelerometer: accX, accY, accZ                                      |
| Classes          | circle, idle, left-right, up-down                                               |
| Sample length    | 4,000 ms                                                                        |
| Sampling rate    | 62.5 Hz                                                                         |
| Model viewer     | Netron (netron.app)                                                             |
| Mobile test      | Edge Impulse mobile client in the phone's browser (`phone.edgeimpulse.com`)     |

# 4. Procedure and Results

## 4.1 Data Collection

The dataset holds 100 samples of 4 s each, split 80% for training and 20% for testing. The data distribution charts show 80,000 ms per class in the training set and 20,000 ms per class in the test set.

![Figure T2-1: Data acquisition, training set: data distribution by label (80 training samples)](../Screenshots/01_Dataset_Collection.png)

*Figure T2-1. Training set data distribution. Each class has 80,000 ms of data.*

![Figure T2-2: Data acquisition, test set: data distribution by label (20 test samples)](../Screenshots/02_Dataset_Split.png)

*Figure T2-2. Test set data distribution. Each class has 20,000 ms of data.*

| Class      | Training duration | Test duration | Training samples (derived) | Test samples (derived) |
| ---------- | ----------------: | ------------: | -------------------------: | ---------------------: |
| circle     |         80,000 ms |     20,000 ms |                         20 |                      5 |
| idle       |         80,000 ms |     20,000 ms |                         20 |                      5 |
| left-right |         80,000 ms |     20,000 ms |                         20 |                      5 |
| up-down    |         80,000 ms |     20,000 ms |                         20 |                      5 |
| **Total**  |        320,000 ms |     80,000 ms |                     **80** |                 **20** |

The sample counts follow from $\text{duration} / 4{,}000\ \text{ms}$ per sample. The training set therefore contains the 20 samples per class required by the assignment, and the 5 test samples per class are an addition. The dataset overview displays 6 min 39 s and 6 min 40 s of data collected, consistent with $100 \times 4\ \text{s} = 400\ \text{s}$.

## 4.2 Impulse Design

![Figure T2-3: Impulse design with time series data, spectral analysis, and classification blocks](../Screenshots/03_Impulse_Design.png)

*Figure T2-3. Impulse design.*

| Stage                | Setting                                                    |
| -------------------- | ---------------------------------------------------------- |
| Time series data     | Input axes: accX, accY, accZ (3)                           |
| Window size          | 4,000 ms                                                   |
| Window increase      | 200 ms (stride)                                            |
| Frequency            | 62.5 Hz                                                    |
| Zero-pad data        | Enabled                                                    |
| Train on data subset | 100%                                                       |
| Processing block     | Spectral Analysis (accX, accY, accZ)                       |
| Learning block       | Classification                                             |
| Output features      | 4 classes: circle, idle, left-right, up-down               |

A 4,000 ms window at 62.5 Hz holds $4.0 \times 62.5 = 250$ readings per axis, or 750 raw values per window across the three axes. Because each sample is 4 s long, each sample produces one window.

## 4.3 Feature Generation

![Figure T2-4: Spectral features: generate features output and feature explorer](../Screenshots/04_Feature_Generation.png)

*Figure T2-4. Feature generation output and feature explorer.*

The feature generation job completed successfully and reported:

| Item                          | Value                                                       |
| ----------------------------- | ----------------------------------------------------------- |
| Data in training set          | 5 min 20 s                                                  |
| Classes                       | 4 (circle, idle, left-right, up-down)                       |
| Training windows              | 80 (20 per class)                                           |
| Calculate feature importance  | Enabled                                                     |
| Normalize features            | Do not normalize data                                       |

In the feature explorer, the four classes appear as separate groups of points: circle at the bottom, idle at the top, left-right at the right, and up-down at the left. This view shows the training windows only, so it does not show how the model performs on new data. The features listed at the top of the feature-importance panel are accY spectral power (1.95 to 5.86 Hz), accZ spectral power (5.86 to 9.77 Hz), accY spectral power (21.48 to 25.39 Hz), accX spectral power (9.77 to 13.67 Hz), and accX spectral power (25.39 to 29.3 Hz).

## 4.4 Neural Network Training

![Figure T2-5: Neural network settings and architecture](../Screenshots/05_Neural_Network_Training.png)

*Figure T2-5. Neural network settings and architecture.*

| Setting                | Value                                              |
| ---------------------- | -------------------------------------------------- |
| Number of training cycles | 30                                              |
| Learned optimizer      | Off                                                |
| Learning rate          | 0.0005                                             |
| Training processor     | CPU                                                |
| Input layer            | 39 features                                        |
| Hidden layers          | Dense (20 neurons), Dense (10 neurons)             |
| Output layer           | 4 classes                                          |

The parameter count follows from the layer sizes:

$$
\underbrace{39 \times 20 + 20}_{800} + \underbrace{20 \times 10 + 10}_{210} + \underbrace{10 \times 4 + 4}_{44} = 1{,}054 \tag{1}
$$

This matches the 1,054 parameters that Netron reports for the downloaded model (Section 4.6).

## 4.5 Training Results

![Figure T2-6: Training performance on the validation set (quantized int8 model): accuracy, loss, confusion matrix, and metrics](../Screenshots/06_Training_Results.png)

*Figure T2-6. Last training performance (validation set), model version Quantized (int8).*

| Metric (validation set, quantized int8)  | Value |
| ---------------------------------------- | ----: |
| Accuracy                                 | 75.0% |
| Loss                                     |  0.70 |
| Area under ROC curve                     |  0.94 |
| Weighted average precision               |  0.83 |
| Weighted average recall                  |  0.75 |
| Weighted average F1 score                |  0.76 |

Confusion matrix (rows are the true class, columns are the predicted class):

| True class \ Predicted | circle | idle | left-right | up-down |
| ---------------------- | -----: | ---: | ---------: | ------: |
| circle                 |   100% |   0% |         0% |      0% |
| idle                   |     0% |  75% |        25% |      0% |
| left-right             |  33.3% |   0% |      66.7% |      0% |
| up-down                |    40% |   0% |         0% |     60% |
| **F1 score**           |   0.73 | 0.86 |       0.67 |    0.75 |

The percentages imply a small validation set. They are consistent with 16 validation windows (circle 4, idle 4, left-right 3, up-down 5), which is 20% of the 80 training windows: 12 correct predictions give $12/16 = 75\%$, and the F1 scores and the weighted precision of 0.83 recompute from these counts. This count is derived and is not displayed in the screenshot.

## 4.6 Downloaded TensorFlow Lite Model and Netron

The model was downloaded from Edge Impulse as the library folder `magic_wand_gesture_classification`. The TensorFlow Lite file is `tflite-model/tflite-model/tflite_learn_1174867_3.tflite`.

```text
File : tflite_learn_1174867_3.tflite
Size : 3,528 bytes (3.45 KiB)
```

*Listing T2-1. Downloaded model file.*

![Figure T2-7: The downloaded TFLite model viewed in Netron](../Screenshots/08_TFLite_Netron.png)

*Figure T2-7. The downloaded model in Netron.*

| Item                | Value read in Netron                                                       |
| ------------------- | -------------------------------------------------------------------------- |
| Graph               | `main`, signature `serving_default`                                        |
| Input               | `serving_default_x:0`, tensor `int8[1,39]`                                 |
| Input quantization  | linear: $0.8518418073654175 \times (q + 108)$                              |
| Layers              | FullyConnected 20x39 + ReLU, FullyConnected 10x20 + ReLU, FullyConnected 4x10, Softmax |
| Output              | `StatefulPartitionedCall:0`, tensor `int8[1,4]`                            |
| Output quantization | linear: $0.00390625 \times (q + 128)$                                      |
| Parameters          | 1,054                                                                      |

The graph in Netron has the architecture trained in Figure T2-5: three fully connected layers with ReLU after the first two and softmax at the output. The same input and output shapes, 8-bit types, and quantization parameters (scale 0.8518418 with zero point $-108$ for the input, and scale 0.00390625 with zero point $-128$ for the output) were also read directly from the model file with the TensorFlow Lite interpreter.

The downloaded package also contains the project's deployment parameters (`model_metadata.h`):

| Parameter                         | Value                                    |
| --------------------------------- | ---------------------------------------- |
| Raw samples per window            | 250 at 62.5 Hz (16 ms interval)          |
| Axes per sample                   | 3                                        |
| Input features to the network     | 39                                       |
| Labels                            | circle, idle, left-right, up-down        |
| Classification threshold          | 0.6                                      |
| Input and output data type        | int8                                     |
| Largest tensor arena              | 2,982 bytes                              |

For comparison, the MNIST model of Task 1 occupied 55,960 bytes after dynamic-range quantization. The gesture model is $55{,}960 / 3{,}528 = 15.9$ times smaller.

## 4.7 Testing in the Cloud

The model was tested in Edge Impulse Studio (cloud) on the 20 held-out test samples.

![Figure T2-8: Model testing results in Edge Impulse Studio (cloud), unoptimized float32 model](../Screenshots/07_Model_Testing_Cloud.png)

*Figure T2-8. Model testing in Edge Impulse Studio, model version Unoptimized (float32).*

| Metric (test set, float32)   | Value  |
| ---------------------------- | -----: |
| Accuracy                     | 45.00% |
| Area under ROC curve         |   0.78 |
| Weighted average precision   |   0.68 |
| Weighted average recall      |   0.55 |
| Weighted average F1 score    |   0.52 |

Confusion matrix (rows are the true class, columns are the classification):

| True class \ Classified | circle | idle | left-right | up-down | uncertain |
| ----------------------- | -----: | ---: | ---------: | ------: | --------: |
| circle                  |   100% |   0% |         0% |      0% |        0% |
| idle                    |     0% |  80% |        20% |      0% |        0% |
| left-right              |    60% |   0% |         0% |      0% |       40% |
| up-down                 |     0% |   0% |        20% |      0% |       80% |
| **F1 score**            |   0.77 | 0.89 |       0.00 |    0.00 |           |

With 5 test samples per class, each sample is worth 5 percentage points. The percentages therefore correspond to 9 correct classifications out of 20 ($45.00\%$): all 5 circle samples and 4 of 5 idle samples. No left-right or up-down sample was classified correctly. Windows are marked **uncertain** when no class reaches the confidence threshold, which is 0.6 in the downloaded model's metadata.

The sample list visible in the screenshot shows nine of the twenty results:

| Sample           | True label | Result      | Classified as |
| ---------------- | ---------- | ----------- | ------------- |
| idle.78bbvc6k    | idle       | 100%        | idle          |
| idle.78bbuumg    | idle       | 0%          | left-right    |
| up-down.78bbu8lu | up-down    | 0%          | uncertain     |
| left-right.78bbt10a | left-right | 0%       | circle        |
| circle.78bbsa7l  | circle     | 100%        | circle        |
| circle.78bbrleu  | circle     | 100%        | circle        |
| left-right.78bbqupp | left-right | 0%       | uncertain     |
| up-down.78bbq8hc | up-down    | 0%          | uncertain     |
| idle.78bbpd5n    | idle       | 100%        | idle          |

## 4.8 Inference on a Mobile Device

The model was also run from a mobile device through the Edge Impulse mobile client in the phone's browser.

![Figure T2-9: Live classification on the mobile device showing per-window class probabilities](../Screenshots/09_Mobile_Inference.jpg)

*Figure T2-9. Mobile classification (`phone.edgeimpulse.com`). The screenshot was taken while sampling was in progress (11 s on the timer).*

The screenshot shows the class probabilities of five classification windows (rows 2 to 6). The last column applies the 0.6 threshold from the downloaded model's metadata:

| Row | circle | idle | left-right | up-down | Highest class | Reaches 0.6 threshold |
| --: | -----: | ---: | ---------: | ------: | ------------- | --------------------- |
|   6 |   0.08 | 0.92 |       0.00 |    0.00 | idle          | Yes                   |
|   5 |   0.74 | 0.04 |       0.13 |    0.10 | circle        | Yes                   |
|   4 |   0.41 | 0.06 |       0.31 |    0.22 | circle        | No                    |
|   3 |   0.81 | 0.03 |       0.11 |    0.05 | circle        | Yes                   |
|   2 |   0.37 | 0.08 |       0.34 |    0.21 | circle        | No                    |

The screenshot does not record which gesture was performed, and it does not show inference latency, so no accuracy or timing is reported for the mobile test.

# 5. Summary of Results

| Stage                  | Data                       | Model version | Result                     |
| ---------------------- | -------------------------- | ------------- | -------------------------- |
| Training               | Validation windows (16, derived) | int8     | Accuracy 75.0%, loss 0.70  |
| Cloud testing          | 20 test samples            | float32       | Accuracy 45.00%            |
| Mobile inference       | Live windows (5 visible)   | Not shown     | Probabilities in Figure T2-9; accuracy not reported |
| Downloaded model       | n/a                        | int8          | 3,528 bytes, 1,054 parameters |

The validation and test results come from different data and different model versions, so they are not directly comparable.

# 6. Observations and Analysis

1. **Circle was recognized best.** It was classified correctly in all of the validation and test samples shown (100% in both confusion matrices). Circle also absorbed errors from other classes: 33.3% of left-right and 40% of up-down validation windows were classified as circle, and 60% of left-right test samples were classified as circle. The circle gesture therefore has the most distinctive signature, but the model also over-predicts it.
2. **Left-right and up-down were the weakest classes.** On the test set neither class had a correct classification (F1 0.00). Left-right samples were classified as circle (60%) or uncertain (40%), and up-down samples as left-right (20%) or uncertain (80%). In validation they reached 66.7% and 60%. This suggests that these two gestures are less reliably separated by the 39 spectral features and the amount of data collected.
3. **The test accuracy (45.00%) is much lower than the validation accuracy (75.0%).** The data in this experiment do not identify the cause, but several conditions could contribute. The training set is small, with only 20 samples per class. Each test sample changes the test accuracy by 5 percentage points. The visible sample timestamps also differ (about 00:17 for training samples and about 20:13 for test samples), so the gestures may have been performed differently. The two figures also describe different model versions (int8 in Figure T2-6 and float32 in Figure T2-8).
4. **The "uncertain" result matters.** Six of the eleven wrong test classifications were uncertain, which means no class reached the 0.6 threshold. In the mobile screenshot, rows 4 and 2 also fall below that threshold, with circle and left-right probabilities of 0.41 and 0.31 in row 4 and 0.37 and 0.34 in row 2. This near-tie between circle and left-right is consistent with the circle and left-right confusion in the confusion matrices. The mobile screenshot does not show which gesture was performed.
5. **The model is very small, which suits edge deployment.** It has 1,054 parameters, a 3,528-byte file, and a 2,982-byte tensor arena, so it targets a microcontroller such as the Cortex-M4F set in the project. Its int8 format follows the same quantization principle that reduced the Task 1 MNIST model to 55,960 bytes.
6. **Edge and cloud differ in where the data goes.** In this activity, the sensor data and test evaluation are stored and run in the Edge Impulse project, whereas an on-device deployment would classify the sensor data locally, as the local inference in Task 1 did. This task did not measure latency or bandwidth for the gesture model, so it does not provide new evidence for those drivers.

# 7. Limitations

- **Small dataset.** 100 samples in total (80 training and 20 test), recorded by one person, so the results describe this project and are not a general measure of gesture classification.
- **Model versions differ between screenshots.** The validation result is for the int8 model and the cloud test result is for the float32 model. The test accuracy of the downloaded int8 model is not shown.
- **Mobile test.** Only five windows are visible, the gesture performed is not recorded, and no latency or accuracy was recorded.
- **No on-device timing.** Inference time on the mobile device or on a microcontroller was not measured.
- **Derived counts.** The validation and test counts were derived from the displayed percentages and checked against the F1 scores. They are not shown directly in Edge Impulse.

# 8. Conclusion

A four-class gesture classifier (idle, up-down, left-right, circle) was built in Edge Impulse from 20 training samples per class, with 5 additional test samples per class. A three-layer neural network with 1,054 parameters was trained on 39 spectral features. The quantized int8 model reached 75.0% validation accuracy, and the float32 model reached 45.00% on the held-out test set, with circle recognized in every test sample and left-right and up-down not recognized correctly. The downloaded TensorFlow Lite model is 3,528 bytes, and Netron confirmed its int8 input of shape [1, 39], its output of shape [1, 4], and its three fully connected layers. The model was tested in the cloud in Edge Impulse Studio and run on a mobile device through the Edge Impulse mobile client. Accuracy is limited mainly by the small dataset and the weak separation of left-right and up-down; collecting more varied samples would be the first improvement to try.

# 9. References

[1] Edge Impulse. https://edgeimpulse.com

[2] Netron, neural network model viewer. https://netron.app

[3] Birla Institute of Technology & Science, Pilani, WILP Division, "Lab Experiment 1: Build, Convert, Deploy, Compare: The Foundations of Edge AI," AIML ZG535 / AML ZC421, Machine Learning on Edge (assignment specification, Task 2).
