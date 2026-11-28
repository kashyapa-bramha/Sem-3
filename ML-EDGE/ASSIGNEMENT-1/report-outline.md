# Lab Experiment 1: Academic Report Outline

Status: structure of the submission report, `report/Lab_Assignment_1_Submission_Report.md`, updated for Section 9 (Submission Requirements) of the handout. Use the assignment, the six implemented programs, the recorded runs (`output/Step-1.txt` to `Step-7.txt` and `output/hardware-details.txt`), and the agreed R1-R5 answers. Do not substitute validation-run timings or the handout's illustrative values.

## Submission requirements (handout Section 9)

| Deliverable | Requirement | How this plan covers it |
|---|---|---|
| PDF report | Tasks 1 and 2 documented with the submission template; implementation methodology and explanations; comparison tables and analysis; screenshots of execution and outputs; observations and conclusions | The report is written in Markdown for manual conversion to Word and PDF. Section 1 follows the template cover. Sections 2-16 cover Task 1, including the execution order (5.2), the inference drawn from each output (12.9), and the comparison tables (12.5, 13). Section 17 covers Task 2. Screenshot positions are numbered figures (see Screenshot plan). |
| Jupyter or Colab notebook (.ipynb) | Executable notebook covering Build, Convert, Deploy, Measure, Compare, with source code, outputs, measurements, comparison tables, and visualisations | Not yet created. Its outputs must match the values in the report. |
| Submission | Both files through the eLearn portal before the deadline | Pending. |

| Section | Planned content and evidence |
|---|---|
| 1. Title | Cover page following the submission template: Name, BITS ID, course name (AIML ZG535 / AML ZC421), assignment, module, lab number, duration, submission, tools, lab type, and primary concept, then the abstract. |
| 2. Objective | Compare the same quantized MNIST CNN locally and through a localhost HTTP service. State what is measured: file size, inference latency, client RTT, and request-body bytes. |
| 3. Learning Outcomes | Map training, conversion, local inference, API deployment, measurement, and tier selection to the artifacts or results that demonstrate each outcome. |
| 4. Introduction and Background | Introduce the factory's 100 ms decision budget; explain latency, bandwidth, privacy, and connectivity. Identify the factory story as motivation and localhost as a cloud simulation. |
| 5. Experimental Environment | Record Windows 11 Enterprise build 26200, Python 3.12.10 (64-bit), VS Code, assignment virtual environment, and verified library versions. Identify the laptop CPU as the execution device for both paths. Add the CPU (13th Gen Intel Core i7-13850HX, 20 cores, 28 logical processors) and memory (63.6 GB). Section 5.2 lists the execution order and what each program does. **Evidence:** Figure 1 (hardware details). |
| 6. CNN Model Architecture | Table of layer, output shape, and parameter count: convolution with 8 filters, max pooling, flatten, dense 32, softmax 10. Use the verified total of 50,618 parameters, not the handout's approximate count. **Evidence:** model summary, shown in Figure 2. |
| 7. Model Training and Evaluation | Describe `build_model.py`: normalized float32 images with one grayscale channel; 54,000 training, 6,000 validation, 10,000 test images; Adam, sparse categorical cross-entropy, five epochs, batch size 64. Report 97.97% Keras test accuracy, the per-epoch training log, and the saved benchmark sample's true label, 7. **Evidence:** Figure 2. |
| 8. TensorFlow Lite Conversion and Quantization | Describe `convert_to_tflite.py`, dynamic-range optimization of eligible weights, and the saved FlatBuffer. Define compression as original archive bytes divided by TFLite bytes: 637,645 / 55,960 = 11.39 (rounded). Section 8.1 compares the Keras, FP32 TFLite, and quantized models on the full test set (97.97%, 97.97%, 97.98%) and separates the 3.09 and 3.68 size factors. **Evidence:** Figures 3 and 4. |
| 9. Edge Inference Implementation | Trace `local_inference.py`: allocate tensors once, load the saved image, invoke locally, and read the output scores. Explain the missing-sample error and zero network upload. **Evidence:** Figure 5. |
| 10. Cloud Inference Implementation | Trace `cloud_client.py` and `cloud_server.py`: health check, flattened JSON pixels, POST `/infer`, float32 reconstruction, shared interpreter, JSON response. Distinguish the server's 3,136 decoded pixel bytes from 5,687 serialized request-body bytes. **Evidence:** Figure 6 (server and health response) and Figure 7 (client report). |
| 11. Experimental Methodology | Diagram the two timing intervals: edge input copy through inference completion; client POST through receipt of response. Show the separate server compute timer. Explain the common sample, one excluded warm-up and 100 timed calls per path, `perf_counter`, mean, median, p95, and sequential throughput. |
| 12. Results | Reproduce the assignment's measurement table and quick-reference checklist from `results.md`. Use Step 5 for paired edge/RTT results and identify Step 4b as the source for server compute. Preserve standalone statistics separately, including Step 3 maximum latency. Mark unavailable measurements explicitly. Section 12.9 states the inference drawn from each step's output, as Task 1 requires. |
| 13. Edge vs Cloud Comparison | Use `compare_results.py` output: Step 5 mean edge 0.0071 ms versus RTT 17.0738 ms; edge advantage 17.0667 ms from displayed means; speedup 2,408.2x from unrounded means. Include median, p95, throughput, network requirement, and matching predictions. **Evidence:** Figure 8. |
| 14. Bandwidth Calculations | Separate measured payload from derived rate: 5,687 bytes/request multiplied by 30 requests/s and divided by 1,024 gives 166.61 KiB/s. Contrast with zero local upload; exclude headers and responses. Keep the hypothetical CCTV calculation under R3. |
| 15. Reflection Questions R1-R5 | Use the reflection plan below; label measured, calculated, and expected results distinctly. |
| 16. Discussion | Explain what the placement comparison isolates and what it does not: HTTP overhead is not pure transit, the size ratio compares whole files, and no FP32-versus-quantized timing comparison was performed (accuracy and size were compared in Section 8.1). Address one repeated image, one machine, and no WAN or embedded hardware test. |
| 17. Task 2: Edge Impulse Activity | Magic-wand gesture classifier with four classes (idle, up-down, left-right, circle) and 20 samples each; train the neural network; download the TFLite model and view it in Netron; test and run inference in the cloud and locally on mobile. Results and screenshots must come from the student's own Edge Impulse project (Figures T2-1 to T2-8); no values are supplied in this plan. |
| 18. Conclusion | Summarize the observed agreement on one digit, measured storage reduction, local latency advantage, and avoided image upload. Do not generalize to all models, devices, or safety deadlines. |
| 19. References | Cite the assignment as the primary source and identify the implementation and terminal results as original experimental evidence. Include only supplied references actually used; do not imply that every work in the handout was consulted. |

## Reflection plan

| Question | Planned argument |
|---|---|
| R1: Latency | Use the Step 5 means of 0.0071 ms (edge) and 17.0738 ms (cloud RTT). Compare with the 100 ms factory and under-10 ms automotive budgets. Separate average performance from a deadline guarantee. |
| R2: Privacy | Use the agreed examples: hospital bedside monitoring (HIPAA), smart-speaker audio (GDPR Article 25), and Singapore workplace access control (PDPA). Identify sensitive data, exposure avoided, and residual obligations for each. |
| R3: Bandwidth economics | Show decimal-unit calculations for 500 cameras at 25 FPS, assuming 50 KB per transmitted frame. Compare 5 Gb/s with 100 kb/s for one-byte labels; derive 4.9999 Gb/s saved and 99.998% reduction. Discuss link capacity, storage, edge costs, and loss of footage. Label these as scenario calculations. |
| R4: Resilience | Distinguish a stopped service from a network outage. Contrast cloud dependency with local availability; use the mine, aircraft, and air-gapped facility examples. **Evidence:** observed connection-refused failure of the cloud client and successful local inference with the server stopped (Figure 9). |
| R5: Placement | Give tier, primary driver, and alternatives for all four cases: keyword spotting (edge/privacy), monthly outcomes analysis (approved cloud/privacy), collision avoidance (edge/latency), and payment fraud detection (regional fog/latency). State the conditions behind the cloud and fog recommendations. |

## Screenshot plan

The handout requires screenshots. Each is pasted at the matching marker in the report.

| Figure | Content | Source |
|---|---|---|
| 1 | Hardware details | `output/hardware-details.txt` |
| 2 | Step 1 console output: model summary, five epochs, test accuracy | `output/Step-1.txt` |
| 3 | Step 2 conversion summary | `output/Step-2.txt` |
| 4 | Step 7 accuracy and size evaluation | `output/Step-7.txt` |
| 5 | Step 3 edge inference report | `output/Step-3.txt` |
| 6 | Step 4a server startup and health response | Capture while the server runs (not in the output files) |
| 7 | Step 4b cloud client report | `output/Step-4.txt` |
| 8 | Step 5 comparison table | `output/Step-5.txt` |
| 9 | Step 6 cloud failure and local success | `output/Step-6.txt` |
| T2-1 to T2-8 | Edge Impulse data, impulse, training, confusion matrix, model download, Netron, cloud test, mobile inference | The student's Edge Impulse project |

## Before finalization

- **Task 2 evidence:** Complete the Edge Impulse project (20 samples for each of idle, up-down, left-right, and circle), and fill the Section 17 result fields and Figures T2-1 to T2-8 from it. Do not estimate results. The R4 test is complete (Figure 9).
- **Cover page and notebook:** Enter Name and BITS ID on the cover page. The notebook (.ipynb) is a separate deliverable, and its executed outputs must match the values in the report. Either build the notebook first and copy its outputs into the report, or run it once and refresh the report's measured values from that run.
- **R5 framework:** The handout refers to the module's five decision questions but does not reproduce them. If exact mapping to their wording is required, provide the relevant slide or excerpt; otherwise use the supplied constraints and agreed answers.
- **Screenshots:** Capture each screenshot in the plan above and paste it at the matching marker. The listings reproduce the text of the same outputs. Redact personal paths and never include credential-bearing package-index logs.
- **Not measured (stated as limitations):** WAN latency, pure network transit time, FP32 TFLite latency, Step 4b RTT median and maximum, and end-to-end camera latency. Hardware and quantized accuracy are now recorded.