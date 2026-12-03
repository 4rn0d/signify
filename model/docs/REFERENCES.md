# Signify — references and resources

Every external resource the project has used, from the first commit
(22 September 2026) to today: datasets, papers, models, software, and the
web pages consulted along the way. **Add each new resource here when it is
first used**, with its date and what it was used for.

The list was rebuilt on 2 December 2026 from the docs, the code, the
dependency files and the full record of the project's web searches and page
reads. Dates are the first day a resource was used or consulted.

Kinds of use:

- **Used**: the project depends on it, or its numbers or method shaped a
  decision.
- **Consulted**: read and weighed, not adopted.
- **Background**: a standard method the code implements. It was not looked up
  during the project; it is listed so that a report can cite it.

---

## 1. Datasets

### Used

| Dataset | Links | First used | Used for | Licence and notes |
|---|---|---|---|---|
| **ASL Alphabet** (Kaggle) | [Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) | Oct 2026 | Alphabet phase: 28 classes (A–Z, `del`, `space`), 84,000 training images, one test photo per letter (`FINDINGS.md`) | Identified from its folder layout (`asl_alphabet_train/`, `A_test.jpg`); how it was downloaded was not recorded |
| **WLASL** (Li et al., WACV 2020) | [paper](https://arxiv.org/abs/1910.11006) · [GitHub](https://github.com/dxli94/WLASL) · [`WLASL_v0.3.json`](https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json) | 2026-10-06 | Word phase on 50 signs, now closed (`WLASL.md`) | The JSON lists links, not videos. Clips came from the original hosts (YouTube, signingsavvy, handspeak, aslpro, aslsignbank, aslsearch; the last five were dead, `WLASL.md` §1.1) |
| **WLASL mirror** `Voxel51/WLASL` | [Hugging Face](https://huggingface.co/datasets/Voxel51/WLASL) | 2026-10-06 | Filled the dead links: 880 clips became 1,321 (`WLASL.md` §1.3) | Public, no access request needed |
| **ASL Citizen** (Desai et al., NeurIPS 2023 Datasets and Benchmarks) | [project page](https://www.microsoft.com/en-us/research/project/asl-citizen/) · [datasheet](https://www.microsoft.com/en-us/research/project/asl-citizen/datasheet/) · [licence](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) · [download](https://www.microsoft.com/en-us/download/details.aspx?id=105253) · [paper](https://arxiv.org/abs/2304.05934) · [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f29cf8f8b4996a4a453ef366cf496354-Abstract.html) | 2026-10-27 | Current word phase: 1,000 signs, signer-disjoint 5-fold (`ASL_CITIZEN.md`). The paper also gives the published baselines (I3D; pose ST-GCN at 59.5% top-1 on all 2,731 signs) | **Microsoft Research License**: non-commercial research only; videos and derived data are **never** redistributed (kept in gitignored `data/asl_citizen/`) |
| **ASL-LEX 2.0** (Sehyr, Caselli, Cohen-Goldberg & Emmorey, 2021) | [data on OSF](https://osf.io/zpha4/) · [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7977685) · [website](https://asl-lex.org/) | 2026-10-27 | `signdata.csv` and `signdataKEY.csv`, used for three things: ranking signs by `SignFrequency(M)`; the phonology heads (17 components); the look-alike analysis (identical codes, `SignBankLemmaID`, `SignBankEnglishTranslations`) | CC BY-NC 4.0. ASL-LEX also publishes a video of each sign, which could replace the signers' reference clips (`ASL_CITIZEN.md` §14; not yet checked) |
| **ASL Signbank** | [site](https://aslsignbank.haskins.yale.edu/) | 2026-11 | Reached through ASL-LEX's Signbank fields: two glosses sharing an entry count as twins | Not visited directly |

### Consulted

| Dataset | Links | Date | Why |
|---|---|---|---|
| WLASL processed copy (Kaggle) | [Kaggle](https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed) | 2026-10-06 | Possible source of WLASL videos. The page could not be read, so it was not used |
| WLASL with DWPose keypoints | [Hugging Face](https://huggingface.co/datasets/FangSen9000/WLASL-dwpose) | 2026-10-09 | Checked as a ready-made keypoint source. Not used |
| ASLLRP / NCSLGR corpora (Boston University) | [NCSLGR download](https://www.bu.edu/asllrp/ncslgr-for-download/download-info.html) · [continuous signing](https://www.bu.edu/asllrp/cslgr/pages) · [report 24](https://bu.edu/asllrp/rpt24/asllrpr24.pdf) · [resources](https://www.bu.edu/asllrp/ASL-SignBank-and-other-Resources.html) · [WLASL gloss labels](https://dai.cs.rutgers.edu/dai/s/aboutwlasl) · [corpus paper](https://arxiv.org/abs/2201.07899) | 2026-11-30 | Survey of continuous-signing data with gloss labels |
| How2Sign (Duarte et al., CVPR 2021) | [paper](https://arxiv.org/abs/2008.08143) · [CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Duarte_How2Sign_A_Large-Scale_Multimodal_Dataset_for_Continuous_American_Sign_Language_CVPR_2021_paper.pdf) | 2026-11-30 | Same survey |
| ASL STEM Wiki gloss annotations | [arXiv 2604.07606](https://arxiv.org/html/2604.07606) | 2026-11-30 | Same survey |
| FSboard (fingerspelling) | [arXiv 2407.15806](https://arxiv.org/html/2407.15806v1) | 2026-11-30 | Same survey (fingerspelling sentences) |
| Google ASL fingerspelling data | [TensorFlow blog](https://blog.tensorflow.org/2023/05/american-sign-language-fingerspelling-recognition.html) | 2026-11-30 | Same survey |
| Sign-language datasets survey | [arXiv 2606.19352](https://arxiv.org/pdf/2606.19352) | 2026-11-30 | Same survey |
| "Insightful datasets for ASL recognition" (Hackster) | [article](https://hackster.io/AlbertaBeef/insightful-datasets-for-asl-recognition-f786b9) | 2026-11-30 | Same survey |

---

## 2. Pose estimation and landmark models

| Resource | Links | First used | Used for |
|---|---|---|---|
| **MediaPipe Hand Landmarker** (`hand_landmarker.task`) | [model file](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | Oct 2026 | Alphabet phase: hand crop, 21 landmarks, landmark and fusion models (`FINDINGS.md`) |
| **MediaPipe Holistic Landmarker** (`holistic_landmarker.task`) | [model file](https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task) · [web guide](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker/web_js) · [JS API](https://ai.google.dev/edge/api/mediapipe/js/tasks-vision.holisticlandmarker) | 2026-10-06 | First WLASL extraction (closed), and the comparison viewer. The web guide and JS API were consulted on 2026-11-18 to see whether it could run in a browser |
| MediaPipe Pose Landmarker (full) | [model file](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task) | 2026-10-06 | Downloaded and tried. No committed code uses it |
| **rtmlib** (`Wholebody`, balanced mode) | [GitHub](https://github.com/Tau-J/rtmlib) | 2026-10-09 | The RTMPose pipeline every word model uses since WLASL §7: YOLOX-m person detector + RTMW-x whole-body pose (`rtmw-dw-x-l`), ONNX on the GPU, with the detector on TensorRT |
| OpenMMLab ONNX models | [download index](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/) · [MMPose](https://github.com/open-mmlab/mmpose) | 2026-10-09 | Source of the rtmlib models and of the dedicated hand model below |
| **RTMPose** (Jiang et al., 2023) | [arXiv 2303.07399](https://arxiv.org/abs/2303.07399) | 2026-10-09 | The pose family used |
| **RTMW** (Jiang et al., 2024) | [arXiv 2407.08634](https://arxiv.org/abs/2407.08634) | 2026-11-18 | Whole-body model used; its hand accuracy (AP 61.0 / 66.4) is quoted in `ASL_CITIZEN.md` §13 |
| **YOLOX** (Ge et al., 2021) | [arXiv 2107.08430](https://arxiv.org/abs/2107.08430) | 2026-10-09 | Person detector inside rtmlib. YOLOX-tiny was tested and is not faithful enough (`WLASL.md`) |
| **COCO-WholeBody** (Jin et al., ECCV 2020) | [arXiv 2007.11858](https://arxiv.org/abs/2007.11858) | 2026-10-09 | The 133-keypoint layout every feature column follows |
| iBUG-68 face layout (300-W) | [300-W](https://ibug.doc.ic.ac.uk/resources/300-W/) | 2026-11 | Order of COCO-WholeBody's 68 face points, used by the optional 20-point face set (`--face`) |
| RTMW3D (rtmlib `Wholebody3d`) | [rtmlib](https://github.com/Tau-J/rtmlib) | 2026-10 | Tested for depth: hand depth unusable (`WLASL.md` §7.4) |
| RTMPose-m hand5 (256×256) | `rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip` in the OpenMMLab index | 2026-10 | Dedicated hand model: tested, 28% worse, rejected (`WLASL.md`) |
| DWPose (Yang et al., 2023) | [arXiv 2307.15880](https://arxiv.org/abs/2307.15880) | 2026-11-18 | Consulted, to compare whole-body models |
| Sapiens (Khirodkar et al., ECCV 2024) | [paper](https://arxiv.org/html/2408.12569v3) · [demo](https://huggingface.co/spaces/facebook/sapiens-pose) · [0.3B](https://huggingface.co/facebook/sapiens-pose-0.3b-bfloat16) · [0.6B](https://huggingface.co/facebook/sapiens-pose-0.6b-torchscript) · [1B](https://huggingface.co/facebook/sapiens-pose-1b-torchscript) | 2026-11-18 | Consulted. Far too heavy for live use (`ASL_CITIZEN.md` §13) |

---

## 3. Methods and training papers

### Looked up during the project

| Paper | Link | Date | Used for |
|---|---|---|---|
| Malladi et al., *On the SDEs and Scaling Rules for Adaptive Gradient Algorithms* (NeurIPS 2022) | [arXiv 2205.10287](https://arxiv.org/html/2205.10287v3) · [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/32ac710102f0620d0f28d5d05a44fe08-Abstract.html) | 2026-11-16 | Square-root rule linking Adam's learning rate to batch size (`--lr-scaling adam`, pretraining scaling in `train_final.py`; `ASL_CITIZEN.md`) |
| Goyal et al., *Accurate, Large Minibatch SGD* (2017) | [arXiv 1706.02677](https://arxiv.org/abs/1706.02677) | 2026-11-16 | Its linear rule was checked and set aside: it is for SGD, not Adam |
| Smith & Topin, *Super-Convergence* (2017) | [arXiv 1708.07120](https://arxiv.org/abs/1708.07120) | 2026-11-16 | Consulted: one-cycle against cosine schedules |
| Keras `CosineDecay` documentation | [keras.io](https://keras.io/api/optimizers/learning_rate_schedules/cosine_decay) | 2026-11-16 | Warmup parameters (`warmup_target`, `warmup_steps`) |

### Background (cited in the code or docs, not looked up)

| Method | Reference | Where in the project |
|---|---|---|
| Snapshot ensembles | Huang et al., *Snapshot Ensembles* (ICLR 2017), [arXiv 1704.00109](https://arxiv.org/abs/1704.00109) | Cyclic learning rate and snapshots at the cycle ends (`train_kfold.py`; `ASL_CITIZEN.md` §12; WLASL +2 points) |
| Warm restarts | Loshchilov & Hutter, *SGDR* (ICLR 2017), [arXiv 1608.03983](https://arxiv.org/abs/1608.03983) | The schedule the cyclic rate comes from |
| Dropout and BatchNorm "variance shift" | Li et al. (CVPR 2019), [arXiv 1801.05134](https://arxiv.org/abs/1801.05134) | `--bn-recalibration` (`ASL_CITIZEN.md`) |
| Label smoothing | Szegedy et al., *Rethinking the Inception Architecture* (CVPR 2016), [arXiv 1512.00567](https://arxiv.org/abs/1512.00567) | `--label-smoothing 0.1` in the shipped recipe |
| GRU | Cho et al. (2014), [arXiv 1406.1078](https://arxiv.org/abs/1406.1078) | WLASL model and the first ASL Citizen baseline |
| TCN | Bai, Kolter & Koltun (2018), [arXiv 1803.01271](https://arxiv.org/abs/1803.01271) | The shipped 1,000-sign model |
| ST-GCN | Yan, Xiong & Lin (AAAI 2018), [arXiv 1801.07455](https://arxiv.org/abs/1801.07455) | `src/core/stgcn.py`: skeleton graph, three-subset partition, per-joint input BatchNorm |
| Adaptive graph (2s-AGCN, MS-AAGCN) | Shi et al. (CVPR 2019), [arXiv 1805.07694](https://arxiv.org/abs/1805.07694); Shi et al. (IEEE TIP 2020), [arXiv 1912.06971](https://arxiv.org/abs/1912.06971) | `--gcn-adaptive`; bone and motion inputs |
| Multi-scale temporal convolution | Liu et al., MS-G3D (CVPR 2020), [arXiv 2003.14111](https://arxiv.org/abs/2003.14111); Chen et al., CTR-GCN (ICCV 2021), [arXiv 2107.12213](https://arxiv.org/abs/2107.12213) | The ST-GCN's multi-branch temporal units |
| MobileNetV2 | Sandler et al. (CVPR 2018), [arXiv 1801.04381](https://arxiv.org/abs/1801.04381), with ImageNet weights | Alphabet phase: frozen backbone, matched the scratch CNN (`FINDINGS.md`) |
| GrabCut | OpenCV, [GrabCut tutorial](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html) | Alphabet phase: hand segmentation (`hand_segmenter.py`) |
| `solvePnP` | OpenCV, [calib3d](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) | Alphabet phase: hand-distance experiment (`FINDINGS.md`) |

---

## 4. Sign-language recognition literature

### Baselines and context (2 November 2026)

| Paper | Link | Used for |
|---|---|---|
| ASL Citizen paper, baselines section | [arXiv 2304.05934](https://arxiv.org/abs/2304.05934) | Published I3D and ST-GCN baselines on ASL Citizen |
| *Studying and Mitigating Biases in Sign Language Understanding Models* | [arXiv 2410.05206](https://arxiv.org/abs/2410.05206) | Consulted: reuses the ASL Citizen baselines |
| *Representing Signs as Signs: One-Shot ISLR to Facilitate Functional Sign Language Technologies* | [arXiv 2502.20171](https://arxiv.org/abs/2502.20171) | Consulted |

### Ensembles and combining models (2 December 2026)

| Paper or resource | Link | Used for |
|---|---|---|
| Fort, Hu & Lakshminarayanan, *Deep Ensembles: A Loss Landscape Perspective* (2019) | [arXiv 1912.02757](https://arxiv.org/abs/1912.02757) | Explains why separately trained runs beat snapshots of one run, as our ST-GCN runs showed |
| Fort & Jastrzębski, *Large Scale Structure of Neural Network Loss Landscapes* (NeurIPS 2019) | [arXiv 1906.04724](https://arxiv.org/abs/1906.04724) | A cyclic rate leaves its basin only if the peak rate is high enough |
| Wenzel et al., *Hyperparameter Ensembles* (NeurIPS 2020) | [arXiv 2006.13570](https://arxiv.org/abs/2006.13570) | Varying settings as well as random seeds beats seeds alone |
| *Deep Ensembles for Low-Data Transfer Learning* (2020) | [arXiv 2010.06866](https://arxiv.org/abs/2010.06866) | Augmentation alone is a weaker source of diversity than random initialisation |
| Jiang et al., SAM-SLR and SL-GCN (CVPR Workshops 2021) | [paper](https://ar5iv.labs.arxiv.org/html/2103.08833) · [code](https://github.com/jackyjsy/CVPR21Chal-SLR) | Four skeleton streams (joints, bones and their motion) on AUTSL: best single 95.02, all four 95.45 (Table 2) |
| Jiang et al., SAM-SLR-v2 (2021) | [arXiv 2110.06161](https://arxiv.org/abs/2110.06161) | Learned late fusion |
| CTR-GCN (Chen et al., ICCV 2021), InfoGCN (Chi et al., CVPR 2022) | [CTR-GCN](https://arxiv.org/pdf/2107.12213) · [InfoGCN code](https://github.com/stnoah1/infogcn) | Skeleton models report four-stream ensembles as their headline results |
| Hrúz et al., *One Model is Not Enough: Ensembles for ISLR* (Sensors 2022) | [PMC9269724](https://pmc.ncbi.nlm.nih.gov/articles/PMC9269724/) | Mixing model families: +2.9 (AUTSL) and +5.9 (WLASL300) over the best single model. Their averaging of raw scores was tested on our runs: no change |
| *Multi-Stream Keypoint Attention Network* (MSKA) | [arXiv 2405.05672](https://arxiv.org/abs/2405.05672) | Self-distillation: each stream also learns the averaged prediction |
| Chen et al., *Two-Stream Network for Sign Language Recognition and Translation* (NeurIPS 2022) | [arXiv 2211.01367](https://arxiv.org/abs/2211.01367) | Same idea |
| Kaggle *Google – Isolated Sign Language Recognition* (2023) | [competition](https://www.kaggle.com/competitions/asl-signs) · [1st place repository](https://github.com/hoyso48/Google---Isolated-Sign-Language-Recognition-1st-place-solution) | Consulted. The write-up could not be read, so nothing from it is used |

### Look-alike signs (2 December 2026)

| Paper | Link | Used for |
|---|---|---|
| Zuo, Wei & Mak, *Natural Language-Assisted Sign Language Recognition* (NLA-SLR, CVPR 2023) | [arXiv 2303.12080](https://arxiv.org/abs/2303.12080) | Label smoothing aimed at similar signs (ε 0.2, temperature 0.5): similar-meaning look-alikes 50.50 → 64.36 (Table 9). Mixing in word meanings: different-meaning look-alikes 50.93 → 56.07. Mouth keypoints: +0.56 (Table 11) |
| Takaki et al., *JSL-DC* (2026) | [arXiv 2608.18412](https://arxiv.org/abs/2608.18412) | Mouth reranker for confusable pairs: +7 to +10 F1 on them, +0.6 overall. Review rejected 9.8% of the clips for confusable signs as variants |
| *The Importance of Facial Features in Vision-based SLR: Eyes, Mouth or Full Face?* (2025) | [arXiv 2507.20884](https://arxiv.org/html/2507.20884v2) | Mouth video crops on 12 German signs: +7.7 for one model (significant), +2.4 for the other (not) |
| Kezar, Thomason & Sehyr, *Improving Sign Recognition with Phonology* (EACL 2023) | [arXiv 2302.05759](https://arxiv.org/abs/2302.05759) | Phonology heads: SL-GCN on WLASL2000 29.4 → 38.1. Our phonology heads follow the same idea; the paper was first cited from memory, then checked on this date |
| Kezar et al., *Exploring Strategies for Modeling Sign Language Phonology* (ESANN 2023) | [arXiv 2310.00195](https://arxiv.org/abs/2310.00195) | Adding phonology types gradually (curriculum) gives the best phonology accuracy |
| Shitara & Ochiai, *Learning Sign Language Recognition under Label Noise* (2026) | [arXiv 2609.12885](https://arxiv.org/abs/2609.12885) | Noise-resistant losses on ASL Citizen help only with heavy label noise and cost accuracy on clean labels: not adopted |
| *SignMouth* (2025) | [arXiv 2509.10266](https://arxiv.org/abs/2509.10266) | Opened; nothing from it is used (it is about translation, not isolated signs) |

---

## 5. Software

### Model (`model/requirements.txt`)

| Software | Link | Used for |
|---|---|---|
| Python 3.11 | [python.org](https://www.python.org/) | Everything |
| TensorFlow 2.21 and Keras 3.15 | [tensorflow.org](https://www.tensorflow.org/) · [keras.io](https://keras.io/) | Training and inference. Mixed bfloat16 precision for the ST-GCN |
| NumPy, SciPy, pandas, scikit-learn, matplotlib | [numpy.org](https://numpy.org/) · [scipy.org](https://scipy.org/) · [pandas](https://pandas.pydata.org/) · [scikit-learn](https://scikit-learn.org/) · [matplotlib](https://matplotlib.org/) | Arrays, statistics (sign tests, correlations), tables, plots |
| OpenCV | [opencv.org](https://opencv.org/) | Camera capture (DirectShow fallback on Windows), video decoding, GrabCut |
| MediaPipe | [GitHub](https://github.com/google-ai-edge/mediapipe) | Alphabet phase, first WLASL extraction |
| onnxruntime-gpu 1.22 and the NVIDIA CUDA 12 wheels | [onnxruntime.ai](https://onnxruntime.ai/) | Running RTMPose on the GPU. Any package that depends on `onnxruntime` overwrites the GPU build (`ASL_CITIZEN.md` §4) |
| TensorRT 10 (`tensorrt-cu12`) | [NVIDIA TensorRT](https://developer.nvidia.com/tensorrt) | Person detector, 2.27× faster. The demo uses it too |
| yt-dlp | [GitHub](https://github.com/yt-dlp/yt-dlp) | WLASL YouTube clips (`android` player client) |
| huggingface_hub | [GitHub](https://github.com/huggingface/huggingface_hub) | WLASL mirror download |
| PyMuPDF | [docs](https://pymupdf.readthedocs.io/) | Installed on 2026-10-30. It pulled in the CPU `onnxruntime` and broke the GPU build (`ASL_CITIZEN.md` §4) |
| WSL2 with Ubuntu 24.04 | [Microsoft docs](https://learn.microsoft.com/windows/wsl/) | GPU training: TensorFlow has no GPU support on native Windows after 2.11 |
| pdftotext (Poppler) | [poppler](https://poppler.freedesktop.org/) | Reading paper PDFs during the 2 December literature search |

### Backend (`backend/requirements.txt`)

TensorFlow 2.21, Keras 3.15.1, MediaPipe 1.0.1, OpenCV 5.0, NumPy 2.4, and
Python's built-in `http.server`. The word model also needs the model
requirements above.

### Frontend (`frontend/pubspec.yaml`)

| Software | Link | Used for |
|---|---|---|
| Flutter and Dart | [flutter.dev](https://flutter.dev/) · [dart.dev](https://dart.dev/) | The app |
| Flame | [flame-engine.org](https://flame-engine.org/) | Game engine |
| `camera`, `camera_macos`, `camera_windows` | [pub.dev/camera](https://pub.dev/packages/camera) | Camera on each platform |
| Firebase (`firebase_core`, `firebase_auth`) | [firebase.google.com](https://firebase.google.com/) | Sign-in |
| `http`, `cupertino_icons`, `flutter_lints` | [pub.dev](https://pub.dev/) | Calls to the backend, icons, lint rules |

### Frontend assets: sources to fill in

| File | Source |
|---|---|
| `frontend/assets/Gragas32-Sheet.png`, `Gragas32 (1).aseprite` | **Not recorded.** Added on 2026-10-08 (commit "gragas assets") |
| `frontend/assets/asl-signs/A.png` … `Z.png` | **Not recorded** |
| `frontend/assets/handsignsalphabet.jpg` | **Not recorded** |

---

## 6. Assistance

| Tool | Used for |
|---|---|
| Claude Code (Anthropic), Opus models | Code, experiments, analyses and literature searches throughout the model and backend work. Commits it co-wrote carry a `Co-Authored-By` line |
