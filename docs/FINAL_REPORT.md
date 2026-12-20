# ASL Medical Translator — Final Report (bidirectional prototype)

## 1. Goal
Help a deaf ASL signer and a hearing doctor communicate in both directions:

* **Patient → doctor:** sign video → recognised medical sign → text for the doctor.
* **Doctor → patient:** typed or spoken sentence → medical sign sequence → sign animation for the patient.

Inspired by the *Heart-Speaker* paper (Xia et al., Sensors 2022), but using a **landmark-based sequence model**
(MediaPipe hands + pose → neural network) instead of an image detector, because the paper's own dataset is not public
and our data are short videos, not still images.

## 2. Starting point (partner's work, unchanged)
* `dataset_Aya_ASL`: 1,243 annotations, 30 medical glosses, 552 local videos, grouped train/val/test split without leakage (seed 42).
* MediaPipe landmark pipeline (extract → normalise → stabilise) → 549 stabilised `.npz` clips.
* Docker CPU environment, `asl_med.paths`, RGB CNN+GRU baseline: **18.6 % accuracy = majority class** (it predicted DOCTOR almost always).

## 3. What was added
| File | Role |
|---|---|
| `src/asl_med/features.py` | per-frame features (158-d), resampling, mirror/jitter/crop augmentation |
| `src/asl_med/models.py` | BiGRU-attention and temporal-CNN classifiers (PyTorch) |
| `train_landmark_model.py` | training/evaluation (val-selected checkpoint, test measured once) |
| `baseline_classical.py` | scikit-learn baselines + majority baseline |
| `run_all_experiments.py` | reproduces every number below (≈6 min CPU) |
| `src/asl_med/inference.py` | video → landmarks (partner's pipeline) → prediction, confidence threshold, "UNCERTAIN" |
| `src/asl_med/medical_nlp.py` | text → gloss sequence (phrases, synonyms, negation + unknown-word reporting), gloss → text |
| `src/asl_med/sign_render.py` | gloss sequence → sign video (skeleton animation of real signers, or dataset clips) |
| `src/asl_med/speech.py` | voice → text (faster-whisper, optional) |
| `translate_cli.py`, `app_streamlit.py` | command line and web demo for both directions |
| `tests/test_features.py`, `tests/test_medical_nlp.py` | unit tests |

## 4. Data and scope decision
Of 30 glosses, only **10 have ≥ 35 usable clips** (BLOOD, COUGH, DIZZY, DOCTOR, HEADACHE, HOSPITAL, MEDICINE, NURSE, PAIN, SICK).
The other 17 glosses with local clips have only 2–7 clips each (3 more have none), which is not enough to train *or* to evaluate.
Recognition is therefore restricted to these **10 glosses (340 train / 71 validation / 71 test clips)** — the same 10 as the partner's baseline.
Sign *generation* covers **27 glosses** (every gloss that has at least one clip).

## 5. Method
* **Input:** stabilised landmarks only — 2 hand slots × (21×3 hand-local + 2 global position + presence flag) + 13 upper-body pose points (x, y). Missing hands are zeros with a flag (never interpolated). Velocities are appended (316-d per frame). Clips are resampled to 32 frames.
* **Why landmarks:** removes background, clothing, camera framing and signer appearance — exactly the shifts that made the RGB baseline fail (see its ERROR_ANALYSIS.md).
* **Models:** BiGRU + attention pooling (312 k parameters) and a 3-block dilated temporal CNN (150 k parameters).
* **Training:** AdamW, cosine schedule, class-weighted cross-entropy with label smoothing 0.1, dropout 0.4, early stopping on **validation** macro-F1; augmentation = random temporal crop, left/right mirror (valid for left-handed signers), jitter, scale, frame dropout. The test set is evaluated once per run.

## 6. Results (10 glosses, held-out test set, 71 clips)
| Model | Test accuracy | Test macro-F1 | Runs |
|---|---:|---:|---|
| RGB CNN+GRU (partner baseline) | 0.186 | 0.044 | 1 seed, 70 clips |
| Majority class | 0.183 | 0.031 | – |
| Landmarks + logistic regression | 0.746 | 0.710 | 1 seed |
| Landmarks + SVM (RBF) | 0.634 | 0.605 | 1 seed |
| Landmarks + random forest | 0.690 | 0.685 | 1 seed |
| Landmarks + BiGRU-attention | 0.808 ± 0.029 | 0.798 ± 0.044 | 3 seeds |
| **Landmarks + temporal CNN** | **0.831 ± 0.030** | **0.835 ± 0.034** | 3 seeds |

(± = standard deviation over seeds 42, 1, 2. The RGB baseline used 70 test clips because 9 clips failed to decode there.)

**Per class, TCN seed 42:** F1 ≥ 0.89 for BLOOD, HEADACHE, NURSE, SICK; weakest are DIZZY (0.67, precision 0.57) and PAIN (recall 0.60).
Most frequent confusions: DOCTOR→MEDICINE (3), COUGH→HOSPITAL (2); NURSE→DOCTOR for the GRU. Several of these pairs
share a similar handshape/location (e.g. DOCTOR/NURSE), so errors are plausible rather than random.

**How much to trust the numbers.** With 71 test clips, a 95 % interval on 0.83 is roughly ±9 points, and the BiGRU-vs-TCN gap (2 points) is **within noise**.
The solid, large effect is landmarks (≈ 0.75–0.83) versus RGB (0.19).

## 7. The bidirectional system
```
PATIENT → DOCTOR                              DOCTOR → PATIENT
video ─ MediaPipe hands+pose ─ normalise ─    voice ─ Whisper ─┐
 ─ stabilise ─ TCN/GRU ─ confidence gate ─    typed text ──────┴─ medical_nlp (phrases, synonyms,
 ─ "Patient reports: pain." (or UNCERTAIN)       negation/unknown warnings) ─ gloss sequence
                                              ─ sign library ─ skeleton animation (or dataset clips)
```
Safety behaviours designed in: below-threshold predictions are shown as **UNCERTAIN**, words outside the vocabulary are **listed, never silently dropped**, and a detected **negation ("no", "not") raises a warning** because the sign output does not encode it.

End-to-end checks performed: video → landmarks → prediction run on 3 real clips (2 training clips and 1 held-out test clip, all correctly labelled PAIN); the web app runs headlessly through both tabs; text → sign video is generated for multi-gloss sentences.

## 8. Limitations (please state these in the presentation)
1. **Isolated signs, 10 recognised glosses** — not continuous sign language, not grammar. Multi-sign clips are split with a simple "hands at rest" heuristic that is not evaluated.
2. **Possible signer overlap.** The main source (`akasheroor_asl`, 458 of the 549 clips) has no signer IDs, so the split groups by video/asset only; the same signer can appear in train and test, which can make test accuracy optimistic. Real generalisation to new signers is untested.
3. **Small data:** 71 validation and 71 test clips; model selection on 71 validation clips is noisy (validation F1 ≈ 0.91–0.93 vs. test 0.79–0.88).
4. **Labels are not verified by an ASL expert** (the dataset README flags e.g. PAIN vs HURT). We did not verify them either.
5. Hand tracking is incomplete: on average only about half of the hand slots (≈ one of the two hands per frame) are detected, so fast or occluded signs are harder.
6. Sign generation replays real signers' landmarks as a stick figure (readability for real patients not evaluated); `video` mode redistributes research-licence clips (see `data/dataset_Aya_ASL/licenses`).
7. Voice input (faster-whisper) and the live-browser microphone could not be tested in the build environment; the typed-text path is tested.
8. **Not a medical device.** It must not replace a qualified interpreter for diagnosis, consent or emergencies.

## 9. Future work
More signers and clips per gloss (WLASL/MS-ASL downloads), a signer-independent split, an ASL-expert label audit, continuous-sign segmentation (CTC), fingerspelling for unknown words, a proper sign-avatar renderer, and an evaluation with deaf users.

## 10. Reproduce
```bash
python -m unittest tests.test_paths tests.test_features tests.test_medical_nlp -v
python run_all_experiments.py        # trains everything, writes outputs/experiments/SUMMARY.md
streamlit run app_streamlit.py --server.address 0.0.0.0 --server.port 8501
```

## 11. Addendum (V2): live multi-sign input, LLM reasoning, calibrated confidence, fingerspelling
* **Live input.** The browser records a clip; the container runs the *same* extraction/normalisation/stabilisation code as training,
  then splits the clip into signs wherever no hand is visible for ≥ 10 frames (`segment_by_rest`). This is "record → translate"
  (seconds of latency), not frame-by-frame streaming. Segmentation of natural signing is a heuristic and is **not evaluated**;
  training clips are trimmed isolated signs, so transitions in continuous signing are a domain gap.
* **LLM reasoning.** The ordered signs, each with its top-3 candidates and probabilities, go to an LLM that returns a first-person
  sentence, alternatives, a clarifying question and a self-assessed confidence. Safeguards: it may not add symptoms/negation/durations,
  it may only replace a sign by one of that sign's own top-3 candidates (validated in code, violations are discarded and confidence is capped),
  and failures fall back to the plain list of signs.
* **Confidence.** Three numbers are shown separately: calibrated classifier probability, LLM self-assessment (weaker evidence), and a rule-based
  level HIGH/MEDIUM/LOW (LOW if any sign is UNCERTAIN or < 50 %). Temperature scaling (fitted on 71 validation clips) cut the TCN's
  expected calibration error from 0.271 to 0.106 on the test set; after calibration the model is slightly over-confident on average
  (mean confidence 0.87 vs accuracy 0.82) - so HIGH means "the model is sure", not "it is right". It did not help the BiGRU (0.057 → 0.099), so the BiGRU is left uncalibrated.
  (Disclosure: the decision not to calibrate the BiGRU was made after seeing its test ECE.)
* **Text → sign for unseen words.** No verified pretrained text-to-sign skeleton generator was available to integrate, and any generator
  trained on our 27 signs could not produce correct signs it never saw. The system therefore (1) lets the LLM map the sentence onto the
  27 existing signs, (2) fingerspells remaining medical words from a library built from alphabet photos, and (3) lists anything it cannot express.
  Fingerspelling readability for real patients is unevaluated.
