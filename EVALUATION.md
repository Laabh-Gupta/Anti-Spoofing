# Detection experiments

All runs were local on a 4 GB RTX 3050 Laptop GPU or CPU. Treat these results as development checks. The image and text samples are small, and the tests used here informed the model choices. Use a new independent evaluation before reporting production accuracy.

## Images

The original Deeper CNN reported 99.2% on its own notebook split. On an external [Mirage-Test](https://huggingface.co/datasets/Yunncheng/Mirage-Test) sample, it labeled 63 of 64 real images as fake. The experiment randomly samples 16 per class in each of Animal, Human, Object and Scene with seed 42. Anime was excluded because it has no matching real class. No Mirage images were used for training here. Prior overlap with third-party model training data cannot be ruled out.

| Model | Real correct | Synthetic correct | Total at 0.5 |
|---|---:|---:|---:|
| Original Deeper CNN | 1 / 64 | 64 / 64 | 50.8% |
| [SigLIP alternative](https://huggingface.co/king1oo1/deepfake-model) | 59 / 64 | 16 / 64 | 58.6% |
| [Smaug](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) | 64 / 64 | 58 / 64 | 95.3% |

With the app's uncertainty rules, Smaug made 121 correct calls, 6 incorrect calls and one inconclusive call. The three-crop CUDA run used 965 MiB of peak PyTorch tensor memory. This is a test of synthetic image detection. It does not establish coverage of face swaps, localized edits or factual accuracy.

## Voice

The original results table in the [voice repository](https://github.com/Laabh-Gupta/Voice_Anti_Spoofing_System) README reports 99.51% test accuracy for the baseline. The saved fine-tuning notebook targets the smaller prototyping dataset and reports 71.98% accuracy on 926 files. The previous web checkpoint matches the local baseline by SHA-256. The comparison below evaluates that model and the new CNN on the full local FoR test folders. Balanced accuracy averages recall for real and synthetic speech. The two error rates use separate denominators.

| FoR test data | Model | Balanced accuracy | Real flagged fake | Fake missed |
|---|---|---:|---:|---:|
| Original | Previous first 4 seconds | 71.23% | 57 / 2,264 | 1,304 / 2,370 |
| Original | Previous CNN, multiple windows | 71.04% | 57 / 2,264 | 1,313 / 2,370 |
| Original | Compact CNN | 80.24% | 34 / 2,264 | 901 / 2,370 |
| Re-recorded | Previous CNN, either method | 50.74% | 4 / 408 | 398 / 408 |
| Re-recorded | Compact CNN | 59.44% | 22 / 408 | 309 / 408 |

These are forced two-class predictions with a 0.5 threshold, before UI abstentions or silence filtering. The new model catches more synthetic speech, but flags more real re-recordings. A low score on a re-recording is weak evidence. Newer generators, diverse accents, background sound and phone recordings need fresh tests.

### Reproduce the voice experiment

Run from the project root after setup. The default input directories are siblings of this repository in the voice project. Override both paths if needed. Each directory must contain training, validation and testing subdirectories, each with fake and real folders.

```powershell
.\.venv\Scripts\python.exe unified-backend/prepare_models.py --comparisons
.\.venv\Scripts\python.exe unified-backend/train_voice.py
.\.venv\Scripts\python.exe unified-backend/train_voice.py --evaluate-only
```

The script takes test files first, excludes exact duplicate bytes from subsequent splits, skips invalid MP3s and empty files, and samples 3,000 training and 500 validation clips per class per domain. This run excluded 38 exact duplicates and two unreadable or empty files. Byte-level deduplication cannot rule out the same speakers, content or generators in multiple splits.

The model fits two-second, gain-normalized log-mel features with time and frequency masking. Training uses a central crop, with short clips repeated. Evaluation averages predictions over evenly spaced windows covering the recording. The run used seed 42, batch 32, AdamW and 12 epochs. Epoch 10 first maximized the lower of the two validation balanced accuracies (99.7%). The test drop shows why validation alone is misleading. Peak GPU tensor allocation reported by PyTorch was 200 MiB, excluding driver and library overhead.

Training writes `runs/voice/compact.pth`, `training.json` and `test.json`. Re-running training overwrites that experiment directory unless you pass a different `--out`. With no trained checkpoint in that directory, `--evaluate-only` uses the bundled model. The shipped checkpoint in `unified-backend/voice` stays unchanged. Its SHA-256 is `9d6b11e84727e64e2142efe1e5bc641acc680a13249c51d234b8eb23a7620a2b`.

## Text

The DistilBERT notebook uses [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) and splits individual answers randomly. Answers to one question can land on both sides of that split. Its reported 99% accuracy therefore has limited scope.

The local cross-check uses 100 matched source IDs from [RAID](https://aclanthology.org/2024.acl-long.674/), restricted to unmodified English abstracts of 50–500 words in fixed byte ranges of the training CSV. It uses one human and one Mistral example per ID. This is a small external probe, not an official RAID score.

| Source | Correct at 0.5 | Correct in app | Inconclusive | Wrong in app |
|---|---:|---:|---:|---:|
| Human | 96 / 100 | 96 | 2 | 2 |
| Mistral | 73 / 100 | 58 | 20 | 22 |

## Reproduce the external probes

After setup, the following commands retrieve only a sample of each dataset plus the comparison model. They use the pinned revisions in the scripts. Keep the downloaded samples local for evaluation. The Mirage sample has about 128 images and the text sample uses two byte ranges from the [RAID CSV](https://huggingface.co/datasets/liamdugan/raid). The original comparison with SigLIP used Transformers 4.57.6 and CPU. The Smaug check used Transformers 5.27.1 and CUDA. The text counts matched on both versions.

```powershell
.\.venv\Scripts\python.exe unified-backend/prepare_models.py --comparisons
.\.venv\Scripts\python.exe unified-backend/benchmark_samples.py
.\.venv\Scripts\python.exe unified-backend/benchmark.py text
.\.venv\Scripts\python.exe unified-backend/benchmark.py image
.\.venv\Scripts\python.exe unified-backend/benchmark.py smaug
```

## Video

Trace reuses the two existing classifiers. The decoder samples frames near 10%, 30%, 50%, 70% and 90% of the timestamp span, skipping duplicate selections. Each frame goes through the image model's three-crop check. Uncertain frames or conflicting frame verdicts make the visual summary inconclusive. The first audio track is resampled to mono at 16 kHz for separate analysis. The service has no speech activity detector, so only interpret the audio score for spoken content.

The automated checks use locally encoded MP4 and WebM samples, including missing or silent audio, plus malformed and overlong inputs. They test decoding, timestamp selection, model routing and reporting. **Video accuracy has not been measured.** The image and speech test figures above cannot be applied to whole videos. The system has no temporal model or lip-sync detector. Very short edits can fall between samples.

For a video benchmark, keep sources and generators separate across splits, match compression and measure four groups independently — original clips, synthetic visuals, synthetic speech and fully generated clips. Include music and silent clips to measure how often speech results would be misleading.

## Next experiments

1. Match audio codec, duration, bandwidth and loudness across classes. In the original training data, 23,678 of 26,941 fake files were MP3s and every real file was a WAV. Hold out speakers and synthesis systems. Compare cached frozen speech embeddings and a small classifier, as explored in [Interspeech 2024](https://www.isca-archive.org/interspeech_2024/pascu24_interspeech.pdf).
2. For images, reserve entire generators and content sources, match compression across classes and evaluate screenshots and crops. Compare frozen features with a small trainable head using the [CVPR 2023 approach](https://openaccess.thecvf.com/content/CVPR2023/papers/Ojha_Towards_Universal_Fake_Image_Detectors_That_Generalize_Across_Generative_Models_CVPR_2023_paper.pdf).
3. Split text by question or original document before sampling answers. Include edited text, non-native English, newer generators and multiple genres. Track false alarms and abstentions by group. Fit thresholds on a separate calibration split and freeze them before testing.
