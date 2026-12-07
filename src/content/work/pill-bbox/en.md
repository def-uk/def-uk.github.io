---
title: Allyakmon — From a Pill Detection Model to a Medication Log App
date: 2026-12-07T14:24:00+09:00
description: I took a team-built pill detection model and put it inside a Flutter app that runs it on-device — one photo finds which pills and how many, and logs the dose.
kind: [code, design]
tools: [python, pytorch, flutter]
role: Data pipeline · Evaluation design · App planning and development (solo)
accent: "#452af8"
cover: ./media/cover.png
coverVideo: ./media/cover.webm
featured: true
draft: false
---

> **TL;DR**
> On a team pill detection project (pill-bbox) I owned the **data pipeline and evaluation standards**, then built **Allyakmon, a medication log app**, on my own with that model. YOLO11m (about 96 pill types) is shrunk to int8 and runs **on-device** on web, Android and iOS, and a color-based object finder covers pills the model doesn't know. The web version is live at [www.havepills.party](https://www.havepills.party).

## 1. Problem: the box can be right and the pill still wrong

This is object detection that finds both the **location and the type (56 classes)** of each pill in a photo. There are only 232 training photos with 763 boxes, all shot with a fixed background, lighting and angle. The metric is mAP over IoU 0.75–0.95 (mAP75-95), so roughly finding a pill earns nothing: the box has to fit the pill body tightly.

Even with a good score, one question remained: **what can this model actually take off someone's plate when they take their medicine?** So after the model project ended, I built a medication log app on the same model.

## 2. Model side: a floor you can compare on

When every teammate experiments with their own model, labels, splits and metrics drift slightly and results stop being comparable. So before any experiments, I built a shared floor.

- **Label fixes as records**: Instead of editing the raw JSON, fixes are applied from a correction log (csv). Adding 8 missing boxes, fixing 5 positions and enlarging one clipped capsule produced the `v1` labels (771 boxes). Each record applies "only if the current box still matches its previous coordinates," so a wrong fix can't slip in silently.
- **Catching split leakage**: Many photos are the same pill combination shot from different angles. Splitting by photo left about 91% of validation photos with a same-group photo already in training. Splitting by pill combination still left close to 60%; only splitting by **shooting setup group** brought it to 0%.

| Split unit | Validation photos with a same-group photo in training (fold mean) |
|---|---|
| Photo | 90.9% |
| Pill combination | 59.5% |
| **Shooting setup group** | **0%** |

- **Same scoring**: mAP75-95, matching the competition metric, is the main metric, and `best.pt` selection, early stopping and experiment summaries all use it. Models are compared on the 5-fold mean and standard deviation, not a single fold.
- **One pipeline only**: raw → labels → split → YOLO conversion runs from one command, with automatic checks at each step for coordinate range, 0% leakage and round-trip conversion error.

On top of that, the team compared optimizers for YOLO11m (AdamW vs MuSGD), Mosaic augmentation, and adding external AI Hub data. The external data was meant to **fill in under-represented pill types** rather than just add images: about 1,500 of 4,814 candidates were picked, lowering the coefficient of variation of per-class box counts across the 54 shared classes from **0.698 → 0.291**. The final model is **YOLO11m with about 96 types**: the 56 competition classes plus 40 from AI Hub.

## 3. App side: log it with one photo

With Allyakmon, you put the pills you're about to take on your palm or a desk and take one photo; the app **finds which pills and how many, and compares them with today's schedule**. One Flutter codebase builds web, Android and iOS.

**Photos never leave the device.** Pill photos are health information, so I chose on-device inference over a server. The web runs onnxruntime-web (ONNX) inside a Web Worker, Android runs TFLite, and iOS runs Core ML. Storing weights as int8 shrank the model file from **about 80MB → 20MB**, and on the 232 training photos the detections matched the original model (max confidence difference 0.04).

**The screens assume the model will be wrong.** The model's output is a draft; nothing is saved until the user confirms it.

| Situation | Response |
|---|---|
| Low-confidence result | Below 0.5 it isn't treated as a pill. At 0.25, non-pill objects were also caught as some pill |
| Two pill types detected on one pill | If boxes overlap above 0.7, keep only the more confident one and offer the other as a swap. Keeping both would log 1 tablet as 2 |
| Pills the model doesn't know or missed | Separately find blobs whose color differs from the background, show them as "unknown objects," and let the user say what they are |

The object finder is written in Dart without OpenCV, so web and app run the same code. It takes the median of the edge pixels in CIELAB as the background color, splits the color distance from the background with Otsu, and boxes each blob. It found **99%** of the 763 pills in the training photos. Once a user picks a pill for an object, its color and elongation are remembered, and in the next photo similar objects get that pill suggested first (99% correct when choosing among 5 registered pills).

**There's also a reason to keep logging.** Registering a prescription spawns a monster whose HP equals the number of prescribed days, and it loses one bar each day you take the full dose. That gives a reason to finish the course even when you feel better. Rewards come only from logging, and monsters never show a disease name.

## 4. A deployment surprise: it only hangs on Safari

After the web went live, "Finding pills…" never finished on iPhones. It didn't reproduce locally. Measuring per browser with Playwright split the cause apart.

| Browser | wasm threads | Inference |
|---|---|---|
| Chromium | 4 | 0.36s |
| WebKit (Safari) | 4 | **no response after 40s+** |
| WebKit (Safari) | 1 | 1.2s |

Only the production server turned on COOP/COEP headers and so used multiple wasm threads, and in that mode WebKit never returned from inference. Chrome on iPhone is WebKit too, so on iPhones it hung regardless of browser. The fix runs WebKit with a single thread from the start, and other browsers retry with one thread if there's no answer within 20 seconds. The slow first detection came from downloading the model (20.5MB) only after a photo was chosen, so the app now prefetches it right after launch.

## 5. Results

- Web (www.havepills.party), Android and iOS run the same Flutter code and the same model. Merging to `main` makes GitHub Actions deploy the web and the backend (FastAPI: drug information search from the Korean Ministry of Food and Drug Safety, plus backups) to a Mac mini.
- One photo → pill types and counts → comparison with the schedule → confirm and save is a single flow. Even if the model fails, you can pick objects found by color and log them.

## 6. Lessons and limitations

- **A model score is only the app's starting point.** mAP75-95 measures box precision, but what mattered in the app was pill type and count. Decisions the score never sees — confidence thresholds, overlap handling, unknown objects — decided usability.
- **I didn't take validation scores at face value.** The final model reached 0.97–0.99 validation mAP75-95, but the combination split used for training still leaks shooting setups, so that's higher than reality. Training photos were shot with a fixed background and lighting, so phone photos may score lower.
- The model can't find pills outside its 96 types. The color/shape suggestion was measured on photos from the same conditions, and white round pills are hard to tell apart.
- The prescription OCR result in the demo video is a fixed draft for the demo.

> The project log is in Log: [Day 1: defining the problem and setting up collaboration](/log/projects/pill-detection/day-01-problem-definition), [Day 2: are photos that differ only in angle the same data?](/log/projects/pill-detection/day-02-angle-duplicates).
>
> Model repo [pill-bbox](https://github.com/def-uk/pill-bbox) · App repo [pill-bbox-front](https://github.com/def-uk/pill-bbox-front) · Try it on the web [www.havepills.party](https://www.havepills.party)
