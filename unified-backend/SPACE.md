---
title: Trace Anti-Spoofing
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: space_app.py
pinned: false
---

# Trace

Gradio adapter for the [Trace detector](https://github.com/Laabh-Gupta/Anti-Spoofing). Speech and English text use CPU. Images use the shared ZeroGPU queue with CPU inference when the visitor's GPU quota is exhausted. Do not send confidential material to a shared service.

The public Gradio endpoint is `/analyze`. Send three strings in order. Use `paste` with English prose, `link` with a public HTTPS URL, or `file` with base64 data. The third string is the filename including extension for uploads and an empty string otherwise. Check for an error before displaying a verdict. The queue accepts up to eight waiting jobs.

The image model is [Abacus.AI Smaug](https://huggingface.co/abacusai/Smaug-AI-Image-Detector), speech uses [the compact FoR classifier](https://github.com/Laabh-Gupta/Voice_Anti_Spoofing_System) and English prose uses [DistilBERT trained on HC3](https://huggingface.co/LaabhGupta/Text-Anti-Spoofing). The scores cannot establish authenticity. [Read the evaluation](https://github.com/Laabh-Gupta/Anti-Spoofing/blob/main/EVALUATION.md) before interpreting results.
