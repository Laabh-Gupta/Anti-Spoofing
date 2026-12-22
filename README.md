# Trace · AI content detector

[Open Trace](https://anti-spoofing.netlify.app/) · [Public backend](https://huggingface.co/spaces/LaabhGupta/trace-anti-spoofing) · [Model comparisons and training results](EVALUATION.md)

Check an image, speech recording, video or English passage for signs of AI generation. Upload one file, paste text or supply a public HTTPS link. Video checks show two separate results for sampled frames and speech.

**Privacy** The Netlify app sends submitted content to a public Hugging Face Space. Use the local version below for private material. Local inference requires no API keys, cloud account or subscription.

## Start locally on Windows

Open PowerShell in the repository root. If the server is already running, open [Trace](http://127.0.0.1:8000/) directly.

```powershell
.\run.ps1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) and use **Upload file**, **Paste text** or **Link**. Select **Analyze content**. Use `.\run.ps1 -Stop` to stop the background server and release GPU memory. Stop a foreground server with Ctrl+C. Use `.\run.ps1 -Build` after making frontend changes, or `.\run.ps1 -Port 8001` to use another port.

## Set up a fresh checkout

Tested with Python 3.13 and Node 22 on Windows. Install the CUDA build below for the RTX 3050. On a CPU-only machine replace `cu126` with `cpu` in the PyTorch index URL. Keep the environment inside the project.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r unified-backend/requirements.txt pytest
.\run.ps1 -Build
```

The launcher builds React when needed, verifies local model files and starts one server bound to loopback. The first setup needs internet access for libraries and about 1.2 GB of model files. The CUDA libraries require several more GB of disk space. The model setup script reuses matching files in the sibling voice and text repositories and downloads missing files from pinned public Hugging Face revisions. It verifies SHA-256 digests before replacing staged files. Local inference keeps samples on your machine.

When CUDA and bfloat16 are available the app uses the GPU. To force the CPU, set `$env:DETECTOR_DEVICE = "cpu"` before starting. Models load on first use, one request at a time. To run with a new compact voice checkpoint set `$env:VOICE_CHECKPOINT` to the absolute path to its weights before launch.

## What gets checked

| Input | Limits and behavior |
|---|---|
| Image | Still JPG, PNG, BMP or WebP. 32 pixels minimum per side, up to 48 megapixels and 12:1 aspect ratio. [Smaug](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) checks three crops and averages their logits. |
| Voice | Mono or stereo WAV, MP3 or FLAC, 1–180 seconds. The included compact CNN averages overlapping or adjacent two-second windows, skips silence and repeats very short clips to fill a window. Use speech only. |
| Text | Paste English prose or upload UTF-8 TXT, DOCX paragraphs or an unlocked, text-based PDF up to 50 pages. No OCR. [DistilBERT](https://huggingface.co/LaabhGupta/Text-Anti-Spoofing) checks up to 32 sections of 254 content tokens each. Limit 40,000 characters, minimum 20 words. |
| Video | MP4, M4V, MOV or WebM with one video track. Up to 60 seconds and 1080p, with at most 3,601 frames. H.264 with AAC is recommended. Up to five frames are checked with Smaug and the first audio track goes to the speech model if decodable. |
| Link | Public HTTPS direct files, article paragraphs and static embedded images, audio or videos. HTML is limited to 2 MiB. |

### Choose what a link checks

**Auto** detects the type of a direct file. For a page with at least 20 words of paragraph text, it checks the article. Otherwise it looks for an embedded video, audio recording or image, in that order. Use **Text**, **Image**, **Audio** or **Video** to select one type on a mixed page. The result identifies the type and final host. The page selector checks the first matching static source or matching Open Graph metadata. For an exact asset, paste its direct link.

Pages requiring JavaScript, sign-in, streaming manifests or platform-specific players may not expose a direct file. Some hosts block server downloads. Upload the content if you have permission.

### Read a video result

Each timestamp reports an image model signal or an uncertain result. The audio model checks for synthetic speech. Ignore it for music, sound effects and other non-speech audio. Missing, too short, unsupported or silent tracks have no speech score. There is no combined probability. A clip may contain genuine footage with generated narration or the reverse. This experimental check can miss edits between samples, motion artifacts and lip-sync manipulation. See [evaluation limits](EVALUATION.md#video).

[PyAV](https://pyav.org/docs/stable/) decodes the clip from memory in a time-limited subprocess. Update dependencies with `python -m pip install -r unified-backend/requirements.txt` in the activated environment when upgrading an existing checkout. Restart the local server after backend changes.

The file limit is 12 MiB. For links, the destination website sees a request from the server running Trace. Only public IPv4 addresses on HTTPS port 443 are supported. The client connects to the resolved address and preserves the hostname for [TLS verification](https://www.python-httpx.org/advanced/extensions/#sni_hostname). Each redirect and embedded source is checked independently. Up to three HTTPS redirects per resource and bounded gzip responses are supported. Private destinations are rejected. The app does not maintain an upload history. Local multipart parsing may temporarily spool files to disk. The hosted service uses a third-party queue. Keep private data out of the public demo, including login URLs and signed file links.

## Interpret results

A strong or weak AI signal is a model judgment. It does not establish authenticity, authorship or factual truth. Re-recorded speech and writing outside the training domain are especially difficult. Verify the original source before acting on a result.

The UI returns **Inconclusive** for scores strictly between 0.30 and 0.70, strongly disagreeing sections or crops (at least one at or below 0.25 and another at or above 0.75), passages below 50 words, or text with many unknown tokens. These are provisional display rules. The scores have not been calibrated as probabilities of authorship.

## Hosting

The existing [Netlify project](https://anti-spoofing.netlify.app/) builds `unified-frontend` from the main branch using [netlify.toml](netlify.toml). The public build uses `REACT_APP_SPACE_URL` to call the [Trace Space](https://huggingface.co/spaces/LaabhGupta/trace-anti-spoofing). The frontend submits a job to `POST /gradio_api/call/analyze` and reads the completion from the matching event ID. See the [Space contract](unified-backend/SPACE.md). Do not put credentials in React environment variables. No private API key is required to analyze a submission.

The Space runs speech and text on CPU. It requests [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) for images and batches of video frames and falls back to CPU if the GPU quota is exhausted. The shared service may sleep, queue requests or reach capacity. It is a free public demo with no availability guarantee. Local inference remains available offline once the weights are ready.

To release a backend change, the Space owner signs in with `hf auth login` and runs `python unified-backend/publish_space.py` from the activated environment. This publishes an explicit list of files and checks the target account and free hardware. GitHub pushes update the Netlify frontend separately. For local adapter testing install `gradio==6.34.0`, stage weights and run `python unified-backend/space_app.py`. Hugging Face supplies the spaces library in the hosted environment.

## Related repositories

| Project | Purpose |
|---|---|
| [Image](https://github.com/Laabh-Gupta/Image-Anti-Spoofing) | Smaug detector, earlier CNN and ViT experiments and a standalone API |
| [Voice training](https://github.com/Laabh-Gupta/Voice_Anti_Spoofing_System) | FoR data preparation, compact model, training logs and offline prediction |
| [Voice application](https://github.com/Laabh-Gupta/Voice-Anti-Spoofing-Web-App) | Standalone speech API and [voice interface](https://voiceantispoofing.netlify.app/) |
| [Text](https://github.com/Laabh-Gupta/Text-Anti-Spoofing) | DistilBERT, document parsing and section scoring |

The unified checkout includes its own detector code and voice checkpoint. Changes to an individual model repository must also be integrated here before publishing the Space.

## Development

- The active app is in `unified-backend` and `unified-frontend`. The older `separated-backend` directory is archival. For local FastAPI development, the React client uses port 8000 and local production builds use the same origin. Override the REST base URL with `REACT_APP_API_URL` at build time.
- API docs are at [/docs](http://127.0.0.1:8000/docs). File uploads use multipart field `file` at `POST /predict/` or `/predict/{image,voice,text,video}`. Send JSON with `text` to `/predict/paste` or `url` to `/predict/link`. The optional link field `target` accepts `auto`, `text`, `image`, `voice` (alias `audio`) or `video`. For video read `visual.samples`, `audio` and `audio_reason`. For individual checks use `verdict` and `reason` for display. Legacy `predicted_class` and `confidence` fields reflect the raw winning class even on inconclusive inputs.
- Run backend tests with `.\.venv\Scripts\python.exe -m pytest -q unified-backend`. The checkpoint integration test requires staged models.
- Run frontend tests with `npm.cmd --prefix unified-frontend test -- --watchAll=false --runInBand`.
- [EVALUATION.md](EVALUATION.md) contains the local training commands, held-out comparisons, external data samples and priorities for the next experiments.
