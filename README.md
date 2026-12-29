<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="">

# Sensa AI

**Watch the film. Skip the gore, not the scene.**

Sensa AI finds blood and gore in a video before you reach it and softly blurs only that area.<br>
Free, open source, and runs on your own computer.

[![CI](https://github.com/sulku-AI/sensa-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/sulku-AI/sensa-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
![Status: research prototype](https://img.shields.io/badge/status-research%20prototype-orange.svg)

**English** | [Türkçe](README.tr.md)

[Try it](#try-it-in-two-minutes) · [How it works](#how-it-works) · [Results](#results-so-far) · [Roadmap](#roadmap) · [Contribute](#contributing)

<img src="docs/assets/demo.webp" width="860" alt="Two copies of the same drawn scene. On the left, a red balloon with white dots drifts past hills. On the right, only the balloon is blurred.">

<sub>A drawn, blood-free scene. The tracking and blur are Sensa AI's own; a simple red-color detector stands in for the trained model.</sub>

</div>

## Why

For people with mirror-touch synesthesia, seeing an injury on screen can physically hurt. Others avoid gore because of trauma, anxiety, or simply because they don't enjoy it. Content filters often skip the scene or mute it, so you lose part of the story.

I have mirror-touch synesthesia, and I wanted to keep watching. So Sensa AI leaves the film running and hides only the part that hurts.

## What it does

- **Blurs the area, not the frame.** The blur follows the shape and has soft edges.
- **Looks 30 seconds ahead,** so the blur is there before the scene is.
- **Works locally.** Your videos are never uploaded.
- **Keeps your video untouched.** Blur data goes into a small [`.blurtrack.json`](docs/BLURTRACK_FORMAT.md) file, much like subtitles. Other players can use it too.
- **Lets you choose the strength:** light, medium or strong.
- **Has a panic key.** Press <kbd>Esc</kbd> or <kbd>b</kbd> and the screen goes black at once.

> [!WARNING]
> This is a research prototype. It misses some scenes and sometimes blurs harmless red objects. Please don't rely on it yet if seeing gore could harm you.

## Try it in two minutes

You need Python 3.10 or newer. [FFmpeg](https://ffmpeg.org/) is optional and keeps the sound in exported videos. This demo has no blood in it and downloads no AI model.

```bash
git clone https://github.com/sulku-AI/sensa-ai.git
cd sensa-ai
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .

python -m tools.make_proxy_video balloon.mp4                # draw a test video
python -m sensa_ai.pipeline analyze balloon.mp4 --proxy     # find the red balloon
python -m sensa_ai.pipeline render balloon.mp4 balloon.blurtrack.json blurred.mp4
```

Open `blurred.mp4` to see the result.

<details>
<summary><b>Use it on a real video</b></summary>

<br>

```bash
pip install -e ".[models,player]"
python -m sensa_ai.pipeline analyze film.mp4
python -m sensa_ai.player film.mp4 --track film.blurtrack.json
```

**The trained model isn't public yet.** Without it, Sensa AI falls back to [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), a general model that is downloaded on first use. OWLv2 caught only about half of the test images, so expect many misses.

Command output and most of the detailed docs are still in Turkish. Translating them is a great way to help.

</details>

## How it works

```mermaid
flowchart LR
    A[Your video] --> B[Find blood and gore<br>6 times per second]
    B --> C[Link detections<br>and drop one-frame flickers]
    C --> D[.blurtrack.json]
    D --> E[Player<br>blurs as you watch]
    D --> F[Export<br>a blurred copy]
```

The main detector is an [RF-DETR-Seg Nano](https://github.com/roboflow/rf-detr) model trained for this project. It outlines the area instead of drawing a box. An optional audio cue raises confidence when there is screaming and lowers it for kitchen sounds.

## Results so far

| Test | Result | Keep in mind |
|---|---|---|
| Photos with blood | **44 of 46** caught | Small test set, not film frames |
| Photos without blood | **1 of 38** blurred by mistake | Easy negatives, few red objects |
| One TV episode kept out of training | False alarms fell from **4.45 to 0.49 per minute** | One episode, labels suggested by models |
| Speed on a MacBook Air M5 | About **6× faster than playback** | Measured on generated frames |

The first model did well on photos and then failed on a real show: it treated almost everything red as blood. Training on its own mistakes and ignoring one-frame flickers brought false alarms down. Every experiment is kept in [`experiments/results`](experiments/results), and the ideas that failed are in [`FAILED_APPROACHES.md`](docs/FAILED_APPROACHES.md) (both in Turkish).

## Built without looking at blood

The person who makes this can't look at the thing it detects, so the project is designed around that:

- Tests use only drawn shapes and red balloons.
- Previews are small, gray and pixelated.
- No footage or model weights are stored here, and CI rejects media files. The balloon demo above is the only exception.

You can contribute without seeing any gore.

## Roadmap

- [x] Analyze a video and export a blurred copy
- [x] Desktop player that looks 30 seconds ahead
- [x] First trained model, tested on a TV episode
- [ ] Test on more films and shows, with labels checked by people
- [ ] Publish the trained model
- [ ] One-step installer
- [ ] Browser extension

## Contributing

Translations, Windows and Linux testing, and work on the player are all welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md), or [open an issue](https://github.com/sulku-AI/sensa-ai/issues/new/choose) to share an idea.

**Please never post gore, links to it, or screenshots of it.** Describe it in words or give the time in the video.

## License

[MIT](LICENSE). Sensa AI is a non-profit project. Models you download have their own licenses, listed in [`config/models.yaml`](config/models.yaml).
