# Contributing to Sensa AI

Thank you for helping! Issues and pull requests in English or Turkish are both fine.

## The one strict rule

**Never post gore.** No images, videos, screenshots, blurred screenshots or links, in issues, pull requests or commits. The maintainer has mirror-touch synesthesia, and seeing it causes physical pain. Describe the scene in words, or give the title and time ("around 12:40, the blur came late").

## Good places to start

- Translate command output or a document from Turkish to English
- Try the balloon demo on Windows or Linux and report what breaks
- Improve the desktop or browser player
- Report false alarms: what was blurred, and at what time

For larger changes, please open an issue first so we can agree on the approach.

## Set up

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]" av
```

## Before you open a pull request

```bash
ruff check src tests tools
black --check src tests tools
mypy src
pytest
```

- Use only synthetic, blood-free images in tests.
- Don't commit videos, images or model weights. CI rejects them.
- Settings and thresholds live in `config/params.yaml`, each with its source.
- Report results as measured, including the bad ones.
