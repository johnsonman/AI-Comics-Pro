🎨 **AI Comics Pro** — Accurate Character Extraction · 4-Stage Refinement · GAN Per-Character Coloring

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-green)](https://gradio.app/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.x-red)](https://opencv.org/)
[![rembg](https://img.shields.io/badge/rembg-2.x-purple)](https://github.com/danielgatis/rembg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **🌐 Language**: [English](#) · [简体中文](README.md)

### 🚀 Try It Now

| Method | Difficulty | Description | Launch |
|:---|:---|:---|:---|
| **🖥️ Local Web UI** | ⭐ | Double-click `.bat`, open http://localhost:7860 | `start_webui.bat` |
| **📓 Google Colab** | ⭐ | Zero-config, Google account, free GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/johnsonman/AI-Comics-Pro/blob/main/colab_quickstart.ipynb) |
| **🤗 Hugging Face Spaces** | ⭐⭐ | Permanent online, free GPU, requires HF token | See deployment guide below |

Pipeline: **Panel Detection → Dual-Model Segmentation → Morphological Closing → GAN Re-Segmentation → Connected Components → Per-Character Coloring → Compositing**

```
┌─────────┐   ┌──────────┐   ┌──────────────────┐   ┌───────────┐
│  Black & │──►│  Panel   │──►│  ISNet ∪ U2-Net  │──►│ Morpho     │   ┌─────────────┐
│  White   │   │  Detect  │   │  Dual-Model Fusion│   │ Close k=11 │   │ MangaColor  │
│  Comic   │   │          │   │                  │   │            │   │ izator GAN  │
└─────────┘   └──────────┘   └──────────────────┘   └─────┬─────┘──►│ Coloring    │
                                                         │        └──────┬──────┘
                                         GAN Re-Segment ◄──────────┘
                                                         │
                                         Connected Components
                                                         │
                                         Cross-Panel Merge Fragments
                                                         │
                                         Per-Character Color + Composite
```

| ① Input | ② Panel Detection | ③ Characters-Only Colored | ④ Final Composite |
|:---:|:---:|:---:|:---:|
| <img src="docs/showcase/12_input.jpg" width="170"> | <img src="docs/showcase/12_detections.jpg" width="170"> | <img src="docs/showcase/12_chars_only_colored.jpg" width="170"> | <img src="docs/showcase/12_final_composite.jpg" width="170"> |

---

## 🖼️ Live Web UI

```bash
python webui.py
# → http://localhost:7860
```

Upload any B&W manga page and get a complete end-to-end visualization:

```
Gallery output (8–12 images):
 ① Original       ② Panel Detection    ③ Character Mask Overlay
 ④-{N} Individual Characters  ⑤ Whole-Page GAN Color  ⑥-{N} Colored Characters
 ⑦ Characters Only (B&W bg)          ⑧ Final Composite (most vivid)
```

---

## 🧠 4-Stage Segmentation Refinement

rembg (U2-Net / ISNet) misses fine details on manga pages — hair strands, clothing folds, stickers. We designed 4 safeguards:

### ① Dual-Model Fusion

```
Mask_fused = Mask_isnet ∪ Mask_u2net
```

ISNet-General has broader recall (+43% foreground pixels), U2-Net has tighter boundaries. Union covers both.

### ② Morphological Closing

```
Mask_closed = MORPH_CLOSE(Mask_fused, kernel=11)
```

Bridges broken hair strands and clothing borders.

### ③ Internal Hole Filling

`floodFill` from image borders outward fills holes cut by speech bubbles or halftone dots.

### ④ GAN Re-Segmentation (most impactful)

```
colored_lineart = MangaColorizator(clean_panel)
Mask_refine = rembg(colored_lineart)   # higher fg/bg contrast after coloring
Mask_final = Mask_fused ∪ Mask_refine
```

After coloring, black characters vs. white pages have much stronger contrast, so rembg picks up details it missed on the first pass.

Triggers when **either**:
- Panel foreground ratio < 30%
- Any character mask touches its own bounding box edge

**Quantitative impact (10 test pages)**:

| Page | No Refine | With 4-Stage Refine | Gain |
|---|:---:|:---:|:---:|
| 10.png | 1 | **2** | +100% |
| 12.jpg | 1 | **3** | +200% |
| 13.jpg | 1 | **4** | +300% |
| 15.jpg | 1 | **2** | +100% |
| 18.jpg | 1 | **2** | +100% |
| 19.jpg | 1 | **2** | +100% |
| 9.jpg | 1 | **3** | +200% |

### Speech Bubble Filtering

Mask is nearly circular + multiple internal holes (text) + area < 10% of panel → skip.

### Cross-Panel Fragment Merging

Fragments in vertically adjacent panels that overlap horizontally and are close vertically → merge as same character.

---

## 🎨 Coloring Strategies

| Strategy | Effect | Use Case |
|:---|:---|:---|
| **Characters Only** | Colored characters, B&W rest | Stylization, character emphasis |
| **Whole Page** | Full-page color | Full page redraw |
| **Hybrid Composite** | Per-character coloring + whole-page background | Most vivid characters, natural transition |

MangaColorizator (PyTorch GAN, [networks/generator.zip](networks/generator.zip)) uses a clean-up approach: fill non-foreground with white → colorize → blend back via mask.

---

## 📦 Project Structure

```
AI Cartoon Pro/
├── webui.py                  # 🖥️ Gradio Web UI
├── start_webui.bat           # 🚀 Windows one-click launch
├── character_extract_colorize.py   # 🧠 Core pipeline (4-stage refine + color)
├── character_colorizer.py    # Alternative OpenCV extraction + coloring tool
├── colorizator.py            # MangaColorizator GAN wrapper
├── inference.py              # Original CLI entry point
├── Cartoon maskrcnn/        # 📚 Mask R-CNN manga segmentation model
│   ├── mrcnn/                #   Mask R-CNN core
│   ├── train.py              #   Training script
│   └── cut and mask_test.py  #   Inference script
├── denoising/                # 🔧 FFDNet denoiser (pre-color)
├── networks/                 # 🧩 PyTorch Generator / Extractor
├── utils/                    # resize_pad and helpers
├── docs/showcase/            # 🖼️ README showcase images
├── spaces/                   # 🤗 Hugging Face Spaces config
├── colab_quickstart.ipynb    # 📓 Google Colab one-click notebook
└── .gitignore                # Excludes .pth / .zip / .h5 weights
```

---

## 🚀 Quick Start

### Requirements

```bash
python >= 3.9
# CPU mode (default)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torchvision gradio rembg opencv-python pillow matplotlib

# GPU mode (optional)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Download Weights

First run auto-downloads `u2net.onnx` (176MB) and `isnet-general-use.onnx` (179MB) to `~/.rembg/models/`.

MangaColorizator weights — place manually:

```bash
# MangaColorizator GAN coloring weights
# networks/generator.zip (~80MB)
# networks/extractor.pth (~60MB)

# FFDNet denoiser
# denoising/models/net_rgb.pth (~10MB)

# Mask R-CNN (optional, Keras 2.x environment)
# Cartoon maskrcnn/mask_rcnn_coco.h5
```

### Option 1: Web UI (⭐ Recommended, Visual Test)

**Windows users — easiest, double-click:**
```
👉 Double-click start_webui.bat
👉 Browser opens http://localhost:7860
👉 Upload any B&W manga → Click 🚀
👉 View Gallery with 8–12 end-to-end results
```

**Or command line:**
```bash
python webui.py --port 7860
# Open http://localhost:7860
# Upload comic → Wait ~30–90s (CPU) → View Gallery
# Close terminal window to stop
```

**Gallery output:**
```
① Original        ② Panel Detection       ③ Character Mask
④-{N} Individual  ⑤ Whole-Page GAN Color  ⑥-{N} Colored Char
⑦ Characters Only  ⑧ Final Composite
```

### Option 2: CLI Batch Processing

```bash
# Single image
python character_extract_colorize.py -i images/test/18.jpg -o output

# Batch + whole-page coloring
python character_extract_colorize.py -i images/test -o output -wp

# Extract only, no coloring
python character_extract_colorize.py -i images/test -o output -nd

# GPU acceleration
python character_extract_colorize.py -i images/test -o output -g
```

### Option 3: Python API

```python
from character_extract_colorize import (
    PanelDetector, CharacterExtractor,
    MangaColorizerWrapper, process_image
)

# One-shot
process_image("18.jpg", "output", do_colorize=True, device="cpu")

# Fine-grained control
detector   = PanelDetector()
extractor  = CharacterExtractor(primary_model="isnet-general-use",
                                 secondary_model="u2net", do_gan_refine=True)
colorizer  = MangaColorizerWrapper(device="cpu")

panels  = detector.detect(image_bgr)
chars   = extractor.extract_from_panels(image_bgr, panels)
results = colorizer.colorize(...)
```

### Option 4: Hugging Face Spaces (Permanent Online)

```bash
# 1. Install HF CLI + login
pip install huggingface_hub
huggingface-cli login        # token from https://huggingface.co/settings/tokens

# 2. Upload generator.zip to HF Hub (one-time)
huggingface-cli upload johnsonman/AI-Comics-Pro-weights \
    networks/generator.zip \
    --repo-type model

# 3. Create Space
huggingface-cli create-repo AI-Comics-Pro --repo-type space --space-sdk gradio
huggingface-cli push AI-Comics-Pro --repo-type space --branch main
# Open https://huggingface.co/spaces/johnsonman/AI-Comics-Pro
```

**Or manually:**
1. Visit https://huggingface.co/spaces/new
2. SDK: **Gradio**
3. **File → Add Git → Add external Git**, enter this repo URL
4. Hardware: **T4 (free)** or CPU-basic
5. Deploy and test online

### Option 5: Google Colab (Zero Config)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/johnsonman/AI-Comics-Pro/blob/main/colab_quickstart.ipynb)

**Runtime → Run All** → Wait for `Running on public URL: https://xxxx.gradio.live` → Click the link!

> 💡 Enable GPU: **Runtime → Change runtime type → Hardware accelerator → T4 GPU**

---

## 🖼️ More Results

### Case #1 — 12.jpg (4 characters, 3 panels)

| Input | Char #1 | Char #2 | Char #3 | Char #4 |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/showcase/12_input.jpg" width="150"> | <img src="docs/showcase/12_char00_raw.png" width="90"> | <img src="docs/showcase/12_char01_raw.png" width="90"> | <img src="docs/showcase/12_char02_raw.png" width="90"> | <img src="docs/showcase/12_char03_raw.png" width="90"> |
| | <img src="docs/showcase/12_char00_colored.png" width="90"> | <img src="docs/showcase/12_char01_colored.png" width="90"> | <img src="docs/showcase/12_char02_colored.png" width="90"> | <img src="docs/showcase/12_char03_colored.png" width="90"> |

**Composition comparison** (click to enlarge):
- <img src="docs/showcase/12_whole_page_colored.jpg" width="150"> Whole-page GAN color
- <img src="docs/showcase/12_chars_only_colored.jpg" width="150"> Characters only
- <img src="docs/showcase/12_final_composite.jpg" width="150"> Final composite (recommended)

### Case #2 — 10.jpg (2 characters)

| Input | Final Composite |
|:---:|:---:|
| <img src="docs/showcase/10_input.jpg" width="180"> | <img src="docs/showcase/10_final_composite.jpg" width="180"> |
| Character #1 | <img src="docs/showcase/10_char00_raw.png" width="90"> → <img src="docs/showcase/10_char00_colored.png" width="90"> |

---

## 📚 Tech Stack

| Component | Implementation | Purpose |
|:---|:---|:---|
| **Segmentation** | rembg (ISNet-General + U2-Net) | Manga foreground segmentation |
| **GAN Coloring** | MangaColorizator (PyTorch UNet) | B&W line art → color manga |
| **Denoising** | FFDNet | Halftone removal before coloring |
| **Panel Detection** | OpenCV RETR_TREE contours | Black border bounding box hierarchy |
| **Connected Components** | OpenCV connectedComponents | Multi-character split / bubble filter |
| **Cross-Panel Merge** | Vertical adjacency detection | Merge same character split across panels |
| **Web UI** | Gradio Blocks | Browser-based visualization |

---

## 📖 References

- [MangaColorizator: manga coloring from line art](https://github.com/SerialLainss/MangaColorizer)
- [rembg: remove image backgrounds with U2-Net](https://github.com/danielgatis/rembg)
- [Mask R-CNN for object detection](https://github.com/matterport/Mask_RCNN)
- [FFDNet: Toward a fast and flexible solution for CNN-based image denoising](https://github.com/cszn/FFDNet)

---

## 📄 License

MIT — Free for research, education, and commercial use.

---

## 🙏 Credits

- [MangaColorizator](https://github.com/SerialLainss/MangaColorizer) — Coloring GAN weights & framework
- [rembg](https://github.com/danielgatis/rembg) — ISNet / U2-Net segmentation models
- [Mask R-CNN for Shapes](https://github.com/matterport/Mask_RCNN) — Panel segmentation baseline
- [Gradio](https://gradio.app/) — Web UI framework
