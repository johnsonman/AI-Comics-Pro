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

> 💡 **Key terms**:
> - **Panel**: A single rectangular frame in a manga page, bordered by thick black lines
> - **Segmentation**: Pixel-level classification that separates foreground (characters) from background
> - **GAN**: Generative Adversarial Network — two neural networks (Generator + Discriminator) trained together to produce realistic outputs
> - **Connected Components**: A classic CV algorithm that groups adjacent foreground pixels into distinct objects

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

Upload any B&W manga page and get a complete end-to-end visualization in the Gallery:

```
Gallery output (8–12 clickable images):
 ① Original — unmodified input page
 ② Panel Detection — green bounding boxes showing detected panels
 ③ Character Mask Overlay — colored regions show which pixels were detected as characters
 ④-{N} Individual Characters — transparent-background PNG of each isolated character
 ⑤ Whole-Page GAN Color — MangaColorizator output for the entire page
 ⑥-{N} Colored Characters — each character individually colorized (best quality per character)
 ⑦ Characters Only (B&W bg) — colored characters composited back onto the original B&W page
 ⑧ Final Composite (most vivid) — per-character coloring blended onto the whole-page colored background
```

---

## 🧠 4-Stage Segmentation Refinement

**Segmentation** (or "mask prediction") is the hardest part of manga character extraction — standard models miss fine details. `rembg` wraps two state-of-the-art networks:
- **U2-Net**: A UNet-based model with nested residual blocks; accurate boundaries, trained on general backgrounds
- **ISNet-General**: An implicit segmentation model with wider foreground recall

Both models miss hair strands, clothing folds, and small stickers on manga pages. We designed **4 safeguards** in combination:

### ① Dual-Model Fusion

```
Mask_fused = Mask_isnet ∪ Mask_u2net
```

ISNet-General has broader recall (+43% foreground pixels), U2-Net has tighter boundaries. Taking the **union (∪)** means a pixel is labeled foreground if *either* model says it is — this maximizes coverage at the cost of occasional false positives (corrected by later stages).

### ② Morphological Closing

```
Mask_closed = MORPH_CLOSE(Mask_fused, kernel=11)
```

**Morphological Closing** is a classic image operation: dilate then erode. It fills small gaps in the foreground while keeping overall shape. **Kernel=11** means a 11×11 pixel structuring element — calibrated to bridge broken hair strands and clothing borders without merging separate characters.

### ③ Internal Hole Filling

**floodFill** (from OpenCV) starts from image borders and floods outward. Any enclosed holes inside the mask — cut by speech bubbles or halftone dots (the classic dot patterns in printed manga) — get filled in as foreground pixels.

### ④ GAN Re-Segmentation (most impactful)

```
colored_lineart = MangaColorizator(clean_panel)
Mask_refine = rembg(colored_lineart)   # higher fg/bg contrast after coloring
Mask_final = Mask_fused ∪ Mask_refine
```

This is our **secret sauce**. After MangaColorizator (a PyTorch UNet-based GAN) colorizes the panel, black characters become colored humans against a white page — the **foreground/background contrast** dramatically increases. `rembg` then re-segments with much more confidence, picking up eyelashes, wrist details, and tiny accessories it completely missed on the first pass.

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

Comic speech bubbles (round shapes with text inside) are *not* characters. We skip them when the mask matches all three: nearly circular aspect ratio, contains multiple internal holes (the text lines), and occupies < 10% of the panel area.

### Cross-Panel Fragment Merging

When a character spans **two vertically adjacent panels**, the mask gets cut in half. We merge fragments if they: overlap horizontally, are close vertically (< 20px gap), and together form a roughly human-shaped bounding box.

---

## 🎨 Coloring Strategies

| Strategy | Effect | Use Case |
|:---|:---|:---|
| **Characters Only** | Colored characters, B&W rest | Stylization, character emphasis |
| **Whole Page** | Full-page color | Full page redraw |
| **Hybrid Composite** | Per-character coloring + whole-page background | Most vivid characters, natural transition |

MangaColorizator (PyTorch GAN, [networks/generator.zip](networks/generator.zip)) uses a **clean-up approach**: fill all non-foreground pixels with pure white → GAN colorizes the whole image → blend the colored mask back onto the original via alpha compositing. This avoids the GAN hallucinating backgrounds.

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

First run auto-downloads the segmentation models to your local machine:
- `u2net.onnx` (176MB) — U2-Net ONNX Runtime model → `~/.rembg/models/`
- `isnet-general-use.onnx` (179MB) — ISNet-General → `~/.rembg/models/`

These are **ONNX** models — a portable format that runs on CPU via `onnxruntime` without any deep-learning framework. No GPU required for segmentation.

MangaColorizator weights — place manually:

```bash
# MangaColorizator GAN coloring weights (PyTorch .zip archive containing generator.pth)
# networks/generator.zip (~123MB)

# FFDNet denoiser (optional, improves GAN output quality)
# denoising/models/net_rgb.pth (~10MB)

# Mask R-CNN (optional — only needed if you want to run Mask R-CNN baseline, requires Keras 2.x)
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

**Hugging Face Spaces** is a free platform for hosting ML demos. Think of it as a GitHub + server — push your code, get a permanent public URL. You can use their free T4 GPU or run on CPU.

```bash
# 1. Install HF CLI + login
pip install huggingface_hub
huggingface-cli login        # token from https://huggingface.co/settings/tokens

# 2. Upload generator.zip to HF Hub (one-time, makes it available to the Space)
huggingface-cli upload johnsonman/AI-Comics-Pro-weights \
    networks/generator.zip \
    --repo-type model

# 3. Create Space + push code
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

**Google Colab** is a free Jupyter notebook environment in the browser — no Python, no CUDA, no dependencies to install locally. Each "session" gives you a fresh VM with 12GB+ RAM and optionally a GPU.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/johnsonman/AI-Comics-Pro/blob/main/colab_quickstart.ipynb)

**Runtime → Run All** → Wait for the cell output `Running on public URL: https://xxxx.gradio.live` — that's a **gradio.live tunnel** (a free temporary HTTPS URL that forwards traffic back to your Colab VM). Click it and you get your own Web UI!

> 💡 Enable GPU first: **Runtime → Change runtime type → Hardware accelerator → T4 GPU** (speeds up coloring ~10×)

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
| **Segmentation (masking)** | rembg — wraps **ISNet-General** (broader recall) + **U2-Net** (tighter boundaries) | Pixel-level foreground/background separation, the first step in every character extraction |
| **GAN Coloring** | MangaColorizator — PyTorch **UNet** (a contracting-expanding CNN architecture) | Converts B&W line art to full-color manga; trained on manga-style datasets |
| **Denoising** | FFDNet — Feed-Forward Denoising Net | Removes halftone dots and scan noise before coloring; improves GAN output quality |
| **Panel Detection** | OpenCV `RETR_TREE` contour hierarchy parser | Extracts rectangular frames from black border outlines in manga pages |
| **Connected Components** | OpenCV `connectedComponentsWithStats` | Splits merged character clusters into individual characters; counts area/centroid per object |
| **Cross-Panel Merge** | Custom vertical adjacency + horizontal overlap heuristic | Reassembles a single character whose body spans multiple panels |
| **Web UI** | Gradio Blocks (Python-first UI framework for ML demos) | Browser-based visualization, no frontend code required |

---

## 📖 Glossary

| Term | Definition |
|:---|:---|
| **Bounding Box (bbox)** | The smallest rectangle containing an object; defined as `(x, y, width, height)` |
| **Convolutional Neural Network (CNN)** | A type of neural network that learns spatial hierarchies from images; the backbone of modern computer vision |
| **Foreground / Background** | A binary classification — the subject of interest (characters) vs. everything else (page, panels, speech bubbles) |
| **Generative Adversarial Network (GAN)** | Two competing networks: a Generator that creates realistic fakes, and a Discriminator that tries to spot fakes. Training stabilizes the Generator. |
| **GPU (CUDA)** | Graphics Processing Units with hundreds of cores; parallelizes matrix operations used in neural networks. NVIDIA CUDA is the dominant framework. |
| **Halftone Dots** | Tiny dot patterns used in printed manga to create gray tones from pure black ink; must be removed/ignored by the model |
| **Inference** | Running a trained model on new data (not training); typically much faster than training |
| **Kernel (image processing)** | A small window (e.g. 11×11 pixels) slid across the image during operations like morphological closing |
| **Mask** | A 2D array where each pixel value indicates whether it belongs to the target object (255) or not (0) |
| **ONNX** | Open Neural Network Exchange — a standard format for portable model deployment across frameworks |
| **Recall vs. Boundary Accuracy** | Recall = what percentage of true foreground pixels are detected; Boundary Accuracy = how precisely the detected edge follows the real edge. Often a trade-off. |
| **Structuring Element** | The kernel shape (usually rectangular or elliptical) used in morphological operations |
| **T4 (GPU)** | NVIDIA T4 — a consumer-class GPU widely available for free on Google Colab and Hugging Face Spaces |
| **UNet** | A CNN architecture with skip connections between encoder and decoder; excellent for pixel-level tasks (segmentation, coloring, super-resolution) |
| **U2-Net / ISNet** | Two state-of-the-art segmentation architectures. U2-Net has nested residuals. ISNet uses implicit representation for sharper boundaries. |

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
