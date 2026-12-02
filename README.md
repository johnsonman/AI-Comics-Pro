🎨 **AI Comics Pro** — 漫画人物精准提取 · 四重补全 · GAN 单独上色

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/Gradio-6.x-green)](https://gradio.app/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5.x-red)](https://opencv.org/)
[![rembg](https://img.shields.io/badge/rembg-2.x-purple)](https://github.com/danielgatis/rembg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **🌐 语言 Language**: [简体中文](#) · [English](README_EN.md)

### 🚀 立即可视化测试

| 方式 | 难度 | 特点 | 一键启动 |
|:---|:---|:---|:---|
| **🖥️ 本地 Web UI** | ⭐ | 双击 .bat，浏览器打开 http://localhost:7860 | `start_webui.bat` |
| **📓 Google Colab** | ⭐ | 零配置，Google 账号即可，免费 GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/johnsonman/AI-Comics-Pro/blob/main/colab_quickstart.ipynb) |
| **🤗 Hugging Face Spaces** | ⭐⭐ | 永久在线，免费 GPU，需 HF token | 见下方部署指南 |

Pipeline 架构：**分镜检测 → 双模型抠图 → 形态学补洞 → GAN 二次抠图 → 连通域拆人 → 单独上色 → 合成**

```
┌─────────┐   ┌──────────┐   ┌──────────────────┐   ┌───────────┐
│  黑白    │──►│  分镜    │──►│  ISNet ∪ U2-Net  │──►│  形态学   │   ┌─────────────┐
│  漫画页  │   │  检测    │   │  双模型抠图融合  │   │  补洞闭算 │   │ MangaColor  │
└─────────┘   └──────────┘   └──────────────────┘   └─────┬─────┘──►│ izator 上色 │
                                                         │        └──────┬──────┘
                                                  GAN 二次抠图 ◄─────────┘
                                                         │
                                                  连通域拆人
                                                         │
                                                   跨分镜合并碎片
                                                         │
                                                   单独上色 + 合成
```

| ① 原始输入 | ② 分镜检测 | ③ 仅人物上色 | ④ 最终合成 |
|:---:|:---:|:---:|:---:|
| <img src="docs/showcase/12_input.jpg" width="170"> | <img src="docs/showcase/12_detections.jpg" width="170"> | <img src="docs/showcase/12_chars_only_colored.jpg" width="170"> | <img src="docs/showcase/12_final_composite.jpg" width="170"> |

---

## 🖼️ Live Web UI

启动：

```bash
python webui.py
# → http://localhost:7860
```

在浏览器里上传任意黑白漫画页即可得到完整的端到端可视化结果：

```
Gallery 输出（8–12 张）：
 ① 原始漫画      ② 分镜检测       ③ 人物 Mask 可视化
 ④ 独立人物 #N   ⑤ 整页 GAN 上色   ⑥ 上色人物 #N
 ⑦ 仅人物上色（背景保持黑白）       ⑧ 最终合成（人物最鲜艳）
```

---

## 🧠 四重补全机制

rembg (U2-Net / ISNet) 在漫画上会漏识别头发丝、衣服褶皱、贴纸等细小前景。我们设计了四重保险：

### ① 双模型融合

```
Mask_fused = Mask_isnet ∪ Mask_u2net
```

ISNet-General 识别广（+43% 前景像素），U2-Net 边界准；取并集覆盖两者优点。

### ② 形态学闭运算

```
Mask_closed = MORPH_CLOSE(Mask_fused, k=11)
```

把断裂的头发丝、衣服边界连起来。

### ③ 填充内部孔洞

用 `floodFill` 从边缘外溢，把 mask 内部被台词/网点切开的空洞补满。

### ④ GAN 二次抠图（最关键）

```
彩色线稿 = MangaColorizator(clean_panel)
Mask_refine = rembg(彩色线稿)     # 上色后前景/背景对比度更强
Mask_final = Mask_fused ∪ Mask_refine
```

上色之后黑色人物和白色背景对比度显著提升，rembg 会识别到第一次漏掉的细节。

触发条件（满足其一即触发）：
- 分镜前景占比 < 30%
- 任意人物 mask 贴到了自己 bbox 的边缘

**效果对比（10 张测试漫画页）**：

| | 无补全 | 有四重补全 | 提升 |
|---|:---:|:---:|:---:|
| 10.png | 1 | **2** | +100% |
| 12.jpg | 1 | **3** | +200% |
| 13.jpg | 1 | **4** | +300% |
| 15.jpg | 1 | **2** | +100% |
| 18.jpg | 1 | **2** | +100% |
| 19.jpg | 1 | **2** | +100% |
| 9.jpg | 1 | **3** | +200% |

### 台词气泡过滤

检测到 mask 是近圆形 + 有多个内部洞（台词文字）+ 面积 < 10% 分镜 → 跳过。

### 跨分镜碎片合并

上下相邻分镜中，水平方向重叠 + 竖直方向相近的碎片视为同一人物，合并 mask。

---

## 🎨 上色方案

人物单独上色 vs 整页上色：

| 方式 | 效果 | 适用场景 |
|:---|:---|:---|
| **仅人物上色** | 人物彩色，其余黑白 | 风格化、强调角色 |
| **整页上色** | 全页彩色 | 整页重绘 |
| **混合合成** | 人物单独上色 + 整页上色背景 | 人物更鲜艳、背景自然过渡 |

MangaColorizator（PyTorch GAN, [networks/generator.zip](networks/generator.zip)）采用 clean-up 方式：把非前景填满白色 → 上色 → mask 混合回原图。

---

## 📦 项目结构

```
AI Cartoon Pro/
├── webui.py                  # 🖥️ Gradio Web UI（浏览器交互）
├── start_webui.bat           # 🚀 Windows 一键启动脚本（双击即用）
├── character_extract_colorize.py   # 🧠 核心管线（四重补全 + 上色）
├── character_colorizer.py    # 备选 OpenCV 版提取 + 上色工具
├── colorizator.py            # MangaColorizator GAN 封装
├── inference.py              # 原始 CLI 入口
├── Cartoon maskrcnn/        # 📚 Mask R-CNN 漫画分割模型
│   ├── mrcnn/                #   Mask R-CNN 核心代码
│   ├── train.py              #   训练脚本
│   └── cut and mask_test.py  #   推理脚本
├── denoising/                # 🔧 FFDNet 去噪（上色前调用）
├── networks/                 # 🧩 PyTorch Generator / Extractor
├── utils/                    # resize_pad 等辅助函数
├── docs/showcase/            # 🖼️ README 展示用示例图
└── .gitignore                # 排除 .pth / .zip / .h5 权重
```

---

## 🚀 快速开始

### 环境依赖

```bash
python >= 3.9
# CPU 模式（默认）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install torchvision gradio rembg opencv-python pillow matplotlib

# GPU 模式（可选）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### 下载模型权重

首次运行时 rembg 会自动下载 `u2net.onnx` (176MB) 和 `isnet-general-use.onnx` (179MB) 到 `~/.rembg/models/`。

MangaColorizator 权重需手动放置：

```bash
# MangaColorizator GAN 上色权重
# 从项目原始 release 获取 networks/generator.zip (~80MB)
# 从项目原始 release 获取 networks/extractor.pth (~60MB)

# FFDNet 去噪权重
# 从项目原始 release 获取 denoising/models/net_rgb.pth (~10MB)

# Mask R-CNN（可选，Keras 2.x 环境下）
# Cartoon maskrcnn/mask_rcnn_coco.h5
```

### 方式一：Web UI（推荐 ⭐ 可视化测试）

**Windows 用户 — 最简单，双击就行：**
```
👉 双击 start_webui.bat
👉 浏览器自动打开 http://localhost:7860
👉 上传任意黑白漫画页 → 点击 🚀 开始处理
👉 查看 Gallery 中 8–12 张端到端可视化结果
```

**或者命令行：**
```bash
python webui.py --port 7860
# 打开浏览器访问 http://localhost:7860
# 上传漫画 → 等约 30–90 秒（CPU）→ 查看 Gallery
# 关闭终端窗口即可停止
```

**Gallery 输出：**
```
① 原始漫画        ② 分镜检测          ③ 人物提取 + Mask
④-{N} 独立人物    ⑤ 整页 GAN 上色     ⑥-{N} 上色人物
⑦ 仅人物上色      ⑧ 最终合成（最鲜艳）
```

### 方式二：CLI 批量处理

```bash
# 处理单张
python character_extract_colorize.py -i images/test/18.jpg -o output

# 批量 + 整页上色
python character_extract_colorize.py -i images/test -o output -wp

# 只提取不上色
python character_extract_colorize.py -i images/test -o output -nd

# GPU 加速
python character_extract_colorize.py -i images/test -o output -g
```

### 方式三：Python API

```python
from character_extract_colorize import (
    PanelDetector, CharacterExtractor,
    MangaColorizerWrapper, process_image
)

# 一键处理
process_image("18.jpg", "output", do_colorize=True, device="cpu")

# 分步精细控制
detector   = PanelDetector()
extractor  = CharacterExtractor(primary_model="isnet-general-use",
                                 secondary_model="u2net", do_gan_refine=True)
colorizer  = MangaColorizerWrapper(device="cpu")

panels  = detector.detect(image_bgr)
chars   = extractor.extract_from_panels(image_bgr, panels)
results = colorizer.colorize(...)
```

### 方式四：Hugging Face Spaces（永久免费在线）

**一键部署**：

```bash
# 1. 安装 HF CLI + 登录
pip install huggingface_hub
huggingface-cli login        # 从 https://huggingface.co/settings/tokens 复制 token

# 2. 把 generator.zip 权重上传到 HF Hub (一次性)
huggingface-cli upload johnsonman/AI-Comics-Pro-weights \
    networks/generator.zip \
    --repo-type model

# 3. 创建 HF Space (从当前仓库创建)
huggingface-cli create-repo AI-Comics-Pro --repo-type space --space-sdk gradio
huggingface-cli push AI-Comics-Pro \
    --repo-type space \
    --branch main
# 打开 https://huggingface.co/spaces/johnsonman/AI-Comics-Pro 即可使用!
```

**或手动**：
1. 访问 https://huggingface.co/spaces/new
2. Space SDK 选 **Gradio**
3. 点击 **File → Add Git → Add external Git**，填入本仓库 URL
4. 硬选中 **T4 (free)** 或 CPU-basic
5. 部署完成即可在线测试

**文件说明**：
- `spaces/app.py` — HF Spaces 入口（自动下载权重）
- `spaces/requirements.txt` — PyTorch / rembg / Gradio 依赖
- `spaces/spaces.yml` — 硬件配置

### 方式五：Google Colab（零配置）

最最简单 — 点击下面的 Colab badge：

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/johnsonman/AI-Comics-Pro/blob/main/colab_quickstart.ipynb)

打开后：**Runtime → Run All** → 等最后一个 cell 输出 `Running on public URL: https://xxxx.gradio.live` → 点击那个 gradio.live 链接就能测试！

> 💡 建议先启用 GPU：**Runtime → Change runtime type → Hardware accelerator → T4 GPU**

---

## 🖼️ 更多结果

### Case #1 — 12.jpg（4 个人物，3 个分镜）

从左到右：原图 → 独立抠出的 4 个人物（透明 PNG）→ 单独上色 → 最终合成。

| 原图 | 人物 #1 | 人物 #2 | 人物 #3 | 人物 #4 |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/showcase/12_input.jpg" width="150"> | <img src="docs/showcase/12_char00_raw.png" width="90"> | <img src="docs/showcase/12_char01_raw.png" width="90"> | <img src="docs/showcase/12_char02_raw.png" width="90"> | <img src="docs/showcase/12_char03_raw.png" width="90"> |
| | <img src="docs/showcase/12_char00_colored.png" width="90"> | <img src="docs/showcase/12_char01_colored.png" width="90"> | <img src="docs/showcase/12_char02_colored.png" width="90"> | <img src="docs/showcase/12_char03_colored.png" width="90"> |

**合成对比**：
- <img src="docs/showcase/12_whole_page_colored.jpg" width="150"> 整页上色
- <img src="docs/showcase/12_chars_only_colored.jpg" width="150"> 仅人物上色
- <img src="docs/showcase/12_final_composite.jpg" width="150"> 最终合成（推荐）

### Case #2 — 10.jpg（2 个人物）

| 原图 | 最终合成 |
|:---:|:---:|
| <img src="docs/showcase/10_input.jpg" width="180"> | <img src="docs/showcase/10_final_composite.jpg" width="180"> |
| 独立人物 #1 | <img src="docs/showcase/10_char00_raw.png" width="90"> → <img src="docs/showcase/10_char00_colored.png" width="90"> |

---

## 📚 技术栈

| 组件 | 实现 | 作用 |
|:---|:---|:---|
| **重抠图** | rembg (ISNet-General + U2-Net) | 漫画前景精准分割 |
| **GAN 上色** | MangaColorizator (PyTorch UNet) | 黑白线稿 → 彩色漫画 |
| **去噪** | FFDNet | 上色前去除网格噪声 |
| **分镜检测** | OpenCV RETR_TREE 轮廓 | 黑色边框包围盒层级解析 |
| **连通域** | OpenCV connectedComponents | 拆分多人物 / 过滤气泡 |
| **跨分镜合并** | 竖直方向邻接检测 | 合并被分镜切断的同一人物 |
| **Web UI** | Gradio Blocks | 浏览器交互可视化 |

---

## 📖 参考

- [MangaColorizator: manga coloring from line art](https://github.com/SerialLainss/MangaColorizer)
- [rembg: remove image backgrounds with U2-Net](https://github.com/danielgatis/rembg)
- [Mask R-CNN for object detection](https://github.com/matterport/Mask_RCNN)
- [FFDNet: Toward a fast and flexible solution for CNN-based image denoising](https://github.com/cszn/FFDNet)

---

## 📄 License

MIT — 可自由用于研究、教育和商业用途。

---

## 🙏 Credits

- [MangaColorizator](https://github.com/SerialLainss/MangaColorizer) — 上色 GAN 权重与框架
- [rembg](https://github.com/danielgatis/rembg) — ISNet / U2-Net 抠图模型
- [Mask R-CNN for Shapes](https://github.com/matterport/Mask_RCNN) — 分镜分割基线
- [Gradio](https://gradio.app/) — Web UI 框架
