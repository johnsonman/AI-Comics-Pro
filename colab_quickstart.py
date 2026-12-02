# -*- coding: utf-8 -*-
"""
AI Comics Pro — Google Colab 一键启动
=====================================
1. 打开 Colab: https://colab.research.google.com/
2. 新建 Notebook → 把这个文件内容粘贴进去 (或直接上传)
3. 点 Runtime → Run All
4. 最后会显示一个 public URL (gradio.live)，点击即可用
"""

# ============================================================
#  Cell 1: 安装依赖 (运行一次即可, Colab 会缓存)
# ============================================================
# !pip install -q gradio torch torchvision opencv-python Pillow rembg huggingface_hub onnxruntime

# ============================================================
#  Cell 2: 克隆仓库 + 下载权重
# ============================================================
# import os, sys, subprocess
# os.chdir("/content")
# if not os.path.isdir("AI-Comics-Pro"):
#     subprocess.run(["git", "clone", "--depth", "1",
#                     "https://github.com/johnsonman/AI-Comics-Pro.git"], check=True)
# os.chdir("AI-Comics-Pro")

# # 下载 generator.zip (123 MB)
# gen_path = "networks/generator.zip"
# if not os.path.exists(gen_path) or os.path.getsize(gen_path) < 50*1024*1024:
#     import urllib.request
#     urls = [
#         "https://huggingface.co/johnsonman/AI-Comics-Pro-weights/resolve/main/generator.zip",
#     ]
#     for url in urls:
#         try:
#             print(f"下载中: {url[:60]}...")
#             urllib.request.urlretrieve(url, gen_path)
#             print(f"✅ {os.path.getsize(gen_path)//(1024*1024)} MB")
#             break
#         except Exception as e:
#             print(f"失败: {e}")

# ============================================================
#  Cell 3: 启动 Gradio (生成公网链接)
# ============================================================
# !python webui.py --share --port 7860
# (最后几行输出会包含 Running on public URL: https://xxxx.gradio.live)
