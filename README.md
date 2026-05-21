# Video Embedding Explorer

A fully client‑side, privacy‑preserving tool for interactive visualisation of video embeddings.  
Extracts frames, computes embeddings with a pre‑trained model via TensorFlow.js, projects them to 2D with UMAP, and displays an interactive scatter plot synchronised with a video player.  
**No data leaves your device.**

[![React](https://img.shields.io/badge/React-18.2-blue)](https://reactjs.org/)
[![TensorFlow.js](https://img.shields.io/badge/TensorFlow.js-4.15-orange)](https://www.tensorflow.org/js)

## ✨ Features

- 🎥 Upload any video (MP4, AVI, MOV) – all processing stays in your browser.
- 🧠 Compute embeddings using ResNet‑50 (TensorFlow.js).
- 📉 Reduce dimensionality to 2D with UMAP (client‑side via `umap-js`).
- 🎨 Visualise points coloured by k‑means clusters, click to seek the video.
- ⚙️ Adjustable parameters: frame step, max frames, UMAP neighbours, minDist, spread.
- 📦 Precomputed mode: load embeddings from a JSON file.

## 📦 Installation & Running

### Prerequisites

- [Node.js](https://nodejs.org/) (v16 or later)
- npm (comes with Node.js)

### Clone & Install

```bash
git clone https://github.com/yourusername/video-embedding-explorer.git
cd video-embedding-explorer
npm install