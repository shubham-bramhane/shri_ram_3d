# Shri Ram 3D — Divya Darshan

> 30,000-particle 3D relief portrait with Surya-Chakra halo rendered natively in 2K Python.

![Python](https://img.shields.io/badge/Python-3.15-3776AB?style=flat-square&logo=python&logoColor=white)
![Pygame-CE](https://img.shields.io/badge/Pygame--CE-2.5.8-00D4FF?style=flat-square)
[![Instagram](https://img.shields.io/badge/Instagram-%40shubham__bramhane16-E4405F?style=flat-square&logo=instagram&logoColor=white)](https://www.instagram.com/shubham_bramhane16/)

---

## Highlights

- **30,000-Particle 3D Relief Cloud** sculpted from [`shri_ram_source.png`](shri_ram_source.png) with depth parallax
- **Rotating Surya-Chakra Sacred Halo** & radiant golden aura particles
- **3 Color Themes**: `Ayodhya Gold`, `Divya Neel`, and `Surya Tej`
- **1080p / 2K / 4K Studio**: Live code studio preview & `60 FPS` H.264 exporter

---

## Tech Stack

- **Language:** Python 3.15
- **Graphics & Math:** `pygame-ce`, `numpy`, `Pillow`
- **Video Export *(optional)*:** `imageio-ffmpeg` (FFmpeg H.264)

## Quick Start

```bash
git clone https://github.com/shubham-bramhane/shri_ram_3d.git
cd shri_ram_3d
pip install -r requirements.txt
```

### Run Live Preview

```bash
python shri_ram_3d.py
# Or launch the 2K studio preview
python reel_export.py
```

### Export Video *(Optional)*

```bash
python reel_export.py --res 2k --export shri_ram_3d_2k.mp4
```

---

## Keyboard Controls

| Key | Action |
| :--- | :--- |
| `1`–`4` | Jump across Darshan sequence beats |
| `C` | Cycle between the 3 color themes |
| `Space` | Pause / Resume animation |
| `R` | Restart from the beginning |
| `Esc` / `Q` | Quit window |

## Project Files

| File | Description |
| :--- | :--- |
| [`shri_ram_3d.py`](shri_ram_3d.py) | Core 30,000-particle 3D relief & Surya-Chakra engine |
| [`reel_export.py`](reel_export.py) | 1080p / 2K / 4K @ `60 FPS` studio preview & MP4 exporter |
| [`shri_ram_source.png`](shri_ram_source.png) | Reference artwork for 3D relief particle extraction |
| [`requirements.txt`](requirements.txt) | Python dependencies (`pygame-ce`, `numpy`, `Pillow`, `imageio-ffmpeg`) |

---

## Connect

Built by **Shubham Bramhane** — follow **[@shubham_bramhane16](https://www.instagram.com/shubham_bramhane16/)** on Instagram for more Python creative coding & 3D particle reels.
