# Face Recognition — SCRFD + EdgeFace

Real-time face recognition in the browser via a Gradio webcam stream.  
**Detection:** SCRFD-10G · **Embedding:** EdgeFace-Base · **UI:** Gradio

---

## What it does

| Tab | Purpose |
|-----|---------|
| **Recognition** | Continuous webcam feed — shows everyone seen in the last 30 s as a gallery |
| **Identification** | One-shot identify: shows who is in front of the camera right now with a confidence score |
| **Register New Face** | Add a new person via webcam (6 angles) or a single uploaded photo |

---

## Requirements

- Python **3.9 – 3.12**
- A webcam
- CUDA is optional — the app runs on CPU by default (slow but works)

---

## Setup from scratch

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **GPU (optional):** If you have a CUDA GPU, replace the `torch` line above with the matching CUDA wheel from https://pytorch.org/get-started/locally/ before running pip install.

### 4. Place the SCRFD model

The `scrfd_10g_bnkps.onnx` file is included in this repo.  
It must be in the **same folder as `app.py`** — if it is already there, skip this step.

If you need to download it manually:
- Source: [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/detection/scrfd)
- Direct link: `https://drive.google.com/file/d/1Dg6EUDB6PXME6LFOMJ9bshzO7OUAI4k` (scrfd_10g_bnkps.onnx)
- Place it at the root of the project next to `app.py`

### 5. EdgeFace backbone — downloads automatically

On the **first run** PyTorch Hub will download the EdgeFace-Base weights (~170 MB) from GitHub and cache them in `~/.cache/torch/hub/`.  
You do **not** need to do anything — just let it finish on first launch.

### 6. Prototype files — auto-created when you register

`prototypes.pt`, `id_to_name.pt`, and `pose_db.pt` store the face embeddings of everyone you register.  
**These files do not exist on a fresh clone — that is normal.**  
The app starts fine with no registered faces and creates these files automatically the first time you register someone.

---

## Run the app

```bash
python app.py
```

Then open the URL shown in the terminal (usually `http://127.0.0.1:7860`).

---

## Register your first face

1. Go to the **Register New Face** tab.
2. Type your name in the **Name** box.
3. Click **Start**.
4. Follow the on-screen arrows — the app captures 6 angles (Front, Left, Right, Up, Up-Left, Up-Right).
5. Hold each pose until the dot turns green and the app beeps.
6. After all 6 angles are captured it builds your profile automatically (~10 s).
7. Switch to the **Recognition** or **Identification** tab — you should now be recognised.

**Alternatively**, use **Upload Photo** to register from a passport-style photo (single clear face, well-lit, one person only).

---

## Re-registering / updating someone

Tick the **Overwrite** checkbox before clicking Start.  
This clears the old saved images and re-runs the full capture flow.

---

## File structure after setup

```
project/
├── app.py                  # main application
├── requirements.txt
├── scrfd_10g_bnkps.onnx    # face detector (included in repo)
├── prototypes.pt           # created after first registration
├── id_to_name.pt           # created after first registration
├── pose_db.pt              # created after first registration
└── registered_faces/       # face crops saved per person
    └── Your_Name/
        ├── Your_Name_Front_20260101_120000.jpg
        └── ...
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: scrfd_10g_bnkps.onnx` | Place the ONNX file in the same directory as `app.py` |
| First launch is slow / hangs | EdgeFace weights are downloading (~170 MB) — wait for it |
| Webcam not detected | Grant browser camera permission when Gradio opens |
| Always shows "Unknown" | Similarity threshold is 0.50 — re-register with better lighting / closer to camera |
| Low confidence warning (orange box) | Face is at an angle not seen during registration — register more angles or re-register |
| App crashes on start — `torch.load` error | Delete any corrupt `.pt` files and restart; the app will start fresh |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `torch` / `torchvision` | Backbone inference |
| `insightface` | SCRFD detector + face alignment |
| `onnxruntime` | Runs the SCRFD ONNX model |
| `opencv-python` | Frame processing & drawing |
| `gradio` | Web UI / webcam streaming |
| `numpy` | Numerical ops |
