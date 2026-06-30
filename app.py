import time, os, subprocess, platform, re, math, threading
from collections import deque, Counter

import cv2
import numpy as np
import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
import insightface
from insightface.utils import face_align

# ============================================================
# CONFIG
# ============================================================
SCRFD_ONNX      = "scrfd_10g_bnkps.onnx"   # place in project root
PROTOTYPES_PATH = "prototypes.pt"
ID2NAME_PATH    = "id_to_name.pt"
POSE_DB_PATH    = "pose_db.pt"
REG_SAVE_DIR    = "registered_faces"

DET_INPUT        = (320, 320)
FRAME_DOWNSCALE  = 0.75

SIM_THRESH       = 0.50
MARGIN_THRESH    = 0.0
MAX_FACES_PER_FRAME = 6

RECOG_EVERY_N    = 2
TRACK_MAX_AGE_S  = 1.0
IOU_MATCH_THRESH = 0.35

WINDOW_S               = 30.0
MAX_GALLERY            = 6
THUMB_SIZE             = (200, 200)
LABEL_READD_COOLDOWN_S = 30.0

BEEP_ON_NEW     = True
BEEP_COOLDOWN_S = 2.0

REG_MIN_DET  = 0.35
REG_MIN_FACE = 50

IDENT_STABLE_FRAMES = 5
IDENT_WARN_SIM      = 0.75

REG_ANGLES = [
    {"name":"Front",    "html_icon":"&#128528;",
     "yaw_range":(-0.25, 0.25),  "pitch_range":(-0.25, 0.25)},
    {"name":"Left",     "html_icon":"&#128072;",
     "yaw_range":(-1.00,-0.35),  "pitch_range":(-0.30, 0.30)},
    {"name":"Right",    "html_icon":"&#128073;",
     "yaw_range":( 0.35, 1.00),  "pitch_range":(-0.30, 0.30)},
    {"name":"Up",       "html_icon":"&#128070;",
     "yaw_range":(-0.30, 0.30),  "pitch_range":(-1.00,-0.35)},
    {"name":"Up-Left",  "html_icon":"&#8598;&#65039;",
     "yaw_range":(-1.00,-0.25),  "pitch_range":(-1.00,-0.25)},
    {"name":"Up-Right", "html_icon":"&#8599;&#65039;",
     "yaw_range":( 0.25, 1.00),  "pitch_range":(-1.00,-0.25)},
]
N_ANGLES = len(REG_ANGLES)

# ============================================================
# Utils
# ============================================================
def safe_name(s):
    s = s.strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-zA-Z0-9_\-]", "", s)
    return s[:80] if s else "person"

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def beep():
    try:
        if platform.system().lower().startswith("win"):
            import winsound; winsound.Beep(1000, 120); return
    except: pass
    for sound in ["/usr/share/sounds/freedesktop/stereo/complete.oga",
                  "/usr/share/sounds/freedesktop/stereo/message.oga"]:
        if os.path.exists(sound):
            try:
                subprocess.Popen(["paplay", sound],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except: pass
    print("\a", end="")

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    return inter / (max(0, ax2 - ax1) * max(0, ay2 - ay1) +
                    max(0, bx2 - bx1) * max(0, by2 - by1) - inter + 1e-9)

# ============================================================
# Load Models
# ============================================================
device = torch.device("cpu")

backbone = torch.hub.load(
    "otroshi/edgeface", "edgeface_base", source="github", pretrained=True
).to(device).eval()

edgeface_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

detector = insightface.model_zoo.get_model(SCRFD_ONNX)
detector.prepare(ctx_id=-1, input_size=DET_INPUT, det_thresh=0.35)

if os.path.exists(PROTOTYPES_PATH) and os.path.exists(ID2NAME_PATH):
    base_prototypes = torch.load(PROTOTYPES_PATH, map_location="cpu")
    base_id_to_name = torch.load(ID2NAME_PATH)
    base_prototypes = F.normalize(base_prototypes, dim=1)
else:
    print("[INFO] No prototypes found — starting fresh. Register faces via the app.")
    base_prototypes = torch.zeros((0, 512))
    base_id_to_name = {}

def id_to_name_func(pid):
    if isinstance(base_id_to_name, dict): return base_id_to_name.get(pid, f"id_{pid}")
    return base_id_to_name[pid]

def find_existing_id(name):
    name = (name or "").strip()
    if not name: return None
    if isinstance(base_id_to_name, dict):
        for k, v in base_id_to_name.items():
            if v == name: return int(k)
        return None
    return int(base_id_to_name.index(name)) if name in base_id_to_name else None

def save_reg_image(person_name, angle_name, face_bgr):
    ensure_dir(REG_SAVE_DIR)
    d = os.path.join(REG_SAVE_DIR, safe_name(person_name)); ensure_dir(d)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out = os.path.join(d, f"{safe_name(person_name)}_{angle_name}_{ts}.jpg")
    cv2.imwrite(out, face_bgr)
    print(f"[REG] saved {out}")
    return out

def clear_saved_images(person_name):
    d = os.path.join(REG_SAVE_DIR, safe_name(person_name))
    if not os.path.exists(d): return
    for f in os.listdir(d):
        if f.endswith(".jpg"): os.remove(os.path.join(d, f))

# ============================================================
# Pose helpers
# ============================================================
def pose_from_5pt(kps5):
    (le_x, le_y), (re_x, re_y), (n_x, n_y), (lm_x, lm_y), (rm_x, rm_y) = kps5
    eye_mid_x  = (le_x + re_x) / 2.0
    eye_span   = abs(re_x - le_x) + 1e-6
    yaw        = float(np.clip((n_x - eye_mid_x) / (eye_span / 2.0), -1.0, 1.0))
    eye_mid_y  = (le_y + re_y) / 2.0
    mouth_mid_y= (lm_y + rm_y) / 2.0
    eye_to_mouth = (mouth_mid_y - eye_mid_y) + 1e-6
    mid_y      = (eye_mid_y + mouth_mid_y) / 2.0
    pitch      = float(np.clip((n_y - mid_y) / (eye_to_mouth / 2.0), -1.5, 1.5))
    roll       = math.degrees(math.atan2(re_y - le_y, re_x - le_x + 1e-9))
    return yaw, pitch, roll

def angle_matches(yaw, pitch, angle_cfg):
    y0, y1 = angle_cfg["yaw_range"]; p0, p1 = angle_cfg["pitch_range"]
    return (y0 <= yaw <= y1) and (p0 <= pitch <= p1)

def bucket_from_yaw_pitch(yaw, pitch):
    if abs(yaw) < 0.25 and abs(pitch) < 0.25: return "front"
    if yaw  < -0.35: return "left"
    if yaw  >  0.35: return "right"
    if pitch < -0.35: return "up"
    if pitch >  0.35: return "down"
    return "front"

# ============================================================
# Alignment + Embedding
# ============================================================
def aligned_112_from_kps(frame_bgr, kps5):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    aligned_rgb = face_align.norm_crop(rgb, kps5, image_size=112)
    return cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)

def embed_aligned_bgr112(face_bgr112):
    face_rgb = cv2.cvtColor(face_bgr112, cv2.COLOR_BGR2RGB)
    x = edgeface_transform(face_rgb).unsqueeze(0)
    with torch.no_grad():
        z = backbone(x.to(device)).cpu()
        z = F.normalize(z, dim=1).squeeze(0)
    return z

# ============================================================
# Pose DB
# ============================================================
def load_pose_db():
    if os.path.exists(POSE_DB_PATH):
        db = torch.load(POSE_DB_PATH, map_location="cpu")
        if isinstance(db, dict): return db
    return {}

def save_pose_db(db): torch.save(db, POSE_DB_PATH)
pose_db = load_pose_db()

def best_match(z, yaw, pitch):
    bucket = bucket_from_yaw_pitch(yaw, pitch)
    best_sim, second, best_name = -1e9, -1e9, "Unknown"
    if base_prototypes.shape[0] > 0:
        sims_base = base_prototypes @ z
        top2 = torch.topk(sims_base, k=min(2, sims_base.numel()))
        best_sim  = float(top2.values[0].item())
        second    = float(top2.values[1].item()) if top2.values.numel() > 1 else -1e9
        best_name = id_to_name_func(int(top2.indices[0].item()))
    for name, buckets in pose_db.items():
        if not buckets: continue
        if bucket in buckets:    sim = float((buckets[bucket] @ z).item())
        elif "front" in buckets: sim = float((buckets["front"] @ z).item())
        else:                    sim = max(float((p @ z).item()) for p in buckets.values())
        if sim > best_sim: second, best_sim, best_name = best_sim, sim, name
        else:              second = max(second, sim)
    margin = best_sim - second
    known  = (best_sim >= SIM_THRESH) and (margin >= MARGIN_THRESH)
    return (best_name if known else "Unknown"), best_sim, margin, known

# ============================================================
# Build prototypes (background thread — webcam registration)
# ============================================================
def build_prototypes_from_saved_images(person_name):
    global base_prototypes, base_id_to_name
    person_dir = os.path.join(REG_SAVE_DIR, safe_name(person_name))
    if not os.path.exists(person_dir):
        return f"No saved images for '{person_name}'"
    img_paths = [os.path.join(person_dir, f)
                 for f in os.listdir(person_dir) if f.endswith(".jpg")]
    if not img_paths: return f"No .jpg in {person_dir}"
    all_embs = []; bucket_embs = {}
    for path in img_paths:
        bgr = cv2.imread(path)
        if bgr is None: continue
        bgr112 = cv2.resize(bgr, (112, 112), interpolation=cv2.INTER_AREA)
        z = embed_aligned_bgr112(bgr112); all_embs.append(z)
        fname  = os.path.basename(path).lower(); bucket = "front"
        for ang_name, bkt in {"front":"front","left":"left","right":"right",
                               "up-left":"left","up-right":"right","up":"up"}.items():
            if ang_name in fname: bucket = bkt; break
        bucket_embs.setdefault(bucket, []).append(z)
    if not all_embs: return "Could not embed any image."
    P = F.normalize(torch.stack(all_embs).mean(0), dim=0)
    new_buckets = {b: F.normalize(torch.stack(e).mean(0), dim=0)
                   for b, e in bucket_embs.items() if e}
    pose_db[person_name] = new_buckets; save_pose_db(pose_db)
    existing = find_existing_id(person_name)
    if existing is not None:
        base_prototypes[existing] = P; msg = f"Updated '{person_name}' (id={existing})."
    else:
        if isinstance(base_id_to_name, dict):
            new_id = int(max(base_id_to_name.keys()) + 1) if base_id_to_name else 0
            base_id_to_name[new_id] = person_name
        else:
            base_id_to_name.append(person_name); new_id = len(base_id_to_name) - 1
        base_prototypes = torch.cat([base_prototypes, P.unsqueeze(0)], dim=0)
        msg = f"Added '{person_name}' (id={new_id})."
    base_prototypes = F.normalize(base_prototypes, dim=1)
    torch.save(base_prototypes.cpu(), PROTOTYPES_PATH)
    torch.save(base_id_to_name, ID2NAME_PATH)
    return msg + f" ({len(all_embs)} images)"

# ============================================================
# Photo-based Registration (passport photo upload)
# ============================================================
PHOTO_MIN_DET_CONF  = 0.50
PHOTO_MIN_FACE_PX   = 60
PHOTO_MIN_SHARPNESS = 80.0

def _sharpness(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def validate_and_register_from_photo(name, img_arr):
    global base_prototypes, base_id_to_name

    name = (name or "").strip()
    if not name:
        return "Please enter a name before uploading a photo.", None

    if img_arr is None:
        return "No image uploaded. Please select a photo.", None

    img_bgr = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)

    bboxes, kpss = detector.detect(img_bgr, DET_INPUT)
    if bboxes is None or len(bboxes) == 0:
        return (
            "No face detected in the photo.\n"
            "Please upload a clear, well-lit passport-size photo "
            "where your face is clearly visible."
        ), None

    scores = [float(b[4]) if b.shape[0] > 4 else 1.0 for b in bboxes]
    best_i = int(np.argmax(scores))
    det_conf = float(scores[best_i])

    if det_conf < PHOTO_MIN_DET_CONF:
        return (
            f"Face detection confidence too low ({det_conf:.2f}, need >= {PHOTO_MIN_DET_CONF}).\n"
            "Please use a clearer, better-lit photo with a neutral background."
        ), None

    if len(bboxes) > 1:
        return (
            f"{len(bboxes)} faces detected in the photo.\n"
            "Please upload a photo with only one person visible."
        ), None

    bbox = bboxes[best_i]
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    face_w, face_h = x2 - x1, y2 - y1
    if min(face_w, face_h) < PHOTO_MIN_FACE_PX:
        return (
            f"Face is too small in the photo ({face_w}x{face_h} px, need >= {PHOTO_MIN_FACE_PX} px).\n"
            "Please upload a closer or higher-resolution photo."
        ), None

    face_crop_raw = img_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    sharpness = _sharpness(face_crop_raw)
    if sharpness < PHOTO_MIN_SHARPNESS:
        return (
            f"Photo is too blurry (sharpness score: {sharpness:.1f}, need >= {PHOTO_MIN_SHARPNESS}).\n"
            "Please upload a sharper, in-focus photo."
        ), None

    kps = kpss[best_i] if kpss is not None else None
    if kps is not None and len(kps) == 5:
        face112 = aligned_112_from_kps(img_bgr, kps)
    else:
        face112 = cv2.resize(face_crop_raw, (112, 112), interpolation=cv2.INTER_AREA)

    z = embed_aligned_bgr112(face112)

    ensure_dir(REG_SAVE_DIR)
    person_dir = os.path.join(REG_SAVE_DIR, safe_name(name)); ensure_dir(person_dir)
    ts = time.strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(os.path.join(person_dir, f"{safe_name(name)}_Front_photo_{ts}.jpg"), face112)

    P = F.normalize(z.unsqueeze(0), dim=1).squeeze(0)

    existing = find_existing_id(name)
    if existing is not None:
        base_prototypes[existing] = P
        msg = f"Updated '{name}' (id={existing}) from photo."
    else:
        if isinstance(base_id_to_name, dict):
            new_id = int(max(base_id_to_name.keys()) + 1) if base_id_to_name else 0
            base_id_to_name[new_id] = name
        else:
            base_id_to_name.append(name)
            new_id = len(base_id_to_name) - 1
        base_prototypes = torch.cat([base_prototypes, P.unsqueeze(0)], dim=0)
        msg = f"Registered '{name}' as new person (id={new_id}) from photo."

    base_prototypes_norm = F.normalize(base_prototypes, dim=1)
    base_prototypes[:] = base_prototypes_norm
    torch.save(base_prototypes.cpu(), PROTOTYPES_PATH)
    torch.save(base_id_to_name, ID2NAME_PATH)

    pose_db[name] = {"front": P}
    save_pose_db(pose_db)

    preview_rgb = cv2.cvtColor(face112, cv2.COLOR_BGR2RGB)
    return (
        f"[OK] {msg}\n"
        f"   Detection confidence : {det_conf:.3f}\n"
        f"   Sharpness score      : {sharpness:.1f}\n"
        f"   Face size            : {face_w}x{face_h} px\n"
        f"They can now be recognised from the webcam."
    ), preview_rgb

# ============================================================
# Drawing helpers
# ============================================================
def make_thumb_labeled(face_bgr, label, sim, known):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(face_rgb, THUMB_SIZE, interpolation=cv2.INTER_AREA)
    h, w = img.shape[:2]; y0 = h - 46
    ov = img.copy(); cv2.rectangle(ov, (0, y0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.65, img, 0.35, 0, img)
    bar_color = (80, 220, 120) if known else (220, 80, 80)
    cv2.line(img, (0, y0), (w, y0), bar_color, 2)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, label,           (6, y0 + 18), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"cos {sim:.3f}", (6, y0 + 38), font, 0.45, bar_color,      1, cv2.LINE_AA)
    return img

COLOR_KNOWN   = (34, 197, 94)
COLOR_WARN    = (255, 165, 0)
COLOR_UNKNOWN = (239, 68, 68)
COLOR_BOX_BG  = (30, 58, 138)
FONT = cv2.FONT_HERSHEY_DUPLEX; FONT_SCALE = 0.55; FONT_THICK = 1

def _draw_label_box(img_bgr, x1, y1, x2, y2, label, sim, known, warn=False):
    if known and not warn: color = COLOR_KNOWN
    elif known and warn:   color = COLOR_WARN
    else:                  color = COLOR_UNKNOWN
    cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)
    top_line = label
    bot_line = (f"cos={sim:.2f}  Face camera properly"
                if warn and known else f"cos={sim:.4f}")
    (tw1, th1), bl1 = cv2.getTextSize(top_line, FONT, FONT_SCALE, FONT_THICK)
    (tw2, th2), _   = cv2.getTextSize(bot_line, FONT, 0.42, FONT_THICK)
    pad_x, pad_y = 6, 4
    box_w = max(tw1, tw2) + pad_x * 2; box_h = th1 + th2 + pad_y * 3 + bl1
    ly1 = max(0, y1 - box_h - 2); ly2 = ly1 + box_h
    lx1 = max(0, x1);              lx2 = min(img_bgr.shape[1], lx1 + box_w)
    cv2.rectangle(img_bgr, (lx1, ly1), (lx2, ly2), COLOR_BOX_BG, -1)
    cv2.rectangle(img_bgr, (lx1, ly1), (lx2, ly2), color, 1)
    cv2.putText(img_bgr, top_line, (lx1 + pad_x, ly1 + pad_y + th1),
                FONT, FONT_SCALE, (255, 255, 255), FONT_THICK, cv2.LINE_AA)
    cv2.putText(img_bgr, bot_line, (lx1 + pad_x, ly1 + pad_y * 2 + th1 + th2),
                FONT, 0.42, (255, 200, 100) if warn else (147, 197, 253),
                FONT_THICK, cv2.LINE_AA)

# ============================================================
# Frame prep + detection
# ============================================================
def prep_frame(frame_rgb):
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if FRAME_DOWNSCALE != 1.0:
        H, W = frame_bgr.shape[:2]
        frame_bgr = cv2.resize(frame_bgr,
            (max(1, int(W * FRAME_DOWNSCALE)), max(1, int(H * FRAME_DOWNSCALE))),
            interpolation=cv2.INTER_AREA)
    return frame_bgr

def detect_faces(frame_bgr):
    bboxes, kpss = detector.detect(frame_bgr, DET_INPUT)
    if bboxes is None or len(bboxes) == 0: return []
    if kpss is None or len(kpss) != len(bboxes): kpss = [None] * len(bboxes)
    areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
    order = np.argsort(-areas)
    out = []
    for idx in order[:MAX_FACES_PER_FRAME]:
        b = bboxes[idx]; score = float(b[4]) if b.shape[0] > 4 else 1.0
        out.append((b[:4].astype(float), score, kpss[idx]))
    return out

# ============================================================
# Tracking
# ============================================================
def update_tracks(tracks, dets, now):
    to_del = [tid for tid, t in tracks.items()
              if isinstance(tid, int) and (now - t["last_seen"]) > TRACK_MAX_AGE_S]
    for tid in to_del: del tracks[tid]
    assignments, used_tracks, used_dets = [], set(), set()
    track_ids = [tid for tid in tracks if isinstance(tid, int)]
    for di, (bbox, score, kps) in enumerate(dets):
        best_tid, best_iou = None, 0.0
        for tid in track_ids:
            if tid in used_tracks: continue
            iou = iou_xyxy(tracks[tid]["bbox"], bbox)
            if iou > best_iou: best_iou, best_tid = iou, tid
        if best_tid is not None and best_iou >= IOU_MATCH_THRESH:
            used_tracks.add(best_tid); used_dets.add(di)
            tracks[best_tid].update(bbox=bbox, last_seen=now, score=score, kps=kps)
            assignments.append((best_tid, (bbox, score, kps)))
    for di, det in enumerate(dets):
        if di in used_dets: continue
        tid = tracks["__next_id__"]; tracks["__next_id__"] += 1
        bbox, score, kps = det
        tracks[tid] = {"bbox": bbox, "score": score, "kps": kps,
                       "last_seen": now, "cached": None,
                       "last_emb_frame": -1, "unknown_streak": 0}
        assignments.append((tid, det))
    return assignments

# ============================================================
# Identification stream
# ============================================================
_ident_buf = {"sim": [], "lbl": [], "known": []}

def detection_stream(frame_rgb):
    frame_bgr = prep_frame(frame_rgb)
    dets      = detect_faces(frame_bgr)
    annotated = frame_bgr.copy()

    if not dets:
        _ident_buf["sim"].clear()
        _ident_buf["lbl"].clear()
        _ident_buf["known"].clear()
        return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), []

    scores       = [s for (_, s, _) in dets]
    best_det_idx = int(np.argmax(scores))

    for i, (bbox, score, kps) in enumerate(dets):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        is_best = (i == best_det_idx)
        col = (0, 210, 255) if is_best else (120, 120, 120)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 3 if is_best else 1)
        cv2.putText(annotated, f"det {score:.2f}", (x1, max(0, y1 - 8)),
                    FONT, 0.45, col, 1, cv2.LINE_AA)

    bbox_b, score_b, kps_b = dets[best_det_idx]
    x1, y1, x2, y2 = [int(v) for v in bbox_b]
    thumbs = []

    if kps_b is not None and len(kps_b) == 5 and score_b >= 0.35:
        face112 = aligned_112_from_kps(frame_bgr, kps_b)
        z = embed_aligned_bgr112(face112)
        yaw, pitch, _ = pose_from_5pt(kps_b)
        label, sim, _, known = best_match(z, yaw, pitch)

        _ident_buf["sim"].append(sim)
        _ident_buf["lbl"].append(label)
        _ident_buf["known"].append(known)
        _ident_buf["sim"]   = _ident_buf["sim"][-IDENT_STABLE_FRAMES:]
        _ident_buf["lbl"]   = _ident_buf["lbl"][-IDENT_STABLE_FRAMES:]
        _ident_buf["known"] = _ident_buf["known"][-IDENT_STABLE_FRAMES:]

        if len(_ident_buf["sim"]) >= IDENT_STABLE_FRAMES:
            avg_sim     = float(np.mean(_ident_buf["sim"]))
            final_label = Counter(_ident_buf["lbl"]).most_common(1)[0][0]
            final_known = sum(_ident_buf["known"]) > IDENT_STABLE_FRAMES // 2
            warn        = final_known and (avg_sim < IDENT_WARN_SIM)
            _draw_label_box(annotated, x1, y1, x2, y2,
                            final_label, avg_sim, final_known, warn=warn)
            thumbs.append((make_thumb_labeled(face112, final_label, avg_sim, final_known), ""))
        else:
            n = len(_ident_buf["sim"])
            cv2.putText(annotated, f"Scanning {n}/{IDENT_STABLE_FRAMES}...",
                        (x1, max(0, y1 - 28)), FONT, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), thumbs

# ============================================================
# Recognition stream
# ============================================================
def recognition_stream(frame_rgb, state):
    now    = time.perf_counter()
    cutoff = now - WINDOW_S
    while state["seen"] and state["seen"][0][0] < cutoff:
        state["seen"].popleft()
    state["frame_i"] += 1
    do_embed = (state["frame_i"] % RECOG_EVERY_N == 0)
    frame_bgr = prep_frame(frame_rgb)
    dets      = detect_faces(frame_bgr)
    assignments = update_tracks(state["tracks"], dets, now)
    if do_embed:
        for tid, (bbox, score, kps) in assignments:
            if score < 0.35: continue
            if kps is not None and len(kps) == 5:
                face_bgr112 = aligned_112_from_kps(frame_bgr, kps)
                z = embed_aligned_bgr112(face_bgr112)
                yaw, pitch, _ = pose_from_5pt(kps)
            else:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                face = frame_bgr[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
                if face is None or face.size == 0: continue
                face = cv2.resize(face, (112, 112), interpolation=cv2.INTER_AREA)
                face_bgr112 = face; z = embed_aligned_bgr112(face); yaw, pitch = 0.0, 0.0
            label, sim, margin, known = best_match(z, yaw, pitch)
            state["tracks"][tid]["last_emb_frame"] = state["frame_i"]
            if known:
                state["tracks"][tid]["cached"]         = (label, sim, known)
                state["tracks"][tid]["unknown_streak"] = 0
            else:
                streak = state["tracks"][tid].get("unknown_streak", 0) + 1
                state["tracks"][tid]["unknown_streak"] = streak
                if streak >= 5:
                    state["tracks"][tid]["cached"] = (label, sim, known)
            cached = state["tracks"][tid]["cached"]
            if cached is None: continue
            c_label, c_sim, c_known = cached
            if not c_known: continue
            last_added_t = state["last_added"].get(c_label, -1e9)
            if (now - last_added_t) < LABEL_READD_COOLDOWN_S: continue
            thumb = make_thumb_labeled(face_bgr112, c_label, c_sim, c_known)
            state["seen"].append((now, c_label, thumb, ""))
            state["last_added"][c_label] = now
    if BEEP_ON_NEW:
        active_labels = set(lbl for (_, lbl, _, _) in state["seen"])
        newly = active_labels - state["window_set"]
        if newly and (now - state.get("last_beep_t", 0.0)) >= BEEP_COOLDOWN_S:
            beep(); state["last_beep_t"] = now
        state["window_set"] = active_labels
    first_by_label = {}
    for ts, label, thumb, cap in state["seen"]:
        if label not in first_by_label: first_by_label[label] = (ts, thumb)
    items   = sorted(first_by_label.items(), key=lambda kv: kv[1][0], reverse=True)[:MAX_GALLERY]
    gallery = [(thumb, "") for _, (_, thumb) in items]
    return gallery, state

# ============================================================
# Face mesh drawing
# ============================================================
def _mesh_points(bbox, kps5):
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    bw, bh = x2 - x1, y2 - y1
    le, re, nose, ml, mr = [tuple(map(int, p)) for p in kps5]
    eye_mid    = ((le[0] + re[0]) // 2, (le[1] + re[1]) // 2)
    mouth_mid  = ((ml[0] + mr[0]) // 2, (ml[1] + mr[1]) // 2)
    forehead   = (eye_mid[0], y1 + bh // 8)
    top_center = (eye_mid[0], y1)
    chin       = (mouth_mid[0], y2 - bh // 10)
    chin_bot   = (mouth_mid[0], y2)
    l_cheek    = (x1 + bw // 8, eye_mid[1])
    r_cheek    = (x2 - bw // 8, eye_mid[1])
    l_jaw      = (x1 + bw // 6, mouth_mid[1] + bh // 6)
    r_jaw      = (x2 - bw // 6, mouth_mid[1] + bh // 6)
    l_temple   = (x1 + bw // 8, y1 + bh // 5)
    r_temple   = (x2 - bw // 8, y1 + bh // 5)
    l_brow     = (le[0] - bw // 10, le[1] - bh // 10)
    r_brow     = (re[0] + bw // 10, re[1] - bh // 10)
    nose_l     = (nose[0] - bw // 12, nose[1] + bh // 14)
    nose_r     = (nose[0] + bw // 12, nose[1] + bh // 14)
    return [top_center, l_temple, r_temple, forehead,
            l_brow, r_brow, le, re, eye_mid, nose,
            nose_l, nose_r, l_cheek, r_cheek,
            ml, mr, mouth_mid, l_jaw, r_jaw, chin, chin_bot]

_MESH_EDGES = [
    (0,1),(0,2),(0,3),(1,3),(2,3),(1,4),(2,5),
    (3,4),(3,5),(3,8),(4,6),(5,7),(4,1),(5,2),
    (6,8),(7,8),(6,7),(8,9),(6,9),(7,9),
    (9,10),(9,11),(9,16),(10,12),(11,13),
    (12,6),(13,7),(12,14),(13,15),
    (14,16),(15,16),(14,17),(15,18),
    (17,19),(18,19),(17,18),(19,20),(17,20),(18,20),
    (1,12),(2,13),(4,12),(5,13),
]

def draw_face_mesh(frame_bgr, bbox, kps5, in_position):
    out = frame_bgr.copy()
    col_bright = (80, 255, 80)   if in_position else (220, 230, 0)
    col_glow   = (30, 120, 30)   if in_position else (60, 80, 0)
    col_dot    = (120, 255, 120) if in_position else (200, 220, 50)
    pts  = _mesh_points(bbox, kps5)
    glow = out.copy()
    for a, b in _MESH_EDGES: cv2.line(glow, pts[a], pts[b], col_glow, 4, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.45, out, 0.55, 0, out)
    for a, b in _MESH_EDGES: cv2.line(out, pts[a], pts[b], col_bright, 1, cv2.LINE_AA)
    for pt in pts: cv2.circle(out, pt, 2, col_dot, -1, cv2.LINE_AA)
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = (x2 - x1) // 2, (y2 - y1) // 2
    ov = out.copy()
    cv2.ellipse(ov, (cx, cy), (rx, ry), 0, 0, 360, col_glow, 2, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.4, out, 0.6, 0, out)
    cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, col_bright, 1, cv2.LINE_AA)
    return out

ARROWS = {
    "Front":    "",
    "Left":     "<--  Look Left",
    "Right":    "Look Right  -->",
    "Up":       "^  Look Up  ^",
    "Up-Left":  "^ Look Up-Left <",
    "Up-Right": "> Look Up-Right ^",
}

def draw_reg_screen(frame_bgr, bbox, kps5, in_position,
                    captured, angle_idx, building=False, done=False):
    h, w = frame_bgr.shape[:2]
    out  = frame_bgr.copy()
    dark = np.zeros_like(out); cv2.addWeighted(dark, 0.35, out, 0.65, 0, out)
    n_done = sum(captured)
    if bbox is not None and kps5 is not None and len(kps5) == 5:
        out = draw_face_mesh(out, bbox, kps5, in_position)
    count_txt = f"{n_done} / {N_ANGLES}"
    (tw, th), _ = cv2.getTextSize(count_txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
    cv2.putText(out, count_txt, ((w - tw) // 2, 44),
                cv2.FONT_HERSHEY_DUPLEX, 1.0, (200, 230, 200), 2, cv2.LINE_AA)
    if not building and not done and angle_idx < N_ANGLES:
        arrow_txt = ARROWS.get(REG_ANGLES[angle_idx]["name"], "")
        if arrow_txt:
            col = (80, 255, 80) if in_position else (0, 220, 200)
            (aw, _), _ = cv2.getTextSize(arrow_txt, cv2.FONT_HERSHEY_DUPLEX, 0.80, 2)
            cv2.putText(out, arrow_txt, ((w - aw) // 2, h - 110),
                        cv2.FONT_HERSHEY_DUPLEX, 0.80, col, 2, cv2.LINE_AA)
    if done:          instr,sub,ci,cs = "Registration Done!","Ready to recognise",(80,255,80),(120,220,120)
    elif building:    instr,sub,ci,cs = "Building profile...","Please wait ~10s",(0,200,255),(0,140,180)
    elif in_position: instr,sub,ci,cs = "Hold still","Capturing!",(80,255,80),(120,255,120)
    else:
        instr = f"Face {REG_ANGLES[angle_idx]['name']}"
        sub   = "Turn your head"; ci, cs = (0, 220, 200), (0, 160, 150)
    (iw, _), _ = cv2.getTextSize(instr, cv2.FONT_HERSHEY_DUPLEX, 0.85, 2)
    cv2.putText(out, instr, ((w - iw) // 2, h - 72),
                cv2.FONT_HERSHEY_DUPLEX, 0.85, ci, 2, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    cv2.putText(out, sub, ((w - sw) // 2, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, cs, 1, cv2.LINE_AA)
    dot_r = 7; dot_gap = 36
    start_x = (w - N_ANGLES * dot_gap) // 2 + dot_gap // 2; dot_y = h - 20
    for i in range(N_ANGLES):
        cx_d = start_x + i * dot_gap
        if captured[i]:
            cv2.circle(out, (cx_d, dot_y), dot_r, (80, 255, 80), -1, cv2.LINE_AA)
            cv2.circle(out, (cx_d, dot_y), dot_r + 1, (40, 180, 40), 1, cv2.LINE_AA)
        elif i == angle_idx and not building and not done:
            cv2.circle(out, (cx_d, dot_y), dot_r + 3, (0, 180, 160), 1, cv2.LINE_AA)
            cv2.circle(out, (cx_d, dot_y), dot_r,     (0, 220, 200), 2, cv2.LINE_AA)
            cv2.circle(out, (cx_d, dot_y), dot_r - 3, (0, 100, 90), -1, cv2.LINE_AA)
        else:
            cv2.circle(out, (cx_d, dot_y), dot_r, (50, 50, 50), -1, cv2.LINE_AA)
            cv2.circle(out, (cx_d, dot_y), dot_r, (80, 80, 80), 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

# ============================================================
# Registration HTML progress strip
# ============================================================
def _reg_dots_html(captured, current_idx, in_position, building=False, done=False):
    dots = ""
    for i, ang in enumerate(REG_ANGLES):
        d = captured[i]; is_cur = (i == current_idx and not d)
        if d:
            ds = "background:#4ade80;border:2px solid #22c55e;box-shadow:0 0 8px #4ade80"; lc = "#4ade80"
        elif is_cur and in_position:
            ds = ("background:#00d4b8;border:2px solid #00ffdd;"
                  "box-shadow:0 0 14px #00ffdd;animation:pulse 0.8s infinite"); lc = "#00ffdd"
        elif is_cur:
            ds = "background:transparent;border:2px solid #00d4b8;box-shadow:0 0 8px #00d4b8"; lc = "#00d4b8"
        else:
            ds = "background:#222;border:2px solid #333"; lc = "#444"
        dots += (f'<div style="display:flex;flex-direction:column;align-items:center;gap:4px;margin:0 6px">'
                 f'<div style="width:14px;height:14px;border-radius:50%;{ds}"></div>'
                 f'<span style="font-size:9px;color:{lc};font-family:monospace">{ang["name"]}</span></div>')
    n = sum(captured); pct = int(100 * n / N_ANGLES)
    if done:       stxt, scol, icon = "Registration complete!", "#4ade80", "&#10003;"
    elif building: stxt, scol, icon = "Building profile... please wait", "#00c8ff", "..."
    elif in_position:
        stxt, scol = "Hold still - Capturing!", "#4ade80"
        icon = REG_ANGLES[current_idx]["html_icon"] if current_idx < N_ANGLES else "&#10003;"
    else:
        cur_name = REG_ANGLES[current_idx]["name"] if current_idx < N_ANGLES else "Done"
        icon     = REG_ANGLES[current_idx]["html_icon"] if current_idx < N_ANGLES else "&#10003;"
        stxt, scol = f"Face {cur_name}", "#00d4b8"
    return (
        f'<style>@keyframes pulse{{0%,100%{{opacity:1}}50%{{opacity:0.4}}}}</style>'
        f'<div style="background:#0a0a0a;border-radius:10px;padding:12px 16px;'
        f'font-family:monospace;border:1px solid #1a1a1a">'
        f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px">'
        f'<span style="color:#4ade80;font-size:13px;font-weight:700">{n}/{N_ANGLES} captured</span>'
        f'<span style="color:{scol};font-size:12px">{icon} {stxt}</span></div>'
        f'<div style="background:#111;border-radius:4px;height:3px;margin-bottom:10px">'
        f'<div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#00b89a,#4ade80);'
        f'border-radius:4px"></div></div>'
        f'<div style="display:flex;justify-content:center;align-items:flex-start">{dots}</div></div>'
    )

_EMPTY_DOTS = _reg_dots_html([False] * N_ANGLES, 0, False)

# ============================================================
# Registration callbacks (webcam flow)
# ============================================================
def start_registration(name, overwrite, state):
    name = (name or "").strip()
    if not name: return "Enter a name first.", state, _EMPTY_DOTS
    existing = find_existing_id(name)
    if existing is not None and not overwrite:
        return f"'{name}' already registered. Tick Overwrite.", state, _EMPTY_DOTS
    if overwrite: clear_saved_images(name)
    state.update(reg_active=True, reg_name=name, reg_overwrite=bool(overwrite),
                 reg_angle_idx=0, reg_captured=[False] * N_ANGLES,
                 reg_building=False, reg_done=False, reg_thumbs=[])
    return (f"Starting - face {REG_ANGLES[0]['name']} first.",
            state, _reg_dots_html([False] * N_ANGLES, 0, False))

def reg_tick(frame_rgb, state):
    frame_bgr = prep_frame(frame_rgb)
    captured  = state["reg_captured"]
    angle_idx = state["reg_angle_idx"]
    building  = state.get("reg_building", False)
    done      = state.get("reg_done", False)

    if not state.get("reg_active") and not building and not done:
        screen = draw_reg_screen(frame_bgr, None, None, False, captured, angle_idx)
        return screen, state, _reg_dots_html(captured, angle_idx, False)
    if building:
        screen = draw_reg_screen(frame_bgr, None, None, False, captured, angle_idx, building=True)
        return screen, state, _reg_dots_html(captured, angle_idx, False, building=True)
    if done:
        screen = draw_reg_screen(frame_bgr, None, None, False, captured, angle_idx, done=True)
        return screen, state, _reg_dots_html(captured, angle_idx, False, done=True)
    if angle_idx >= N_ANGLES:
        state["reg_active"]   = False
        state["reg_building"] = True
        person_name = state["reg_name"]
        def _build_bg():
            msg = build_prototypes_from_saved_images(person_name)
            state["reg_building"] = False; state["reg_done"] = True
            print(f"[REG] done: {msg}"); beep()
        threading.Thread(target=_build_bg, daemon=True).start()
        screen = draw_reg_screen(frame_bgr, None, None, False, captured, angle_idx, building=True)
        return screen, state, _reg_dots_html(captured, angle_idx, False, building=True)

    ang_cfg = REG_ANGLES[angle_idx]
    bboxes, kpss = detector.detect(frame_bgr, DET_INPUT)
    bbox, kps, yaw, pitch = None, None, 0.0, 0.0; in_position = False
    if bboxes is not None and len(bboxes) > 0:
        scores = np.array([float(b[4]) for b in bboxes])
        best_i = int(np.argmax(scores))
        if float(scores[best_i]) >= REG_MIN_DET:
            bbox = bboxes[best_i]
            kps  = kpss[best_i] if kpss is not None and best_i < len(kpss) else None
            if kps is not None and len(kps) == 5:
                yaw, pitch, _ = pose_from_5pt(kps)
                in_position   = angle_matches(yaw, pitch, ang_cfg)
    if in_position and bbox is not None and kps is not None:
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        if min(x2 - x1, y2 - y1) >= REG_MIN_FACE:
            face112 = aligned_112_from_kps(frame_bgr, kps)
            save_reg_image(state["reg_name"], ang_cfg["name"], face112)
            beep()
            captured[angle_idx] = True; state["reg_angle_idx"] = angle_idx + 1
            angle_idx += 1; in_position = False

    screen = draw_reg_screen(frame_bgr, bbox, kps, in_position, captured, angle_idx)
    prog   = _reg_dots_html(captured, angle_idx, in_position)
    return screen, state, prog

def retake_registration(state):
    name = state.get("reg_name", "")
    if name:
        clear_saved_images(name)
    state.update(
        reg_active=True,
        reg_angle_idx=0,
        reg_captured=[False] * N_ANGLES,
        reg_building=False,
        reg_done=False,
        reg_thumbs=[],
    )
    return (f"Retaking - cleared images for '{name}'. Face Front first.",
            state, _reg_dots_html([False] * N_ANGLES, 0, False))

def stop_registration(state):
    state["reg_active"]   = False
    state["reg_building"] = False
    state["reg_done"]     = False
    return state, _EMPTY_DOTS

# ============================================================
# CSS
# ============================================================
css = """
*,*::before,*::after{box-sizing:border-box}
body,.gradio-container,.main,.wrap,.app,.svelte-1ipelgc{
  background:#0d0d0d!important;color:#f0f0f0!important;
  font-family:'Inter','Segoe UI',system-ui,sans-serif!important}
p,span,label,h1,h2,h3,h4,h5,h6,.label-wrap span,.block .label-wrap,
.prose *,.svelte-1gfkfd6,div,li,a{color:#f0f0f0!important}
.block,.form,.panel,.container,.gr-box,.gr-form,
.tabitem,.tab-content,[data-testid="block"],.svelte-90oupt{
  background:#141414!important;border-color:#2a2a2a!important}
.gap{background:#0d0d0d!important}
input[type="text"],input[type="email"],textarea,select{
  background:#1e1e1e!important;color:#f0f0f0!important;
  border:1px solid #3a3a3a!important;border-radius:7px!important;padding:8px 12px!important}
input::placeholder,textarea::placeholder{color:#555!important}
input[type="checkbox"]{accent-color:#4ade80!important;width:16px!important;height:16px!important}
input[type="radio"]{accent-color:#4ade80!important}
label:has(input[type="radio"]),
.wrap label,
[class*="radio"] label,
[class*="selected"] label,
fieldset label{
  background:#1e1e1e!important;
  border:1px solid #3a3a3a!important;
  border-radius:7px!important;
  padding:6px 14px!important;
  color:#f0f0f0!important}
label:has(input[type="radio"]:checked),
[class*="radio"] label.selected,
[class*="selected"]{
  background:#2a4a3a!important;
  border-color:#4ade80!important;
  color:#4ade80!important}
label:has(input[type="radio"]) span,
label:has(input[type="radio"]) *,
[class*="radio"] label span,
[class*="radio"] label *{
  color:#f0f0f0!important}
label:has(input[type="radio"]:checked) span,
label:has(input[type="radio"]:checked) *{
  color:#4ade80!important}
.checkbox-wrap,.checkbox-group,[class*="checkbox"]{
  background:#1e1e1e!important;border:1px solid #333!important;
  border-radius:7px!important;padding:8px 12px!important}
.checkbox-wrap label,[class*="checkbox"] label,[class*="checkbox"] span{
  color:#f0f0f0!important;font-size:14px!important}
.tab-nav{background:#0d0d0d!important;border-bottom:1px solid #2a2a2a!important;
  padding:0 4px!important;gap:4px!important;display:flex!important}
.tab-nav button{background:#181818!important;color:#666!important;
  font-weight:600!important;font-size:13px!important;border:1px solid #2a2a2a!important;
  border-bottom:none!important;padding:9px 20px!important;border-radius:8px 8px 0 0!important}
.tab-nav button.selected{background:#1e1e1e!important;color:#fff!important;
  border-color:#444!important;border-bottom:2px solid #fff!important}
button{border-radius:7px!important;font-weight:600!important}
button.primary,button[variant="primary"]{background:#f0f0f0!important;color:#000!important;
  border:none!important;padding:9px 18px!important}
button.primary:hover{background:#d5d5d5!important}
button.primary *,button[variant="primary"] *,
button.primary span,button[variant="primary"] span{color:#000!important}
button.secondary,button[variant="secondary"]{background:#1e1e1e!important;
  color:#e0e0e0!important;border:1px solid #3a3a3a!important;padding:9px 18px!important}
button[variant="stop"]{background:#6b1515!important;color:#fff!important;border:none!important}
#cam_recog,#cam_det,#cam_reg{
  border-radius:10px!important;overflow:hidden;
  border:1px solid #2a2a2a!important;background:#000!important}
#faces_gallery,#det_gallery{background:transparent!important;border:none!important}
#faces_gallery .grid-wrap,#det_gallery .grid-wrap{
  display:flex!important;flex-direction:row!important;flex-wrap:wrap!important;
  gap:8px!important;background:transparent!important;padding:6px 0!important}
#faces_gallery .thumbnail-item,#det_gallery .thumbnail-item,
#faces_gallery figure,#det_gallery figure{
  background:transparent!important;border:none!important;box-shadow:none!important;
  padding:0!important;margin:0!important;border-radius:8px!important;overflow:hidden!important}
#faces_gallery img,#det_gallery img{
  width:200px!important;height:200px!important;object-fit:cover!important;
  border-radius:8px!important;display:block!important}
#faces_gallery figcaption,#faces_gallery .caption-label,
#det_gallery figcaption,#det_gallery .caption-label{display:none!important}
hr{border-color:#2a2a2a!important}
.section-label p{color:#888!important;font-size:11px!important;
  letter-spacing:.08em;text-transform:uppercase}
"""

# ============================================================
# Gradio App
# ============================================================
n_registered = base_prototypes.shape[0]

with gr.Blocks(title="FaceID — SCRFD + EdgeFace", css=css) as demo:
    st = gr.State({
        "frame_i": 0, "seen": deque(maxlen=3000), "window_set": set(),
        "last_beep_t": 0.0, "last_added": {}, "tracks": {"__next_id__": 0},
        "reg_active": False, "reg_name": "", "reg_overwrite": False,
        "reg_angle_idx": 0, "reg_captured": [False] * N_ANGLES,
        "reg_building": False, "reg_done": False, "reg_thumbs": [],
    })

    gr.Markdown("## Face Recognition")

    with gr.Tabs():

        # Tab 1: Recognition
        with gr.Tab("Recognition"):
            cam_recog = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                 height=460, elem_id="cam_recog", show_label=False)
            gr.Markdown("#### Seen in last 30 s")
            gallery_out = gr.Gallery(label=None, columns=6, rows=1,
                                     elem_id="faces_gallery", show_label=False,
                                     object_fit="cover", allow_preview=False)
            cam_recog.stream(fn=recognition_stream, inputs=[cam_recog, st],
                             outputs=[gallery_out, st], show_progress="hidden")

        # Tab 2: Identification
        with gr.Tab("Identification"):
            cam_det = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                               height=460, elem_id="cam_det", show_label=False)
            det_gallery = gr.Gallery(label=None, columns=2, rows=1,
                                     elem_id="det_gallery", show_label=False,
                                     object_fit="cover", allow_preview=False)
            cam_det.stream(fn=detection_stream, inputs=[cam_det],
                           outputs=[cam_det, det_gallery], show_progress="hidden")

        # Tab 3: Register
        with gr.Tab("Register New Face"):

            reg_mode = gr.Radio(
                choices=["Webcam", "Upload Photo"],
                value="Webcam",
                label="Registration method",
            )

            with gr.Column(visible=True) as webcam_section:
                cam_reg = gr.Image(sources=["webcam"], streaming=True, type="numpy",
                                   height=480, elem_id="cam_reg", show_label=False)
                prog_bar = gr.HTML(_EMPTY_DOTS)
                with gr.Row():
                    reg_name      = gr.Textbox(label="Name", placeholder="e.g. Pratham Chanchlani", scale=3)
                    overwrite_chk = gr.Checkbox(label="Overwrite", value=False, scale=1)
                    btn_start     = gr.Button("Start", variant="primary", scale=1)
                    btn_retake    = gr.Button("Retake", variant="secondary", scale=1)
                reg_status = gr.Markdown("Status: idle")
                btn_start.click(fn=start_registration, inputs=[reg_name, overwrite_chk, st],
                                outputs=[reg_status, st, prog_bar], show_progress="hidden")
                cam_reg.stream(fn=reg_tick, inputs=[cam_reg, st],
                               outputs=[cam_reg, st, prog_bar], show_progress="hidden")
                btn_retake.click(fn=retake_registration, inputs=[st],
                                 outputs=[reg_status, st, prog_bar], show_progress="hidden")

            with gr.Column(visible=False) as photo_section:
                gr.Markdown(
                    "Upload a single clear face photo. "
                    "May not detect in real time with mask or partial occlusion."
                )
                with gr.Row():
                    photo_name   = gr.Textbox(label="Name", placeholder="e.g. John_Smith", scale=3)
                    photo_upload = gr.Image(label="Upload photo", type="numpy",
                                           sources=["upload"], height=220, scale=2)
                btn_photo_reg = gr.Button("Validate & Register from Photo", variant="primary")
                photo_status  = gr.Markdown("")
                photo_preview = gr.Image(label="Detected face crop", height=160, visible=False)

                def _do_photo_reg(name, img):
                    msg, preview = validate_and_register_from_photo(name, img)
                    if preview is not None:
                        return msg, gr.update(value=preview, visible=True)
                    return msg, gr.update(visible=False)

                btn_photo_reg.click(fn=_do_photo_reg,
                                    inputs=[photo_name, photo_upload],
                                    outputs=[photo_status, photo_preview],
                                    show_progress="hidden")

            def _toggle_mode(choice):
                webcam = choice == "Webcam"
                return gr.update(visible=webcam), gr.update(visible=not webcam)

            reg_mode.change(fn=_toggle_mode, inputs=[reg_mode],
                            outputs=[webcam_section, photo_section])


if __name__ == "__main__":
    demo.launch()
