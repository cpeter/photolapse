"""
photolapse_flask_app.py
A single-file Flask web app (Python) that runs locally on macOS and creates a photolapse.

Features:
- Upload up to 1000 photos (20MB each max)
- Uses MediaPipe (Face Mesh) + OpenCV to detect eyes and align (rotate, scale, translate)
- Batch processes images, creates a 16:9 MP4 using MoviePy
- Simple HTML + JS UI served from Flask (drag-and-drop)

Requirements (install with pip):
    pip install flask mediapipe opencv-python-headless moviepy numpy werkzeug

System requirement:
- ffmpeg must be installed on your Mac (homebrew: `brew install ffmpeg`)

Run:
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python photolapse_flask_app.py

Open http://127.0.0.1:5000 in your browser.

Notes:
- This is a starting point. For production or heavy use, add persistent storage, background workers, and security checks.
- The app processes files in a temporary session folder under ./sessions/

"""

from flask import Flask, request, render_template_string, send_file, jsonify, redirect, url_for
from werkzeug.utils import secure_filename
import os
import uuid
import shutil
import time
import cv2
import numpy as np
import mediapipe as mp
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
from PIL import Image, ExifTags
from datetime import datetime
import tempfile

# -------------------- Configuration --------------------
UPLOAD_FOLDER = os.path.abspath("./sessions")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_FILES = 1000
MAX_FILESIZE_BYTES = 20 * 1024 * 1024  # 20 MB
OUTPUT_SIZE = (1920, 1080)  # width, height (16:9)
# Make the face appear smaller and centered
TARGET_LEFT = (0.40, 0.40)  # where left eye should appear (ratio)
TARGET_RIGHT = (0.60, 0.40)
FACE_SCALE_FACTOR = 0.20

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True)

# -------------------- Utilities --------------------

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def make_session_dir():
    sid = str(uuid.uuid4())
    path = os.path.join(UPLOAD_FOLDER, sid)
    os.makedirs(path, exist_ok=True)
    return sid, path


def cleanup_session(path):
    try:
        shutil.rmtree(path)
    except Exception:
        pass


# Face alignment utilities
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]


def get_eye_centers(landmarks, w, h):
    left = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_EYE_IDX], axis=0)
    right = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_EYE_IDX], axis=0)
    return np.array(left), np.array(right)


def _warp_affine_rgba(bgr_img, M, dsize):
    h, w = bgr_img.shape[:2]
    alpha = np.ones((h, w), dtype=np.uint8) * 255
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    warped_rgb = cv2.warpAffine(rgb, M, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    warped_a = cv2.warpAffine(alpha, M, dsize, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgba = np.dstack([warped_rgb, warped_a])
    return rgba

def _alpha_bbox(rgba):
    a = rgba[:, :, 3]
    ys, xs = np.where(a > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1

def _band_from_corners(src_size, M_full, expanded_size, border_px, T, output_size):
    # Build band in expanded space from exact rotated corners, then warp to output with T
    sw, sh = src_size
    ew, eh = expanded_size
    corners = np.array([[0,0],[sw,0],[sw,sh],[0,sh]], dtype=np.float32)
    rot_corners = (M_full[:, :2] @ corners.T).T + M_full[:, 2]
    # Compute axes and center
    p0, p1, p2, p3 = rot_corners
    u = p1 - p0
    v = p3 - p0
    lu = np.linalg.norm(u) + 1e-6
    lv = np.linalg.norm(v) + 1e-6
    u_unit = u / lu
    v_unit = v / lv
    c = (p0 + p1 + p2 + p3) / 4.0
    hw_in = lu/2.0
    hh_in = lv/2.0
    # Inset band: draw inside the photo so corners aren't cut off
    hw_out = hw_in
    hh_out = hh_in
    hw_inset = max(1.0, hw_in - border_px)
    hh_inset = max(1.0, hh_in - border_px)
    def quad(center, hu, hv):
        return np.array([
            center + u_unit*hu + v_unit*hv,
            center - u_unit*hu + v_unit*hv,
            center - u_unit*hu - v_unit*hv,
            center + u_unit*hu - v_unit*hv,
        ], dtype=np.float32)
    inner = quad(c, hw_inset, hh_inset)
    outer = quad(c, hw_out, hh_out)
    # Supersample 3x for crisp edges in expanded space
    ss = 3
    band_mask = np.zeros((int(eh*ss), int(ew*ss)), dtype=np.uint8)
    cv2.fillPoly(band_mask, [np.int32(outer*ss)], 255)
    cv2.fillPoly(band_mask, [np.int32(inner*ss)], 0)
    band_mask = cv2.resize(band_mask, (int(ew), int(eh)), interpolation=cv2.INTER_AREA)
    # Warp band to output with same translation T
    band_rgb = np.full((int(eh), int(ew), 3), 255, dtype=np.uint8)
    band_rgba_exp = np.dstack([band_rgb, band_mask])
    band_rgb_out = cv2.warpAffine(band_rgba_exp[:, :, :3], T, output_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    band_a_out = cv2.warpAffine(band_rgba_exp[:, :, 3], T, output_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    band_rgba_out = np.dstack([band_rgb_out, band_a_out])
    # Diagnostic: draw constructed corners in output space when DIAG_BAND=1
    try:
        if os.environ.get("DIAG_BAND") == "1":
            out_corners = (T[:, :2] @ rot_corners.T).T + T[:, 2]
            vis = band_rgba_out[:, :, :3].copy()
            cv2.polylines(vis, [out_corners.astype(np.int32)], True, (255, 0, 0), 2)
            diag_dir = os.environ.get("DIAG_DIR")
            if diag_dir:
                os.makedirs(diag_dir, exist_ok=True)
                cv2.imwrite(os.path.join(diag_dir, "band_constructed_corners.jpg"), vis)
    except Exception:
        pass
    return band_rgba_out

def _alpha_blend_onto_canvas(canvas_bgr, rgba, x0, y0):
    h, w = canvas_bgr.shape[:2]
    fh, fw = rgba.shape[:2]

    print(f"x0: {x0}, y0: {y0}, fw: {fw}, fh: {fh} {canvas_bgr.shape} {rgba.shape} h: {h}, w: {w}")

    x1, y1 = x0 + fw, y0 + fh
    # Clip
    x0c, y0c = max(0, x0), max(0, y0)
    x1c, y1c = min(w, x1), min(h, y1)
    if x0c >= x1c or y0c >= y1c:
        return canvas_bgr
    sx0, sy0 = x0c - x0, y0c - y0
    sx1, sy1 = sx0 + (x1c - x0c), sy0 + (y1c - y0c)
    sub_canvas = canvas_bgr[y0c:y1c, x0c:x1c].astype(np.float32)
    sub_rgba = rgba[sy0:sy1, sx0:sx1].astype(np.float32)
    alpha = (sub_rgba[:, :, 3:4] / 255.0)
    rgb = cv2.cvtColor(sub_rgba[:, :, :3].astype(np.uint8), cv2.COLOR_RGB2BGR).astype(np.float32)
    blended = alpha * rgb + (1.0 - alpha) * sub_canvas
    canvas_bgr[y0c:y1c, x0c:x1c] = np.clip(blended, 0, 255).astype(np.uint8)
    return canvas_bgr

def _add_drop_shadow(canvas_bgr, rgba, x0, y0, offset=(6,6), blur_ksize=9, opacity=0.35):
    fh, fw = rgba.shape[:2]
    # Build shadow alpha by blurring the photo alpha
    alpha = rgba[:, :, 3]
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    shadow_alpha = cv2.GaussianBlur(alpha, (blur_ksize, blur_ksize), 0)
    shadow_alpha = (shadow_alpha * opacity).astype(np.uint8)
    # Create shadow RGBA (black with shadow_alpha)
    shadow_rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
    shadow_rgba[:, :, 3] = shadow_alpha
    # Offset position
    sx0 = x0 + offset[0]
    sy0 = y0 + offset[1]
    return _alpha_blend_onto_canvas(canvas_bgr, shadow_rgba, sx0, sy0)

def align_image_to_target(img, output_size=OUTPUT_SIZE):
    h, w = img.shape[:2]
    results = mp_face.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None, None, 'no_face'

    landmarks = results.multi_face_landmarks[0].landmark
    left, right = get_eye_centers(landmarks, w, h)
    

    # Compute base angle to horizontal
    eye_vec = right - left
    base_angle = np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))
    # Normalize to upright range (-90, 90]
    if base_angle <= -90.0:
        base_angle += 180.0
    elif base_angle > 90.0:
        base_angle -= 180.0

    eyes_center = ((left + right) / 2.0)
    eyes_center_tuple = (float(eyes_center[0]), float(eyes_center[1]))

    # Compute distance and target distance
    desired_dist = (TARGET_RIGHT[0] - TARGET_LEFT[0]) * output_size[0]
    M = cv2.getRotationMatrix2D(eyes_center_tuple, base_angle, 1.0)
    left_rot = np.dot(M[:, :2], left) + M[:, 2]
    right_rot = np.dot(M[:, :2], right) + M[:, 2]
    dist = np.linalg.norm(right_rot - left_rot)
    if dist < 1:
        return None, None, 'invalid_distance'
    scale = (desired_dist / dist) * FACE_SCALE_FACTOR

    # Apply rotation+scale around eye center into expanded canvas to avoid cropping
    def expand_rotate(bgr, M_in):
        corners_local = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32)
        rot_local = (M_in[:, :2] @ corners_local.T).T + M_in[:, 2]
        xmn, ymn = rot_local.min(axis=0)
        xmx, ymx = rot_local.max(axis=0)
        nw = int(np.ceil(xmx - xmn))
        nh = int(np.ceil(ymx - ymn))
        Tsh = np.array([[1,0,-xmn],[0,1,-ymn]], dtype=np.float32)
        M_full_local = (Tsh @ np.vstack([M_in, [0,0,1]]))[:2, :]
        rgba_local = _warp_affine_rgba(bgr, M_full_local, (nw, nh))
        return rgba_local, M_full_local, nw, nh

    # Decide final angle with orientation check before rendering
    angle_trial = base_angle
    M_trial = cv2.getRotationMatrix2D(eyes_center_tuple, angle_trial, scale)
    trial_rgba, _, _, _ = expand_rotate(img, M_trial)
    
    a_trial = trial_rgba[:, :, 3]
    ys_non, xs_non = np.where(a_trial > 0)
    final_angle = angle_trial
    if len(xs_non) and len(ys_non):
        bw = xs_non.max() - xs_non.min() + 1
        bh = ys_non.max() - ys_non.min() + 1
        target_landscape = output_size[0] > output_size[1]
        is_landscape = bw > bh
        if is_landscape != target_landscape:
            final_angle = angle_trial + (90.0 if target_landscape else -90.0)

    # Exact expand-rotate: compute expanded bounds and warp into exact expanded canvas
    M = cv2.getRotationMatrix2D(eyes_center_tuple, base_angle, scale)
    corners = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32)
    rot = (M[:, :2] @ corners.T).T + M[:, 2]
    x_min, y_min = rot.min(axis=0)
    x_max, y_max = rot.max(axis=0)
    new_w = int(np.ceil(x_max - x_min))
    new_h = int(np.ceil(y_max - y_min))
    Tshift = np.array([[1,0,-x_min],[0,1,-y_min]], dtype=np.float32)
    M_full = (Tshift @ np.vstack([M, [0,0,1]]))[:2, :]
    rgb0 = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rotated_rgb = cv2.warpAffine(rgb0, M_full, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    alpha0 = np.ones((h, w), dtype=np.uint8) * 255
    rotated_a = cv2.warpAffine(alpha0, M_full, (new_w, new_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    
    eyes_center_scaled = np.dot(M_full[:, :2], eyes_center) + M_full[:, 2]

    target_left_px = np.array([TARGET_LEFT[0] * output_size[0], TARGET_LEFT[1] * output_size[1]])
    target_center_px = target_left_px + np.array([(TARGET_RIGHT[0] - TARGET_LEFT[0]) * output_size[0] / 2.0, 0])

    dx = target_center_px[0] - eyes_center_scaled[0]
    dy = target_center_px[1] - eyes_center_scaled[1]

    T = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned_rgb = cv2.warpAffine(rotated_rgb, T, output_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    aligned_a = cv2.warpAffine(rotated_a, T, output_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    aligned_rgba = np.dstack([aligned_rgb, aligned_a])
    
    # Also return transform details for deterministic border drawing
    return aligned_rgba, base_angle, {"M_full": M_full, "T": T, "src_size": (w, h), "expanded_size": (new_w, new_h)}


# -------------------- Flask Routes --------------------

INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Photolapse (Local)</title>
  <style>
    body{font-family:system-ui, -apple-system, Arial; max-width:900px;margin:20px auto;padding:10px}
    .drop {border:2px dashed #ccc;padding:30px;text-align:center;border-radius:8px}
    .thumb{height:80px;margin:6px}
  </style>
</head>
<body>
  <h1>Photolapse — local web app</h1>
  <p>Upload up to 1000 photos (max 20MB each). Faces will be centered/rotated/scaled automatically.</p>

  <form id="uploadForm" action="/upload" method="post" enctype="multipart/form-data">
    <div class="drop" id="drop">Drag & drop photos here or click to select<br><br>
      <input type="file" id="files" name="files" accept="image/*" multiple />
    </div>

    <label>Seconds per photo: <input type="number" name="seconds" value="0.04" step="0.01" min="0.01" max="1" /></label>
    <label>Hold frames per photo: <input type="number" name="repeats" value="20" min="1" max="300" /></label>
    <label>Resolution: <select name="resolution">
      <option value="1920x1080">1920x1080</option>
      <option value="1280x720">1280x720</option>
      <option value="854x480">854x480</option>
      <option value="3840x2160">3840x2160 (4K)</option>
    </select></label>
    <label>Order by:
      <select name="order_by">
        <option value="capture_time" selected>Capture Date</option>
        <option value="filename">Filename</option>
      </select>
    </label>
    <label><input type="checkbox" name="enable_transitions" checked /> Enable transitions</label>
    <label>Transition seconds: <input type="number" name="transition_secs" value="0.20" step="0.05" min="0.0" max="3.0" /></label>
    <label><input type="checkbox" name="accumulate" checked /> Accumulate on canvas</label>
    <label>Photo frame thickness (px): <input type="number" name="frame_px" value="6" step="1" min="1" max="200" /></label>
    <button type="submit">Upload & Process</button>
  </form>

  <div id="status"></div>

<script>
const drop = document.getElementById('drop');
const filesInput = document.getElementById('files');
['dragenter','dragover','dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>ev.preventDefault()));
drop.addEventListener('drop',ev=>{filesInput.files = ev.dataTransfer.files});
</script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(INDEX_HTML)


@app.route('/upload', methods=['POST'])
def upload():
    # create session folder
    sid, path = make_session_dir()

    # read settings
    seconds = float(request.form.get('seconds', 0.05))
    repeats = int(request.form.get('repeats', 1))
    res = request.form.get('resolution', '1920x1080')
    order_by = request.form.get('order_by', 'capture_time')
    w, h = map(int, res.split('x'))
    accumulate = request.form.get('accumulate') is not None
    enable_transitions = request.form.get('enable_transitions') is not None
    try:
        transition_secs = float(request.form.get('transition_secs', '0.3'))
    except ValueError:
        transition_secs = 0.3
    try:
        zoom_pct = float(request.form.get('zoom_pct', '2'))
    except ValueError:
        zoom_pct = 2.0
    zoom_pct = max(0.0, min(5.0, zoom_pct))
    # downscale removed
    try:
        frame_px = int(request.form.get('frame_px', '12'))
    except ValueError:
        frame_px = 12
    frame_px = max(1, min(200, frame_px))

    files = request.files.getlist('files')
    if not files:
        cleanup_session(path)
        return 'No files uploaded', 400

    if len(files) > MAX_FILES:
        cleanup_session(path)
        return f'Max files exceeded. Limit is {MAX_FILES}', 400

    saved = []
    rejected = []
    idx = 0
    for f in files:
        idx += 1
        fname = secure_filename(f.filename)
        if fname == '':
            continue
        if not allowed_file(fname):
            rejected.append((fname, 'bad_ext'))
            continue
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(0)
        if size > MAX_FILESIZE_BYTES:
            rejected.append((fname, 'too_big'))
            continue
        save_path = os.path.join(path, f"{idx:04d}_{fname}")
        f.save(save_path)
        saved.append(save_path)

    # Sort saved files
    def _parse_exif_datetime(date_str: str):
        if not date_str:
            return None
        for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue
        return None

    EXIF_DATETIME_TAGS = {
        name: tag_id for tag_id, name in ExifTags.TAGS.items()
        if name in {"DateTimeOriginal", "DateTimeDigitized", "DateTime"}
    }

    def _get_capture_datetime(filepath: str) -> datetime:
        try:
            with Image.open(filepath) as img:
                exif = img.getexif()
                if exif:
                    for tag_name in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                        tag_id = EXIF_DATETIME_TAGS.get(tag_name)
                        if tag_id and exif.get(tag_id):
                            dt = _parse_exif_datetime(exif.get(tag_id))
                            if dt:
                                return dt
        except Exception:
            pass
        return datetime.fromtimestamp(os.path.getmtime(filepath))

    if order_by == 'filename':
        saved.sort(key=lambda p: os.path.basename(p).lower())
    else:
        saved.sort(key=lambda p: (_get_capture_datetime(p), os.path.basename(p).lower()))

    if not saved:
        cleanup_session(path)
        return 'No valid images uploaded', 400

    # start processing synchronously (for a single-machine local tool this is acceptable)
    processed_frames = []
    problems = []
    # Persistent canvas (accumulates across sequence). First frame starts black.
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    debug_enabled = False
    prev_canvas = None
    for i, img_path in enumerate(saved, start=1):
        img = cv2.imread(img_path)
        if img is None:
            problems.append((img_path, 'cannot_read'))
            continue
        dbg_dir = None
        tag = f"{i:04d}"
        aligned, angle, meta = align_image_to_target(img, output_size=(w, h))
        if aligned is None:
            problems.append((img_path, meta))
            continue
        # Rotated rectangle band border in absolute pixels built from exact corners
        border = frame_px
        # debug disabled
        band_rgba = _band_from_corners(
            meta["src_size"], meta["M_full"], meta["expanded_size"], border, meta["T"], (w, h)
            # meta["src_size"], meta["M_full"], meta["expanded_size"], border, meta.get("T_offset", np.float32([[1,0,0],[0,1,0]])), (w, h)
        )
        # Alpha-blend RGBA framed photo onto persistent canvas
        fh, fw = aligned.shape[:2]
        x0 = (w - fw) // 2
        y0 = (h - fh) // 2
        if not accumulate:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
        # Base before adding the new photo (important for accumulate crossfade)
        base_before = canvas.copy()
        # Build static layers: background + band on top of base_before
        base_bg = base_before.copy()
        base_bg = _add_drop_shadow(base_bg, aligned, x0, y0, offset=(6,6), blur_ksize=7, opacity=0.35)
        static_band = band_rgba.copy()
        # Helper to render one frame (no zoom)
        def render_frame():
            composed = base_bg.copy()
            composed = _alpha_blend_onto_canvas(composed, aligned, x0, y0)
            composed = _alpha_blend_onto_canvas(composed, static_band, x0, y0)
            return composed

        # Optional transitions and gentle zoom
        def smoothstep(t):
            return t*t*(3-2*t)

        def scale_crop(bgr_img, scale):
            if abs(scale-1.0) < 1e-6:
                return bgr_img
            H, W = bgr_img.shape[:2]
            newW, newH = max(1,int(round(W*scale))), max(1,int(round(H*scale)))
            resized = cv2.resize(bgr_img, (newW, newH), interpolation=cv2.INTER_LINEAR if scale>1.0 else cv2.INTER_AREA)
            # center-crop/pad to original size
            out = np.zeros((H, W, 3), dtype=np.uint8)
            x0 = (newW - W)//2
            y0 = (newH - H)//2
            xs = max(0, x0); ys = max(0, y0)
            xe = min(newW, x0+W); ye = min(newH, y0+H)
            tx = max(0, -x0); ty = max(0, -y0)
            out[ty:ty+(ye-ys), tx:tx+(xe-xs)] = resized[ys:ye, xs:xe]
            return out

        if enable_transitions and prev_canvas is not None and transition_secs > 0:
            # number of transition frames based on fps derived from seconds per photo
            # Faster: decouple from base fps; target ~20 fps
            n_trans = max(8, int(round(transition_secs * 15)))
            for k in range(1, n_trans+1):
                t = k / float(n_trans)
                # Cosine ease for smoother perceptual fade
                e = 0.5 - 0.5 * np.cos(np.pi * t)
                # Compose current over the persistent base so previous content stays
                curr_composed = render_frame()
                base_prev = canvas.copy() if accumulate else prev_canvas
                # Brightened crossfade mix
                linear = cv2.addWeighted(base_prev, 1.0 - e, curr_composed, e, 0)
                screen = 255 - (((255 - base_prev).astype(np.uint16) * (255 - curr_composed).astype(np.uint16)) // 255).astype(np.uint8)
                s = 0.15 * (1.0 - abs(2*e - 1.0))
                blend = cv2.addWeighted(linear, 1.0 - s, screen, s, 0)
                # Save transition frames as JPEG quality 90 to reduce I/O
                processed_frames.append(blend)

        # Hold current frame (no zoom)
        # After transition, update persistent canvas if accumulating
        final_composed = render_frame()
        if accumulate:
            canvas = final_composed.copy()
        hold_frame = final_composed.copy()
        processed_frames.extend([hold_frame] * max(1, repeats))
        prev_canvas = final_composed.copy()

        # debug snapshots removed

    if not processed_frames:
        cleanup_session(path)
        return 'No faces detected in uploaded images. Try different photos.', 400

    # Stream frames directly to a video writer using a fast local temp dir
    fps_value = 1.0 / max(seconds, 0.01)
    tmp_root = os.path.join(tempfile.gettempdir(), 'photolapseai')
    os.makedirs(tmp_root, exist_ok=True)
    tmp_session = os.path.join(tmp_root, sid)
    os.makedirs(tmp_session, exist_ok=True)
    tmp_video = os.path.join(tmp_session, 'photolapse.mp4')

    # Prefer H.264 avc1 on macOS via AVFoundation; fallback to mp4v
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(tmp_video, fourcc, fps_value, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_video, fourcc, fps_value, (w, h))
    if not writer.isOpened():
        cleanup_session(path)
        return 'Failed to initialize video writer', 500

    # Write frames: processed_frames now holds numpy arrays (BGR)
    for frame in processed_frames:
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(frame)
    writer.release()

    # Move final MP4 from temp to session path
    out_video = os.path.join(path, 'photolapse.mp4')
    try:
        shutil.move(tmp_video, out_video)
    except Exception:
        # Fallback: copy
        shutil.copyfile(tmp_video, out_video)

    # provide link to download
    return redirect(url_for('download', sid=sid))


@app.route('/download/<sid>')
def download(sid):
    path = os.path.join(UPLOAD_FOLDER, sid)
    out_video = os.path.join(path, 'photolapse.mp4')
    if not os.path.exists(out_video):
        return 'Video not found or still processing', 404
    return send_file(out_video, as_attachment=True)


@app.route('/cleanup/<sid>', methods=['POST'])
def cleanup(sid):
    path = os.path.join(UPLOAD_FOLDER, sid)
    cleanup_session(path)
    return jsonify({'ok': True})


if __name__ == '__main__':
    # For mac local testing, enable threaded True
    app.run(host='127.0.0.1', port=5000, debug=True, threaded=True)
