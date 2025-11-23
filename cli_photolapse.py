import os
import sys
import cv2
import math
import argparse
import tempfile
import shutil
import numpy as np
from typing import Tuple, List
from PIL import Image, ImageOps, ExifTags
import mediapipe as mp

# Defaults matching photo.py UI
DEFAULT_SECONDS = 0.04
DEFAULT_HOLD = 20
DEFAULT_ENABLE_TRANSITIONS = True
DEFAULT_TRANSITION_SECS = 0.20
DEFAULT_ACCUMULATE = True
DEFAULT_FRAME_PX = 6
DEFAULT_RES = (1920, 1080)  # width, height
DEFAULT_ORDER_BY = 'capture_time'  # or 'filename'

ALLOWED_EXT = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}

TARGET_LEFT = (0.40, 0.40)
TARGET_RIGHT = (0.60, 0.40)
FACE_SCALE_FACTOR = 0.30

mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True)

EXIF_DATETIME_TAGS = {
    name: tag_id for tag_id, name in ExifTags.TAGS.items()
    if name in {"DateTimeOriginal", "DateTimeDigitized", "DateTime"}
}


def parse_exif_datetime(date_str: str):
    if not date_str:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            from datetime import datetime
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None


def get_capture_datetime(filepath: str):
    try:
        with Image.open(filepath) as img:
            exif = img.getexif()
            if exif:
                for tag_name in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
                    tag_id = EXIF_DATETIME_TAGS.get(tag_name)
                    if tag_id and exif.get(tag_id):
                        dt = parse_exif_datetime(exif.get(tag_id))
                        if dt:
                            return dt
    except Exception:
        pass
    from datetime import datetime
    return datetime.fromtimestamp(os.path.getmtime(filepath))


def load_image(path: str):
    try:
        with Image.open(path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img = pil_img.convert("RGB")
            arr = np.array(pil_img)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _alpha_blend_onto_canvas(canvas_bgr, rgba, x0, y0):
    h, w = canvas_bgr.shape[:2]
    fh, fw = rgba.shape[:2]
    x1, y1 = x0 + fw, y0 + fh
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


def _add_drop_shadow(canvas_bgr, rgba, x0, y0, offset=(6,6), blur_ksize=7, opacity=0.35):
    fh, fw = rgba.shape[:2]
    alpha = rgba[:, :, 3]
    if blur_ksize % 2 == 0:
        blur_ksize += 1
    shadow_alpha = cv2.GaussianBlur(alpha, (blur_ksize, blur_ksize), 0)
    shadow_alpha = (shadow_alpha * opacity).astype(np.uint8)
    shadow_rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
    shadow_rgba[:, :, 3] = shadow_alpha
    sx0 = x0 + offset[0]
    sy0 = y0 + offset[1]
    return _alpha_blend_onto_canvas(canvas_bgr, shadow_rgba, sx0, sy0)


def align_image_to_target(img, output_size: Tuple[int,int]):
    h, w = img.shape[:2]
    results = mp_face.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None, None, 'no_face'
    landmarks = results.multi_face_landmarks[0].landmark
    LEFT = [33, 160, 158, 133, 153, 144]
    RIGHT = [362, 385, 387, 263, 373, 380]
    left = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT], axis=0)
    right = np.mean([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT], axis=0)
    eye_vec = right - left
    base_angle = np.degrees(np.arctan2(eye_vec[1], eye_vec[0]))
    if base_angle <= -90.0:
        base_angle += 180.0
    elif base_angle > 90.0:
        base_angle -= 180.0
    eyes_center = ((left + right) / 2.0)
    desired_dist = (TARGET_RIGHT[0] - TARGET_LEFT[0]) * output_size[0]
    M_preview = cv2.getRotationMatrix2D((float(eyes_center[0]), float(eyes_center[1])), base_angle, 1.0)
    left_rot = np.dot(M_preview[:, :2], left) + M_preview[:, 2]
    right_rot = np.dot(M_preview[:, :2], right) + M_preview[:, 2]
    dist = np.linalg.norm(right_rot - left_rot)
    if dist < 1:
        return None, None, 'invalid_distance'
    scale = (desired_dist / dist) * FACE_SCALE_FACTOR
    M = cv2.getRotationMatrix2D((float(eyes_center[0]), float(eyes_center[1])), base_angle, scale)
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
    return aligned_rgba, base_angle, {"M_full": M_full, "T": T, "src_size": (w, h), "expanded_size": (new_w, new_h)}


def _band_from_corners(src_size, M_full, expanded_size, border_px, T, output_size):
    sw, sh = src_size
    ew, eh = expanded_size
    corners = np.array([[0,0],[sw,0],[sw,sh],[0,sh]], dtype=np.float32)
    rot_corners = (M_full[:, :2] @ corners.T).T + M_full[:, 2]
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
    ss = 3
    band_mask = np.zeros((int(eh*ss), int(ew*ss)), dtype=np.uint8)
    cv2.fillPoly(band_mask, [np.int32(outer*ss)], 255)
    cv2.fillPoly(band_mask, [np.int32(inner*ss)], 0)
    band_mask = cv2.resize(band_mask, (int(ew), int(eh)), interpolation=cv2.INTER_AREA)
    band_rgb = np.full((int(eh), int(ew), 3), 255, dtype=np.uint8)
    band_rgba_exp = np.dstack([band_rgb, band_mask])
    band_rgb_out = cv2.warpAffine(band_rgba_exp[:, :, :3], T, output_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    band_a_out = cv2.warpAffine(band_rgba_exp[:, :, 3], T, output_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    band_rgba_out = np.dstack([band_rgb_out, band_a_out])
    return band_rgba_out


def cosine_ease(t: float) -> float:
    return 0.5 - 0.5 * np.cos(np.pi * t)


def build_frames(input_dir: str, width: int, height: int, seconds: float, hold: int,
                 enable_transitions: bool, transition_secs: float, accumulate: bool,
                 frame_px: int, order_by: str) -> List[np.ndarray]:
    # collect files
    files = [f for f in os.listdir(input_dir) if os.path.splitext(f)[1] in ALLOWED_EXT]
    if order_by == 'filename':
        files.sort(key=lambda n: n.lower())
    else:
        files.sort(key=lambda n: (get_capture_datetime(os.path.join(input_dir, n)), n.lower()))

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    frames: List[np.ndarray] = []
    first = True
    for idx, name in enumerate(files):
        path = os.path.join(input_dir, name)
        img = load_image(path)
        if img is None:
            continue
        aligned, angle, meta = align_image_to_target(img, (width, height))
        if aligned is None:
            continue
        band_rgba = _band_from_corners(meta["src_size"], meta["M_full"], meta["expanded_size"], frame_px, meta["T"], (width, height))
        fh, fw = aligned.shape[:2]
        x0 = (width - fw) // 2
        y0 = (height - fh) // 2
        base_before = canvas.copy()
        curr = base_before.copy()
        curr = _add_drop_shadow(curr, aligned, x0, y0, offset=(6,6), blur_ksize=7, opacity=0.35)
        curr = _alpha_blend_onto_canvas(curr, aligned, x0, y0)
        curr = _alpha_blend_onto_canvas(curr, band_rgba, x0, y0)

        # transitions
        if enable_transitions and not first and transition_secs > 0:
            n_trans = max(8, int(round(transition_secs * 20)))
            base_prev = canvas.copy() if accumulate else frames[-1]
            for k in range(1, n_trans+1):
                t = k / float(n_trans)
                e = cosine_ease(t)
                linear = cv2.addWeighted(base_prev, 1.0 - e, curr, e, 0)
                screen = 255 - (((255 - base_prev).astype(np.uint16) * (255 - curr).astype(np.uint16)) // 255).astype(np.uint8)
                s = 0.15 * (1.0 - abs(2*e - 1.0))
                blend = cv2.addWeighted(linear, 1.0 - s, screen, s, 0)
                frames.append(blend)

        # accumulate and holds
        if accumulate:
            canvas = curr.copy()
        frames.extend([curr.copy()] * max(1, int(hold)))
        first = False

    return frames


def write_video(frames: List[np.ndarray], output: str, fps: float, size: Tuple[int,int]):
    if not frames:
        raise RuntimeError("No frames to write")
    w, h = size
    tmp_root = os.path.join(tempfile.gettempdir(), 'photolapseai_cli')
    os.makedirs(tmp_root, exist_ok=True)
    tmp_video = os.path.join(tmp_root, 'photolapse_cli_tmp.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_video, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError('Failed to initialize video writer')
    for f in frames:
        if f.shape[1] != w or f.shape[0] != h:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(f)
    writer.release()
    shutil.move(tmp_video, output)


def parse_args():
    p = argparse.ArgumentParser(description="Photolapse CLI (matches photo.py behavior)")
    p.add_argument('-i', '--input', required=True, help='Input folder with images')
    p.add_argument('-o', '--output', required=True, help='Output video path (mp4)')
    p.add_argument('--resolution', default=f"{DEFAULT_RES[0]}x{DEFAULT_RES[1]}", help='e.g., 1920x1080, 3840x2160')
    p.add_argument('--seconds', type=float, default=DEFAULT_SECONDS, help='Seconds per photo (controls FPS)')
    p.add_argument('--hold', type=int, default=DEFAULT_HOLD, help='Hold frames per photo')
    p.add_argument('--enable-transitions', dest='enable_transitions', action='store_true', default=DEFAULT_ENABLE_TRANSITIONS, help='Enable crossfade transitions')
    p.add_argument('--no-transitions', dest='enable_transitions', action='store_false', help='Disable transitions')
    p.add_argument('--transition-secs', type=float, default=DEFAULT_TRANSITION_SECS, help='Seconds for crossfade')
    p.add_argument('--accumulate', dest='accumulate', action='store_true', default=DEFAULT_ACCUMULATE, help='Accumulate on canvas')
    p.add_argument('--no-accumulate', dest='accumulate', action='store_false', help='Do not accumulate')
    p.add_argument('--frame-px', type=int, default=DEFAULT_FRAME_PX, help='Photo frame thickness (px)')
    p.add_argument('--order-by', choices=['capture_time','filename'], default=DEFAULT_ORDER_BY, help='Ordering of input files')
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isdir(args.input):
        print(f"Input folder not found: {args.input}")
        sys.exit(1)
    try:
        w, h = map(int, args.resolution.split('x'))
    except Exception:
        print("Invalid resolution. Use WxH, e.g., 1920x1080")
        sys.exit(1)
    fps = 1.0 / max(args.seconds, 0.01)
    frames = build_frames(
        input_dir=args.input,
        width=w,
        height=h,
        seconds=args.seconds,
        hold=args.hold,
        enable_transitions=args.enable_transitions,
        transition_secs=args.transition_secs,
        accumulate=args.accumulate,
        frame_px=args.frame_px,
        order_by=args.order_by,
    )
    if not frames:
        print("No frames generated (no faces detected or no valid images).")
        sys.exit(2)
    write_video(frames, args.output, fps, (w, h))
    print(f"Wrote {args.output}")


if __name__ == '__main__':
    main()

