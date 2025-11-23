import cv2
import mediapipe as mp
import numpy as np
import os
from typing import List, Tuple, Optional
import math
from PIL import Image, ImageOps
import tempfile
import shutil

# --- Constants for Alignment ---
# Desired location of eyes in the output (percentage of width/height)
# Eye anchor positions and overall face scale so the face appears small
TARGET_LEFT_EYE_RATIO = (0.40, 0.40)
TARGET_RIGHT_EYE_RATIO = (0.60, 0.40)
FACE_SCALE_FACTOR = 0.20  # Smaller face in the middle (matches photo.py feel)


# --- Image Helpers ---

def load_image_with_orientation(image_path: str) -> Optional[np.ndarray]:
    """
    Loads an image, applies EXIF orientation, and returns it in BGR format.
    """
    try:
        with Image.open(image_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            pil_img = pil_img.convert("RGB")
            image = np.array(pil_img)
            return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Could not load {image_path}: {e}")
        return None

def resize_and_pad_to_target(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resizes an image to fit within the target size while maintaining aspect ratio,
    and pads with black to create an image of the exact target size.
    """
    target_w, target_h = target_size
    h, w = image.shape[:2]

    # Calculate the scaling factor to fit the image within the target dimensions
    scale = min(target_w / w, target_h / h)
    
    new_w, new_h = int(w * scale), int(h * scale)
    
    # Resize the image
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Create a black canvas of the target size
    result = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Calculate padding
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    
    # Paste the resized image onto the center of the canvas
    result[top:top+new_h, left:left+new_w] = resized
    
    return result

def get_age(image_path: str) -> Optional[int]:
    return None

# --- Core Face Alignment & Compositing (ported from photo.py) ---

# MediaPipe Face Mesh setup
_mp_face = mp.solutions.face_mesh
_face_mesh = _mp_face.FaceMesh(static_image_mode=True, max_num_faces=1, min_detection_confidence=0.5)

def _get_eye_centers(landmarks, w, h):
    # Using a more robust set of MediaPipe indices for eye centers
    LEFT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380] # Corrected indices

    left_eye_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in LEFT_EYE_LANDMARKS])
    right_eye_points = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in RIGHT_EYE_LANDMARKS])

    left_eye_center = np.mean(left_eye_points, axis=0)
    right_eye_center = np.mean(right_eye_points, axis=0)

    return left_eye_center, right_eye_center


def _warp_affine_rgba(bgr_img, M, dsize):
    h, w = bgr_img.shape[:2]
    alpha = np.ones((h, w), dtype=np.uint8) * 255
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    warped_rgb = cv2.warpAffine(rgb, M, dsize, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    warped_a = cv2.warpAffine(alpha, M, dsize, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rgba = np.dstack([warped_rgb, warped_a])
    return rgba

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

def align_image_to_target(img, output_size: Tuple[int,int]):
    h, w = img.shape[:2]
    results = _face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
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
    desired_dist = (TARGET_RIGHT_EYE_RATIO[0] - TARGET_LEFT_EYE_RATIO[0]) * output_size[0]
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
    target_left_px = np.array([TARGET_LEFT_EYE_RATIO[0] * output_size[0], TARGET_LEFT_EYE_RATIO[1] * output_size[1]])
    target_center_px = target_left_px + np.array([(TARGET_RIGHT_EYE_RATIO[0] - TARGET_LEFT_EYE_RATIO[0]) * output_size[0] / 2.0, 0])
    dx = target_center_px[0] - eyes_center_scaled[0]
    dy = target_center_px[1] - eyes_center_scaled[1]
    T = np.float32([[1, 0, dx], [0, 1, dy]])
    aligned_rgb = cv2.warpAffine(rotated_rgb, T, output_size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))
    aligned_a = cv2.warpAffine(rotated_a, T, output_size, flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    aligned_rgba = np.dstack([aligned_rgb, aligned_a])
    return aligned_rgba, base_angle, {"M_full": M_full, "T": T, "src_size": (w, h), "expanded_size": (new_w, new_h)}

def process_single_image(
    image_path: str,
    output_dir: str,
    target_resolution: Tuple[int, int],
) -> Optional[str]:
    """
    Processes a single image: detects face, aligns it, and saves the result.
    If face detection fails, it resizes and centers the image instead.
    """
    try:
        image = load_image_with_orientation(image_path)
        if image is None:
            return None

        # Attempt to align face using the new, robust alignment logic
        aligned_image = align_face(image, target_resolution)

        if aligned_image is None:
            # Fallback if no face is detected or alignment fails
            print(f"Fallback: Centering {image_path} (no face detected or alignment failed).")
            final_image = resize_and_pad_to_target(image, target_resolution)
        else:
            final_image = aligned_image

        # Save the processed image
        filename = os.path.basename(image_path)
        output_path = os.path.join(output_dir, filename)
        cv2.imwrite(output_path, final_image)

        return output_path
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None


def process_all_images(
    image_filenames: List[str],
    upload_dir: str,
    output_dir: str,
    resolution_str: str,
    job_id: str,
    jobs: dict,
    *,
    seconds_per_photo: float = 0.04,
    hold_frames: int = 20,
    enable_transitions: bool = True,
    transition_secs: float = 0.20,
    accumulate: bool = True,
    frame_px: int = 6,
) -> List[np.ndarray]:
    """
    Processes all uploaded images into a list of BGR frames (in memory) ready
    for streaming video encoding. Returns the frame list. Also writes per-image
    previews to output_dir for UI, but no longer relies on per-frame files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Clear previous results for this job
    for f in os.listdir(output_dir):
        os.remove(os.path.join(output_dir, f))

    width, height = map(int, resolution_str.split("x"))
    frames: List[np.ndarray] = []
    total_images = len(image_filenames)

    # Initialize a persistent canvas (starts black)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    # ensure sane bounds
    hold_frames = max(1, int(hold_frames))
    frame_px = max(1, min(200, int(frame_px)))

    for i, filename in enumerate(image_filenames):
        image_path = os.path.join(upload_dir, filename)
        
        # Update progress
        progress = int((i / total_images) * 90)  # Processing is 90% of the work
        jobs[job_id]["progress"] = progress
        jobs[job_id]["message"] = f"Processing image {i+1}/{total_images}"

        processed_path = None
        try:
            image = load_image_with_orientation(image_path)
            if image is None:
                raise RuntimeError("read_fail")

            aligned, angle, meta = align_image_to_target(image, (width, height))
            if aligned is None:
                # Match photo.py: skip images when alignment fails
                jobs[job_id]["message"] = f"Skipping (no face): {os.path.basename(image_path)}"
                continue

            # Build white band from exact corners
            border = frame_px
            band_rgba = _band_from_corners(meta["src_size"], meta["M_full"], meta["expanded_size"], border, meta["T"], (width, height))

            # Compose current frame (no zoom): shadow → photo → band on a copy of canvas
            fh, fw = aligned.shape[:2]
            x0 = (width - fw) // 2
            y0 = (height - fh) // 2
            base_before = canvas.copy()
            curr = base_before.copy()
            curr = _add_drop_shadow(curr, aligned, x0, y0, offset=(6,6), blur_ksize=7, opacity=0.35)
            curr = _alpha_blend_onto_canvas(curr, aligned, x0, y0)
            curr = _alpha_blend_onto_canvas(curr, band_rgba, x0, y0)

            # No per-image thumbnail writes for speed
            processed_path = None

            # Build transition frames (accumulate-aware)
            def ease_cos(t: float) -> float:
                return 0.5 - 0.5 * np.cos(np.pi * t)
            n_trans = max(8, int(round(transition_secs * 20))) if enable_transitions and i > 0 else 0
            if n_trans > 0:
                base_prev = canvas.copy() if accumulate else frames[-1] if len(frames)>0 else canvas.copy()
                for k in range(1, n_trans+1):
                    t = k / float(n_trans)
                    e = ease_cos(t)
                    linear = cv2.addWeighted(base_prev, 1.0 - e, curr, e, 0)
                    screen = 255 - (((255 - base_prev).astype(np.uint16) * (255 - curr).astype(np.uint16)) // 255).astype(np.uint8)
                    s = 0.15 * (1.0 - abs(2*e - 1.0))
                    blend = cv2.addWeighted(linear, 1.0 - s, screen, s, 0)
                    frames.append(blend)

            # After transition, update persistent canvas if accumulating
            if accumulate:
                canvas = curr.copy()

            # Smart holds: append same frame reference repeatedly
            frames.extend([curr.copy()] * hold_frames)
        except Exception as e:
            print(f"Error processing {image_path}: {e}")

        # Thumbnails optional; no need to track legacy processed_files

    # Update progress
    jobs[job_id]["progress"] = 95
    jobs[job_id]["message"] = "Rendering video"
    return frames

def create_video_streaming(
    frames: List[np.ndarray],
    output_path: str,
    fps: float,
):
    if not frames:
        raise ValueError("No frames provided to create video.")
    h, w = frames[0].shape[:2]
    tmp_root = os.path.join(tempfile.gettempdir(), 'photolapseai')
    os.makedirs(tmp_root, exist_ok=True)
    tmp_video = os.path.join(tmp_root, 'photolapse_tmp.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (w, h))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(tmp_video, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError('Failed to initialize video writer')
    for f in frames:
        if f.shape[0] != h or f.shape[1] != w:
            f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        writer.write(f)
    writer.release()
    shutil.move(tmp_video, output_path)
    
