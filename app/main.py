from fastapi import (
    FastAPI,
    Request,
    UploadFile,
    File,
    HTTPException,
    BackgroundTasks,
)
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import os
import shutil
import uuid
from typing import List, Dict, Any, Optional
from datetime import datetime
from PIL import Image, ExifTags

# --- App Setup ---

# Create required directories
from app.processing import process_all_images, create_video_streaming, get_age

UPLOADS_DIR = "uploads"
OUTPUT_DIR = "output"
PROCESSED_DIR_PREFIX = "processed_"

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI()

# Mount static files and templates
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/output", StaticFiles(directory=OUTPUT_DIR), name="output")
templates = Jinja2Templates(directory="templates")

# --- Job Management ---
jobs: Dict[str, Dict[str, Any]] = {}

# --- Pydantic Models ---
class VideoSettings(BaseModel):
    order_by: str = "capture_time"
    sec_per_photo: float = 0.04
    repeats_per_photo: int = 20  # hold frames per photo
    resolution: str = "1920x1080"
    enable_transitions: bool = True
    transition_secs: float = 0.20
    accumulate: bool = True
    frame_px: int = 6

# --- Helper Functions ---
def cleanup_temp_dirs():
    """Removes old processed directories and uploaded files."""
    for item in os.listdir("."):
        if os.path.isdir(item) and item.startswith(PROCESSED_DIR_PREFIX):
            shutil.rmtree(item)
    for filename in os.listdir(UPLOADS_DIR):
        file_path = os.path.join(UPLOADS_DIR, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")


# Precompute EXIF tag ids for capture datetime metadata
EXIF_DATETIME_TAGS = {
    name: tag_id
    for tag_id, name in ExifTags.TAGS.items()
    if name in {"DateTimeOriginal", "DateTimeDigitized", "DateTime"}
}


def parse_exif_datetime(date_str: str) -> Optional[datetime]:
    """Parses EXIF datetime string into a datetime instance."""
    if not date_str:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None


def get_capture_datetime(filepath: str) -> datetime:
    """
    Returns the best guess for when the photo was taken using EXIF metadata.
    Falls back to file modification time.
    """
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
    except Exception as e:
        print(f"Could not read EXIF data for {filepath}: {e}")

    return datetime.fromtimestamp(os.path.getmtime(filepath))


def order_files_by_capture_time(filenames: List[str]) -> List[str]:
    """Orders filenames by their capture timestamps."""
    files_with_time = []
    for filename in filenames:
        path = os.path.join(UPLOADS_DIR, filename)
        timestamp = get_capture_datetime(path)
        files_with_time.append((filename, timestamp))

    files_with_time.sort(key=lambda item: (item[1], item[0]))
    return [filename for filename, _ in files_with_time]

# --- API Endpoints ---

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """
    Serves the main HTML page and cleans up old temp files.
    """
    cleanup_temp_dirs()
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Handles multiple file uploads.
    """
    successful_files = []
    failed_files = []
    MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB

    for file in files:
        if file.content_type not in ["image/jpeg", "image/png"]:
            failed_files.append({"filename": file.filename, "error": "Invalid file type"})
            continue
        if file.size > MAX_FILE_SIZE:
            failed_files.append({"filename": file.filename, "error": "File size exceeds 20MB"})
            continue
        
        file_path = os.path.join(UPLOADS_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        successful_files.append(file.filename)

    # Persist this batch's file list into a simple session file
    batch_id = str(uuid.uuid4())
    os.makedirs('batches', exist_ok=True)
    with open(os.path.join('batches', f"{batch_id}.txt"), 'w') as f:
        for name in successful_files:
            f.write(name + "\n")
    return JSONResponse(
        content={"successful_files": successful_files, "failed_files": failed_files, "batch_id": batch_id}
    )

def video_processor(job_id: str, settings: VideoSettings):
    """
    The main background task for processing images and generating the video.
    """
    try:
        jobs[job_id]["status"] = "processing"
        
        # 1. Order files
        jobs[job_id]["message"] = "Ordering files..."
        # Prefer batch list from upload step to avoid stale files
        uploaded_files = os.listdir(UPLOADS_DIR)
        try:
            if hasattr(settings, 'batch_id') and settings.batch_id:
                batch_file = os.path.join('batches', f"{settings.batch_id}.txt")
                if os.path.exists(batch_file):
                    with open(batch_file, 'r') as f:
                        uploaded_files = [line.strip() for line in f if line.strip()]
        except Exception:
            pass
        
        if settings.order_by == "age":
            jobs[job_id]["message"] = "Estimating ages (this may take a moment)..."
            images_with_ages = []
            for i, filename in enumerate(uploaded_files):
                jobs[job_id]["progress"] = int((i / len(uploaded_files)) * 20) # Age estimation is ~20% of processing
                age = get_age(os.path.join(UPLOADS_DIR, filename))
                if age is not None:
                    images_with_ages.append((filename, age))
            
            # Sort by age
            images_with_ages.sort(key=lambda x: x[1])
            uploaded_files = [filename for filename, age in images_with_ages]

        elif settings.order_by == "filename":
            uploaded_files = sorted(uploaded_files)
        else:  # capture time (default)
            uploaded_files = order_files_by_capture_time(uploaded_files)

        
        # 2. Process images
        processed_dir = f"{PROCESSED_DIR_PREFIX}{job_id}"
        frames = process_all_images(
            image_filenames=uploaded_files,
            upload_dir=UPLOADS_DIR,
            output_dir=processed_dir,
            resolution_str=settings.resolution,
            job_id=job_id,
            jobs=jobs,
            seconds_per_photo=settings.sec_per_photo,
            hold_frames=settings.repeats_per_photo,
            enable_transitions=settings.enable_transitions,
            transition_secs=settings.transition_secs,
            accumulate=settings.accumulate,
            frame_px=settings.frame_px,
        )
        
        if not frames:
            raise ValueError("No images could be processed.")
            
        # 3. Generate Video
        jobs[job_id]["message"] = "Rendering video..."
        jobs[job_id]["progress"] = 95 # Visual cue that processing is done
        
        video_filename = f"{job_id}.mp4"
        video_path = os.path.join(OUTPUT_DIR, video_filename)
        fps = 1.0 / max(settings.sec_per_photo, 0.01)
        create_video_streaming(frames, video_path, fps)
        
        jobs[job_id].update({
            "status": "completed",
            "progress": 100,
            "message": "Video generation complete!",
            "video_url": f"/output/{video_filename}",
        })

    except Exception as e:
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = f"An error occurred: {e}"
        print(f"Job {job_id} failed: {e}")
    finally:
        # Clean up the specific processed image directory for this job
        processed_dir_to_clean = f"{PROCESSED_DIR_PREFIX}{job_id}"
        if os.path.exists(processed_dir_to_clean):
            shutil.rmtree(processed_dir_to_clean)


@app.post("/generate")
async def generate_video_endpoint(
    settings: VideoSettings, background_tasks: BackgroundTasks
):
    """
    Starts the video generation process as a background task.
    """
    job_id = str(uuid.uuid4())
    jobs[job_id] = {"status": "pending", "progress": 0, "message": "Initializing..."}
    
    background_tasks.add_task(video_processor, job_id, settings)
    
    return JSONResponse(content={"job_id": job_id})


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    """
    Polls for the status of a generation job.
    """
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content=job)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
