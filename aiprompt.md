✅ Prompt for Gemini: Build a Python Photolapse Web App for macOS

Gemini, I want you to generate a full Python application (backend + frontend) that runs locally on my Mac as a web app. The purpose is to create a “photolapse” video similar to PhotoLapseAI.
Please deliver: architecture, environment setup, code, and instructions.

App Requirements

Build a Python web application (Flask or FastAPI preferred) with a simple local UI accessible in a browser.
The app should allow the user to:

1. Upload Photos

Allow uploading up to 1000 photos.

Accept JPEG/PNG, max 20MB each.

Support drag-and-drop.

Show which files succeeded or failed (due to size).

Store them in a temp folder.

2. Automatic Face Processing

For each uploaded image:

Detect the main subject’s face using a face-detection library (e.g., Mediapipe, dlib, or OpenCV + face mesh).

Auto-center the video frame on the subject’s face.

Auto-crop so the subject is always in the same location.

Auto-rotate so eyes are horizontally aligned.

Auto-scale so face sizes match across frames.

If face is too small → still process but warn about potential blur.

3. Ordering Options

Provide two ordering modes:

By Estimated Age (young → old)

Use a lightweight age estimation model.

If unavailable, approximate using face landmarks + heuristics.

By Filename Order
(e.g.: 001.jpg, 002.jpg…)

Include a dropdown for selecting the order.

4. Video Settings (User Controls)

A settings panel should allow:

Seconds per photo (0.02s–1s)

Number of repeats per photo (1–10)

Output resolution (default: 1920×1080)

Show estimated final video length in real time.

5. Generate the Photolapse Video

After processing all frames:

Create a final 16:9 MP4 video (H.264).

Each frame should place the subject centered and aligned.

Use ffmpeg or moviepy.

Provide a download link in the UI.

6. Local macOS App Requirements

App should run locally (no cloud services).

Provide requirements.txt.

Include a simple shell script or instructions like:

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py


Should run on macOS Sequoia/Ventura.

7. Extra Features

A help section explaining:

What photos to use

Tips for fast photo gathering (Photos app People folders)

Tips for best effect

Optional progress bar during video generation.

8. Deliverables

Provide:

Full folder structure

All Python source code (backend + image processing + video generation)

HTML/JS/CSS for the web UI

Instructions for running it on macOS

Any additional notes for optimization

9. Desired Tech Stack

Python 3.11+

Flask or FastAPI

OpenCV or Mediapipe for face detection + alignment

MoviePy or ffmpeg-python for video rendering

Vanilla JS or lightweight frontend (no frameworks needed)

Your Task

Generate all code, configuration, and setup instructions so I can copy the project into a folder on my Mac and run it instantly.

If anything is ambiguous, choose the simplest and most reliable option.