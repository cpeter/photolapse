# Photolapse

Create polished face‑aligned photolapse videos from your photos. Photolapse
detects eye positions, rotates and scales each image to a consistent pose, and
adds a clean white frame and soft shadow. Use the web app for a friendly UI, or
the CLI for batch processing.

## Features

- Face alignment (MediaPipe Face Mesh)
- Expand‑rotate‑translate for accurate, crop‑safe placement
- White frame built from exact rotated corners
- Soft drop shadow
- Accumulate on canvas (layer frames over time)
- Smooth crossfades with cosine easing (configurable duration)
- Ordering by capture date or filename
- Streaming video encoding (fast; no per‑frame files)
- CLI for headless batch workflows
- 4K output supported

## Quick Start

### Web App

Requirements

- Python 3.10+ recommended
- Dependencies in `requirements.txt`

Steps

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
./run.sh
```

Open: http://127.0.0.1:8000

### CLI

Basic usage

```
python cli_photolapse.py -i /path/to/images -o photolapse.mp4
```

Options (defaults in parentheses)

- `--resolution WxH` (1920x1080)
- `--seconds` seconds per photo (0.04)
- `--hold` hold frames per photo (20)
- `--enable-transitions/--no-transitions` (enabled)
- `--transition-secs` crossfade seconds (0.20)
- `--accumulate/--no-accumulate` (accumulate)
- `--frame-px` white frame thickness in px (6)
- `--order-by {capture_time,filename}` (capture_time)

Examples

```
# 4K output
python cli_photolapse.py -i input -o out.mp4 --resolution 3840x2160

# Snappier fades
python cli_photolapse.py -i input -o out.mp4 --transition-secs 0.15

# No transitions, longer holds
python cli_photolapse.py -i input -o out.mp4 --no-transitions --hold 60
```

## Configuration (Web App)

Under “Configure Your Video” you can set:

- Ordering: capture date or filename
- Seconds per photo (sets FPS)
- Hold frames per photo (on‑screen duration)
- Enable transitions + Transition seconds
- Accumulate on canvas (layer frames over time)
- Photo frame thickness (px)
- Resolution (1080p, 720p, 4K)

You can also run the processing headlessly on a folder of images using `cli_photolapse.py`. The CLI uses the same alignment, framing and transition logic as the app and photo.py.

Basic usage

```
python cli_photolapse.py -i /path/to/images -o photolapse.mp4
```

Options (defaults in parentheses)
- `--resolution WxH` (1920x1080)
- `--seconds` seconds per photo (0.04)
- `--hold` hold frames per photo (20)
- `--enable-transitions/--no-transitions` (enabled)
- `--transition-secs` crossfade seconds (0.20)
- `--accumulate/--no-accumulate` (accumulate)
- `--frame-px` white frame thickness in px (6)
- `--order-by {capture_time,filename}` (capture_time)

Examples

```
# 4K output
python cli_photolapse.py -i input -o out.mp4 --resolution 3840x2160

# Snappier fades
python cli_photolapse.py -i input -o out.mp4 --transition-secs 0.15

# No transitions, longer holds
python cli_photolapse.py -i input -o out.mp4 --no-transitions --hold 60
```

## How It Works

High‑level pipeline:

1. Detect eye landmarks (MediaPipe Face Mesh)
2. Rotate around the eye center to normalize angle
3. Expand canvas to avoid cropping
4. Scale to match a target eye distance (FACE_SCALE_FACTOR = 0.30)
5. Translate to consistent eye anchor points
6. Build a white frame from exact rotated corners
7. Composite shadow → photo → frame on a persistent canvas
8. Accumulate on canvas if enabled
9. Crossfade between frames (cosine‑eased, slight mid‑fade lift)
10. Stream frames directly to the video writer (H.264 if available)

1.  **Open your terminal** and navigate to this project's directory.

2.  **Make the run script executable** (you only need to do this once):
    ```bash
    chmod +x run.sh
    ```

3.  **Run the application**:
    ```bash
    ./run.sh
    ```

4.  Once the server is running, open your web browser and go to:
    [http://127.0.0.1:8000](http://127.0.0.1:8000)

## Performance Tips

- Uses `/tmp` for encoding and moves the final MP4
- Streaming encoding avoids per‑frame disk writes
- Transition frame rate tuned for speed by default (~20 fps × duration)
- For faster runs:
  - Lower transition seconds
  - Disable transitions
  - Reduce shadow blur size (default 7)

## Project Structure

-   `app/`: Contains the FastAPI backend code.
-   `static/`: Contains the CSS and JavaScript files for the frontend.
-   `templates/`: Contains the main `index.html` file.
-   `uploads/`: A temporary folder for uploaded photos.
-   `output/`: Where the final generated videos are stored.
-   `run.sh`: The script to set up and run the application.
-   `requirements.txt`: The list of Python dependencies.

## Contributing

Contributions are welcome! See `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md`.

## License

MIT — see `LICENSE` for details.
