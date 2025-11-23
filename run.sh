#!/bin/bash

# Exit immediately if a command exits with a non-zero status.
set -e

echo "--- Setting up virtual environment ---"
python3.12 -m venv venv
source venv/bin/activate

echo "--- Installing dependencies ---"
pip install --upgrade pip
pip install -r requirements.txt

echo "--- Running the application ---"
echo "Access the UI at http://127.0.0.1:8000"
uvicorn app.main:app --reload
