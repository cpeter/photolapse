"use strict";

document.addEventListener('DOMContentLoaded', () => {
    // --- DOM Elements ---
    const dropArea = document.getElementById('drop-area');
    const fileInput = document.getElementById('fileElem');
    const gallery = document.getElementById('gallery');
    const uploadStatus = document.getElementById('upload-status');
    const orderBy = document.getElementById('order-by');
    const durationSlider = document.getElementById('duration');
    const durationValue = document.getElementById('duration-value');
    const repeatsSlider = document.getElementById('repeats');
    const repeatsValue = document.getElementById('repeats-value');
    const enableTransitions = document.getElementById('enable-transitions');
    const transitionSecs = document.getElementById('transition-secs');
    const accumulateChk = document.getElementById('accumulate');
    const framePxInput = document.getElementById('frame-px');
    const resolutionSelect = document.getElementById('resolution');
    const estimatedTime = document.getElementById('estimated-time');
    const generateBtn = document.getElementById('generate-btn');
    const progressArea = document.querySelector('.progress-area');
    const progressBar = document.getElementById('progress-bar');
    const progressText = document.getElementById('progress-text');
    const videoResult = document.getElementById('video-result');

    let uploadedFiles = [];

    // --- Drag & Drop ---
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => dropArea.classList.add('highlight'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropArea.addEventListener(eventName, () => dropArea.classList.remove('highlight'), false);
    });

    dropArea.addEventListener('drop', handleDrop, false);
    fileInput.addEventListener('change', handleFileSelect, false);

    function handleDrop(e) {
        let dt = e.dataTransfer;
        let files = dt.files;
        handleFiles(files);
    }

    function handleFileSelect(e) {
        handleFiles(e.target.files);
    }

    // --- File Handling ---
    function handleFiles(files) {
        const fileList = [...files].filter(file => file.type.startsWith('image/'));
        if (fileList.length === 0) return;

        uploadStatus.innerHTML = `Uploading ${fileList.length} files...`;
        const formData = new FormData();
        fileList.forEach(file => {
            formData.append('files', file);
            previewFile(file);
        });

        fetch('/upload', {
            method: 'POST',
            body: formData,
        })
        .then(response => response.json())
        .then(data => {
            uploadedFiles = data.successful_files || [];
            if (data.batch_id) {
                sessionStorage.setItem('pl_batch_id', data.batch_id);
            }
            uploadStatus.innerHTML = `Successfully uploaded ${uploadedFiles.length} files.`;
            if (data.failed_files && data.failed_files.length > 0) {
                const failed = data.failed_files.map(f => `${f.filename} (${f.error})`).join(', ');
                uploadStatus.innerHTML += `<br>Failed: ${failed}`;
            }
            updateEstimatedTime();
        })
        .catch(error => {
            console.error('Error uploading files:', error);
            uploadStatus.innerHTML = 'Upload failed.';
        });
    }

    function previewFile(file) {
        let reader = new FileReader();
        reader.readAsDataURL(file);
        reader.onloadend = function() {
            let img = document.createElement('img');
            img.src = reader.result;
            img.classList.add('thumbnail');
            gallery.appendChild(img);
        }
    }

    // --- Settings Update ---
    [durationSlider, repeatsSlider].forEach(slider => {
        slider.addEventListener('input', updateEstimatedTime);
    });
    
    durationSlider.addEventListener('input', () => durationValue.textContent = `${parseFloat(durationSlider.value).toFixed(2)}s`);
    repeatsSlider.addEventListener('input', () => repeatsValue.textContent = repeatsSlider.value);

    function updateEstimatedTime() {
        if (uploadedFiles.length === 0) {
            estimatedTime.textContent = '0s';
            return;
        }
        const fps = 1 / parseFloat(durationSlider.value);
        const trans = enableTransitions.checked ? parseFloat(transitionSecs.value) : 0;
        const totalSeconds = uploadedFiles.length * (trans + (parseInt(repeatsSlider.value,10) / fps));
        estimatedTime.textContent = `${totalSeconds.toFixed(2)}s`;
        generateBtn.disabled = false;
    }

    // --- Video Generation ---
    generateBtn.addEventListener('click', () => {
        if (uploadedFiles.length === 0) {
            alert('Please upload photos first.');
            return;
        }

        generateBtn.disabled = true;
        progressArea.style.display = 'block';
        videoResult.innerHTML = '';

        const settings = {
            order_by: orderBy.value,
            sec_per_photo: parseFloat(durationSlider.value),
            repeats_per_photo: parseInt(repeatsSlider.value, 10),
            resolution: resolutionSelect.value,
            enable_transitions: enableTransitions.checked,
            transition_secs: parseFloat(transitionSecs.value),
            accumulate: accumulateChk.checked,
            frame_px: parseInt(framePxInput.value, 10),
            batch_id: sessionStorage.getItem('pl_batch_id') || null,
        };

        fetch('/generate', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(settings)
        })
        .then(response => response.json())
        .then(data => {
            if (data.job_id) {
                pollProgress(data.job_id);
            } else {
                throw new Error(data.error || 'Failed to start generation.');
            }
        })
        .catch(error => {
            console.error('Error starting generation:', error);
            progressText.textContent = `Error: ${error.message}`;
            generateBtn.disabled = false;
        });
    });

    function pollProgress(jobId) {
        const interval = setInterval(() => {
            fetch(`/status/${jobId}`)
            .then(response => response.json())
            .then(data => {
                if (data.status === 'processing') {
                    progressBar.value = data.progress;
                    progressText.textContent = `${data.message} (${data.progress}%)`;
                } else if (data.status === 'completed') {
                    clearInterval(interval);
                    progressBar.value = 100;
                    progressText.textContent = 'Video generated!';
                    displayVideo(data.video_url);
                    generateBtn.disabled = false;
                } else if (data.status === 'failed') {
                    clearInterval(interval);
                    progressText.textContent = `Error: ${data.error}`;
                    generateBtn.disabled = false;
                }
            })
            .catch(error => {
                clearInterval(interval);
                console.error('Error polling for progress:', error);
                progressText.textContent = 'Error checking status.';
                generateBtn.disabled = false;
            });
        }, 2000);
    }
    
    function displayVideo(videoUrl) {
        const videoElement = document.createElement('video');
        videoElement.controls = true;
        const sourceElement = document.createElement('source');
        sourceElement.src = videoUrl;
        sourceElement.type = 'video/mp4';
        videoElement.appendChild(sourceElement);

        const downloadLink = document.createElement('a');
        downloadLink.href = videoUrl;
        downloadLink.innerText = 'Download Video';
        downloadLink.classList.add('button');
        downloadLink.setAttribute('download', 'photolapse.mp4');

        videoResult.appendChild(videoElement);
        videoResult.appendChild(downloadLink);
    }
    
    // --- Initial State ---
    generateBtn.disabled = true;
});
