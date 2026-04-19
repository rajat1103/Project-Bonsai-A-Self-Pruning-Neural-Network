document.addEventListener('DOMContentLoaded', async () => {
    // UI Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadSection = document.getElementById('upload-section');
    const cameraSection = document.getElementById('camera-section');
    const resultsSection = document.getElementById('results-section');
    const loadingOverlay = document.getElementById('loading-overlay');
    const imagePreview = document.getElementById('image-preview');
    const heatmapPreview = document.getElementById('heatmap-preview');
    const predictionsList = document.getElementById('predictions-list');
    const resetBtn = document.getElementById('reset-btn');
    const tabBtns = document.querySelectorAll('.tab-btn');
    
    // Feature Elements
    const pruningSlider = document.getElementById('pruning-slider');
    const sliderLabel = document.getElementById('slider-label');
    const btnViewOriginal = document.getElementById('btn-view-original');
    const btnViewHeatmap = document.getElementById('btn-view-heatmap');
    
    // Sparsity Meter Elements
    const activePercentage = document.getElementById('active-percentage');
    const prunedPercentage = document.getElementById('pruned-percentage');
    const activeBar = document.getElementById('active-bar');

    // Camera Elements
    const video = document.getElementById('camera-feed');
    const cameraCanvas = document.getElementById('camera-canvas');
    const captureBtn = document.getElementById('capture-btn');
    const realtimeToggle = document.getElementById('realtime-toggle');
    const historyGallery = document.getElementById('history-gallery');
    
    // Edge Inference Canvas
    const prepCanvas = document.getElementById('preprocess-canvas');
    const prepCtx = prepCanvas.getContext('2d');
    
    let stream = null;
    let realtimeInterval = null;
    let currentImageFile = null;
    let isAnalyzing = false;
    
    const CLASSES = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"];
    
    const PRUNING_LEVELS = [
        { id: "low", label: "Dense (λ=0.001)", class: "low" },
        { id: "medium", label: "Medium (λ=0.01)", class: "medium" },
        { id: "high", label: "Sparse (λ=0.05)", class: "high" }
    ];

    // ONNX State
    const onnxSessions = { low: null, medium: null, high: null };
    let modelsConfig = { low: 0, medium: 0, high: 0 };
    let modelsLoaded = false;

    // --- Initialize ONNX Edge Sessions ---
    async function initEdgeInference() {
        const statusAlert = document.getElementById('model-status-alert');
        try {
            // Load sparsity config
            const configRes = await fetch('/static/models/models_config.json');
            if (configRes.ok) modelsConfig = await configRes.json();
            
            // Load ONNX sessions into browser memory
            onnxSessions.low = await ort.InferenceSession.create('/static/models/model_low.onnx');
            onnxSessions.medium = await ort.InferenceSession.create('/static/models/model_medium.onnx');
            onnxSessions.high = await ort.InferenceSession.create('/static/models/model_high.onnx');
            
            modelsLoaded = true;
            console.log("ONNX Edge Deployment Successful! Models loaded into browser.");
            
            // Success UI
            statusAlert.classList.remove('warning');
            statusAlert.classList.add('success');
            statusAlert.style.backgroundColor = 'rgba(16, 185, 129, 0.2)';
            statusAlert.style.color = '#10b981';
            statusAlert.innerHTML = '<i class="fa-solid fa-check-circle"></i> <span>Edge AI Engine Ready (Inference Offline)</span>';
            setTimeout(() => statusAlert.style.display = 'none', 3000);
            
        } catch (e) {
            console.error("Failed to load ONNX models.", e);
            statusAlert.innerHTML = `<i class="fa-solid fa-circle-xmark"></i> <span>Failed to load AI Engine. Error: ${e.message}</span>`;
        }
    }
    initEdgeInference();

    // --- Tab Switching Logic ---
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tabBtns.forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.input-section').forEach(s => s.classList.remove('active'));
            btn.classList.add('active');
            const targetId = btn.getAttribute('data-target');
            document.getElementById(targetId).classList.add('active');

            if (targetId === 'camera-section') {
                startCamera();
            } else {
                stopCamera();
                stopRealtime();
            }
        });
    });

    // --- Pruning Slider Logic ---
    pruningSlider.addEventListener('input', (e) => {
        const levelIdx = parseInt(e.target.value);
        const level = PRUNING_LEVELS[levelIdx];
        sliderLabel.className = `badge ${level.class}`;
        sliderLabel.innerHTML = level.label;
    });
    
    pruningSlider.addEventListener('change', () => {
        if (currentImageFile && !resultsSection.classList.contains('hidden')) {
            analyzeImage(currentImageFile, false);
        }
    });

    // --- Heatmap Toggles ---
    btnViewOriginal.addEventListener('click', () => {
        btnViewOriginal.classList.add('active');
        btnViewHeatmap.classList.remove('active');
        heatmapPreview.classList.add('hidden');
        imagePreview.classList.remove('hidden');
    });

    btnViewHeatmap.addEventListener('click', async () => {
        btnViewHeatmap.classList.add('active');
        btnViewOriginal.classList.remove('active');
        imagePreview.classList.add('hidden');
        heatmapPreview.classList.remove('hidden');
        
        // Fetch heatmap from server only when requested
        if (currentImageFile && heatmapPreview.src.includes('base64') === false) {
            await fetchHeatmap(currentImageFile);
        }
    });

    // --- Upload Logic ---
    dropZone.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, e => {
            e.preventDefault(); e.stopPropagation();
        }, false);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', (e) => {
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });

    // --- Camera Logic ---
    async function startCamera() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({ 
                video: { facingMode: 'environment', width: { ideal: 1080 }, height: { ideal: 1080 } } 
            });
            video.srcObject = stream;
        } catch (err) {
            console.error("Error accessing camera:", err);
            alert("Could not access the camera.");
        }
    }

    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            video.srcObject = null;
        }
    }

    function captureFrameAsFile(callback) {
        if (!stream) return;
        const size = Math.min(video.videoWidth, video.videoHeight);
        cameraCanvas.width = size; cameraCanvas.height = size;
        const ctx = cameraCanvas.getContext('2d');
        const startX = (video.videoWidth - size) / 2;
        const startY = (video.videoHeight - size) / 2;
        
        ctx.drawImage(video, startX, startY, size, size, 0, 0, size, size);
        cameraCanvas.toBlob((blob) => {
            const file = new File([blob], "capture.jpg", { type: "image/jpeg" });
            callback(file);
        }, 'image/jpeg', 0.9);
    }

    captureBtn.addEventListener('click', () => {
        captureFrameAsFile(file => handleFile(file));
        stopCamera();
    });

    // --- Real-time Inference Logic ---
    realtimeToggle.addEventListener('change', (e) => {
        if (e.target.checked) {
            captureBtn.disabled = true;
            captureBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Edge Inferencing...';
            uploadSection.classList.remove('active');
            cameraSection.classList.add('active'); 
            resultsSection.classList.remove('hidden');
            startRealtime();
        } else {
            captureBtn.disabled = false;
            captureBtn.innerHTML = '<i class="fa-solid fa-camera-retro"></i> Capture Frame';
            stopRealtime();
            resetUI();
        }
    });

    function startRealtime() {
        realtimeInterval = setInterval(() => {
            if (!isAnalyzing && stream) {
                captureFrameAsFile(file => analyzeImage(file, true));
            }
        }, 300); // 300ms is possible since inference is local!
    }

    function stopRealtime() {
        if (realtimeInterval) clearInterval(realtimeInterval);
    }

    // --- Processing & JS ONNX Edge Inference Logic ---
    function handleFile(file) {
        if (!file.type.match('image.*')) {
            alert("Please upload an image file.");
            return;
        }
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            // Clear heatmap since new image
            heatmapPreview.src = "";
            btnViewOriginal.click();
            
            uploadSection.classList.remove('active');
            cameraSection.classList.remove('active');
            loadingOverlay.classList.remove('hidden');
            
            analyzeImage(file, false);
        };
        reader.readAsDataURL(file);
    }

    function softmax(arr) {
        const C = Math.max(...arr);
        const d = arr.map((y) => Math.exp(y - C));
        const sum = d.reduce((a, b) => a + b);
        return d.map((value) => value / sum);
    }

    async function preprocessImageToFloat32(imageFile) {
        return new Promise((resolve) => {
            const img = new Image();
            img.onload = () => {
                prepCtx.drawImage(img, 0, 0, 32, 32);
                const imageData = prepCtx.getImageData(0, 0, 32, 32).data;
                const float32Data = new Float32Array(3 * 32 * 32);

                // CIFAR-10 Normalization
                const mean = [0.4914, 0.4822, 0.4465];
                const std = [0.2023, 0.1994, 0.2010];

                for (let i = 0; i < 32 * 32; i++) {
                    const r = imageData[i * 4] / 255.0;
                    const g = imageData[i * 4 + 1] / 255.0;
                    const b = imageData[i * 4 + 2] / 255.0;

                    float32Data[i] = (r - mean[0]) / std[0]; // R
                    float32Data[32 * 32 + i] = (g - mean[1]) / std[1]; // G
                    float32Data[2 * 32 * 32 + i] = (b - mean[2]) / std[2]; // B
                }
                resolve(float32Data);
            };
            img.src = URL.createObjectURL(imageFile);
        });
    }

    async function fetchHeatmap(file) {
        const levelIdx = parseInt(pruningSlider.value);
        const levelId = PRUNING_LEVELS[levelIdx].id;
        const formData = new FormData();
        formData.append('image', file);
        formData.append('level', levelId);
        
        try {
            const res = await fetch('/api/heatmap', { method: 'POST', body: formData });
            const data = await res.json();
            if(data.success) {
                heatmapPreview.src = `data:image/png;base64,${data.heatmap}`;
            }
        } catch (e) { console.error("Heatmap failed", e); }
    }

    async function analyzeImage(file, isSilent = false) {
        currentImageFile = file;
        if (!modelsLoaded) {
            if(!isSilent) {
                alert("The AI Engine is still downloading models (approx. 42MB total). Please wait for the 'Edge AI Engine Ready' message at the top of the screen before uploading.");
                resetUI();
            }
            return;
        }
        
        isAnalyzing = true;
        const levelIdx = parseInt(pruningSlider.value);
        const levelId = PRUNING_LEVELS[levelIdx].id;

        try {
            // Edge Inference using ONNX Runtime Web
            const session = onnxSessions[levelId];
            const float32Data = await preprocessImageToFloat32(file);
            const tensor = new ort.Tensor('float32', float32Data, [1, 3, 32, 32]);
            
            // Run Model
            const results = await session.run({ input: tensor });
            const outputArray = results.output.data;
            const probs = softmax(outputArray);
            
            // Map to classes & sort
            const sortedPredictions = Array.from(probs)
                .map((prob, idx) => ({ class: CLASSES[idx], confidence: prob * 100 }))
                .sort((a, b) => b.confidence - a.confidence)
                .slice(0, 3);
            
            const sparsity = modelsConfig[levelId] || 0;
            
            // Generate Heatmap via server if requested AND not real-time
            if (!isSilent && btnViewHeatmap.classList.contains('active')) {
                await fetchHeatmap(file);
            }
            
            displayResults(sortedPredictions, sparsity, isSilent);
            if (!isSilent) addToHistory(file, sortedPredictions[0], levelIdx);
            
        } catch (error) {
            console.error(error);
            if (!isSilent) resetUI();
        } finally {
            isAnalyzing = false;
        }
    }

    function displayResults(predictions, sparsity, isSilent) {
        predictionsList.innerHTML = '';
        
        if (!isSilent) {
            loadingOverlay.classList.add('hidden');
            resultsSection.classList.remove('hidden');
        } else {
            const reader = new FileReader();
            reader.onload = (e) => imagePreview.src = e.target.result;
            reader.readAsDataURL(currentImageFile);
        }
        
        // Setup Sparsity Meter
        const activeCount = 100 - sparsity;
        activePercentage.innerText = `${activeCount.toFixed(1)}%`;
        prunedPercentage.innerText = `${sparsity.toFixed(1)}%`;
        activeBar.style.width = `${activeCount}%`;
        
        if (activeCount > 80) activeBar.style.background = 'var(--success-color)';
        else if (activeCount > 30) activeBar.style.background = 'var(--warning-color)';
        else activeBar.style.background = 'var(--danger-color)';

        // Predictions list
        predictions.forEach((pred, index) => {
            const delay = isSilent ? 0 : index * 0.15;
            const item = document.createElement('div');
            item.className = 'prediction-item';
            item.style.animationDelay = `${delay}s`;
            if(isSilent) item.style.opacity = 1; 
            
            item.innerHTML = `
                <div class="prediction-header">
                    <span class="class-name">${pred.class}</span>
                    <span class="confidence-val">${pred.confidence.toFixed(1)}%</span>
                </div>
                <div class="progress-track">
                    <div class="progress-bar" style="transition-delay: ${isSilent ? 0 : delay + 0.3}s"></div>
                </div>
            `;
            predictionsList.appendChild(item);
            
            setTimeout(() => {
                const bar = item.querySelector('.progress-bar');
                bar.style.width = `${pred.confidence}%`;
            }, 50);
        });
    }
    
    function addToHistory(file, topPred, levelIdx) {
        const emptyMsg = historyGallery.querySelector('.empty-gallery');
        if (emptyMsg) emptyMsg.remove();
        
        const reader = new FileReader();
        reader.onload = (e) => {
            const item = document.createElement('div');
            item.className = 'gallery-item';
            const badgeClass = PRUNING_LEVELS[levelIdx].class;
            const levelLabel = PRUNING_LEVELS[levelIdx].id.charAt(0).toUpperCase();
            
            item.innerHTML = `
                <img src="${e.target.result}" alt="History">
                <div class="gallery-info">
                    <div class="gallery-class">${topPred.class}</div>
                    <div class="gallery-conf">${topPred.confidence.toFixed(1)}%</div>
                    <div class="gallery-badge badge ${badgeClass}">Pruning: ${levelLabel}</div>
                </div>
            `;
            historyGallery.insertBefore(item, historyGallery.firstChild);
        };
        reader.readAsDataURL(file);
    }

    function resetUI() {
        resultsSection.classList.add('hidden');
        loadingOverlay.classList.add('hidden');
        fileInput.value = '';
        currentImageFile = null;
        
        const activeTab = document.querySelector('.tab-btn.active').getAttribute('data-target');
        document.getElementById(activeTab).classList.add('active');
        
        if (activeTab === 'camera-section') startCamera();
    }

    resetBtn.addEventListener('click', resetUI);
});
