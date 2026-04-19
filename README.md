# Self-Pruning Neural Network — Edge Inference Dashboard

This project demonstrates a **Self-Pruning Neural Network** architecture that uses learnable Sigmoid gates and L1 regularization to automatically remove redundant weights during training. It includes a premium, interactive web interface for real-time inference on the edge.

## Project Structure

- `self_pruning_nn.py`: The core PyTorch implementation of the prunable network.
- `export_onnx.py`: Utility to convert PyTorch models to ONNX format for web deployment.
- `app.py`: Flask backend serving the UI and computing Explainable AI (Saliency) Heatmaps.
- `static/`: Frontend assets (CSS, JS, and ONNX models).
- `templates/`: HTML interface.
- `report.md`: Detailed mathematical and experimental analysis of the results.

## Quick Start (Local Run)

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate Models** (Optional - pre-trained models already included):
   ```bash
   python self_pruning_nn.py
   python export_onnx.py
   ```

3. **Launch the Dashboard**:
   ```bash
   python app.py
   ```
   Open **http://localhost:5000** in your browser.

## Key Features

- **Edge Inference**: Neural network runs 100% locally in your web browser via ONNX Runtime Web (zero-latency, no server ping for predictions).
- **Hybrid Saliency Maps**: View gradient-based heatmaps to see exactly which pixels the network is focusing on.
- **Dynamic Pruning Slider**: Swap between models with different sparsity levels in real-time.
- **Sparsity Visualizer**: Live meter showing the fraction of active vs. pruned connections.
- **Webcam Support**: Real-time video stream classification.

## Deployment

This app can be deployed to any Flask-compatible host (e.g., Render, Railway, Heroku). The static `.onnx` models are served directly from the `/static` directory and loaded into the client's browser.
