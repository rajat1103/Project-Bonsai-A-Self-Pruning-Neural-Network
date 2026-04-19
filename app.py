import os
import torch
import numpy as np
import io
import base64
import matplotlib
matplotlib.use('Agg') # Use non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
import torchvision.transforms as transforms
from self_pruning_nn import SelfPruningNet, DEVICE, RESULTS_DIR

app = Flask(__name__)
CORS(app)

# Load the PyTorch models exclusively for generating Saliency Heatmaps
models = { "low": None, "medium": None, "high": None }

def load_models():
    levels = ["low", "medium", "high"]
    loaded_all = True
    for level in levels:
        model_path = os.path.join(RESULTS_DIR, f"model_{level}.pth")
        if os.path.exists(model_path):
            try:
                m = SelfPruningNet(dropout=0.0).to(DEVICE)
                m.load_state_dict(torch.load(model_path, map_location=DEVICE))
                m.eval()
                models[level] = m
                print(f"Loaded {level} PyTorch model for Heatmap Generation")
            except Exception as e:
                print(f"Error loading {level} model: {e}")
                loaded_all = False
        else:
            loaded_all = False
    return loaded_all

# Image transformation to match CIFAR-10 format
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])

@app.route("/")
def index():
    # If the PyTorch models haven't been loaded yet, try loading them
    if None in models.values():
        load_models()
    return render_template("index.html")

def generate_saliency_heatmap(img_tensor, img_pil, model):
    img_tensor.requires_grad_()
    outputs = model(img_tensor)
    top_class = outputs.argmax(dim=1).item()
    
    # Get score for the top predicted class
    score = outputs[0, top_class]
    
    # Backward pass to get gradients
    model.zero_grad()
    score.backward()
    
    # Calculate saliency map
    saliency = img_tensor.grad[0].abs().sum(dim=0)
    
    # Normalize to [0, 1]
    denom = saliency.max() - saliency.min() + 1e-8
    saliency = (saliency - saliency.min()) / denom
    saliency_np = saliency.cpu().numpy()
    
    # Create the visual overlay
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.axis('off')
    
    # Resize original image to match tensor size for visualization
    img_resized = np.array(img_pil.resize((32, 32)))
    ax.imshow(img_resized)
    
    # Overlay heatmap
    ax.imshow(saliency_np, cmap='jet', alpha=0.6)
    
    # Save to base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, transparent=True)
    buf.seek(0)
    heatmap_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    
    return heatmap_b64

@app.route("/api/heatmap", methods=["POST"])
def get_heatmap():
    """
    This API is strictly for Explainable AI (Heatmap generation).
    Actual inference is done locally on the edge via ONNX Runtime Web.
    """
    if None in models.values() and not load_models():
        return jsonify({"error": "PyTorch Models not fully loaded on server."}), 503

    if "image" not in request.files:
        return jsonify({"error": "No image part in the request"}), 400

    file = request.files["image"]
    level = request.form.get("level", "low") 
    
    if level not in models:
        return jsonify({"error": "Invalid pruning level selected"}), 400
        
    model = models[level]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    try:
        img_pil = Image.open(file).convert("RGB")
        img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
        
        heatmap_b64 = generate_saliency_heatmap(img_tensor, img_pil, model)
            
        return jsonify({
            "success": True,
            "heatmap": heatmap_b64
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
