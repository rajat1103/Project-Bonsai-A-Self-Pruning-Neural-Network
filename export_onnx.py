import os
import torch
import json
from self_pruning_nn import SelfPruningNet, DEVICE, RESULTS_DIR

def export_models():
    levels = ["low", "medium", "high"]
    config = {}

    # Create static directory for ONNX models
    os.makedirs("static/models", exist_ok=True)

    # Dummy input required for ONNX export (Batch=1, Channels=3, H=32, W=32)
    dummy_input = torch.randn(1, 3, 32, 32, device=DEVICE)

    print("Exporting PyTorch models to ONNX...")
    for level in levels:
        pth_path = os.path.join(RESULTS_DIR, f"model_{level}.pth")
        onnx_path = os.path.join("static/models", f"model_{level}.onnx")

        if os.path.exists(pth_path):
            try:
                # Load PyTorch model
                model = SelfPruningNet(dropout=0.0).to(DEVICE)
                model.load_state_dict(torch.load(pth_path, map_location=DEVICE))
                model.eval()

                # Calculate sparsity
                sparsity_val = model.overall_sparsity() * 100
                config[level] = round(sparsity_val, 2)

                # Export to ONNX
                torch.onnx.export(
                    model, 
                    dummy_input, 
                    onnx_path, 
                    export_params=True,
                    input_names=['input'],
                    output_names=['output']
                )
                print(f"✅ Exported {level} model -> {onnx_path} (Sparsity: {config[level]}%)")
            except Exception as e:
                print(f"❌ Error exporting {level} model: {e}")
        else:
            print(f"⚠️ Could not find {pth_path}")

    # Save the configuration file so the frontend knows the sparsity levels
    config_path = os.path.join("static/models", "models_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f)
    print(f"Saved models config -> {config_path}")

if __name__ == "__main__":
    export_models()
