# RFMiD EfficientNet-B0 Grad-CAM Handoff

Verified checkpoint:
- File: best_efficientnet_b0.pt
- Saved epoch: 6
- Labels: ['DR', 'MH', 'ODC', 'TSLN', 'DN', 'MYA']
- Seed: 42
- Final classifier shape: (6, 1280)

Model:
- Architecture: EfficientNet-B0
- Task: multi-label retinal disease classification
- Output order: DR, MH, ODC, TSLN, DN, MYA
- Output activation for probabilities: sigmoid
- Baseline threshold: 0.5
- Input: RGB 224x224
- Recommended Grad-CAM target layer: model.features[-1]

Files:
- best_efficientnet_b0.pt
- model.py
- class_names.py
- class_names.json
- preprocessing.py
- target_layer.py

Important:
This is multi-label classification. Use sigmoid, not softmax.

Example:
    import torch
    from model import load_trained_model
    from preprocessing import preprocess_image
    from class_names import CLASS_NAMES
    from target_layer import get_gradcam_target_layers

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model("best_efficientnet_b0.pt", device)
    x = preprocess_image("fundus.jpg").to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.sigmoid(logits)

    print(dict(zip(CLASS_NAMES, probs[0].cpu().tolist())))

For Grad-CAM itself, do not wrap the forward/backward pass in torch.no_grad(),
because Grad-CAM needs gradients.
