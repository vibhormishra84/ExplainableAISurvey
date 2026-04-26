import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt

# Modules
from data.dataset import get_dataloaders
from models.resnet import get_resnet18
from train.train import train_model, evaluate

from explainers.gradcam import gradcam
from explainers.lime_explainer import get_lime_explanation
from explainers.shap_explainer import get_shap_values
from explainers.ig_explainer import get_ig_attribution
from explainers.occlusion import occlusion

from utils.explain_utils import get_single_image, get_prediction

# -------------------------------
# Argument Parser
# -------------------------------
parser = argparse.ArgumentParser()

parser.add_argument("--mode", type=str, required=True,
                    choices=["train", "explain"])

parser.add_argument("--explainer", type=str, default="all",
                    choices=["gradcam", "lime", "shap", "ig", "occlusion", "all"])

parser.add_argument("--data_path", type=str, default="your_dataset_path")
parser.add_argument("--model_path", type=str, default="resnet18.pth")

args = parser.parse_args()

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Load Data
# -------------------------------
train_loader, test_loader, classes = get_dataloaders(args.data_path)

# -------------------------------
# TRAIN MODE
# -------------------------------
if args.mode == "train":
    print("🔵 Training Model...")

    model = get_resnet18(len(classes))
    model = train_model(model, train_loader, test_loader, epochs=5, device=device)

    evaluate(model, test_loader, device)

    torch.save(model.state_dict(), args.model_path)
    print(f"✅ Model saved at {args.model_path}")


# -------------------------------
# EXPLAIN MODE
# -------------------------------
elif args.mode == "explain":
    print("🟢 Loading Model...")

    model = get_resnet18(len(classes))
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # -------------------------------
    # Get Sample Image
    # -------------------------------
    image, label = get_single_image(test_loader, device)

    pred_class, probs = get_prediction(model, image)

    print(f"True Label: {label}")
    print(f"Predicted Class: {pred_class}")
    print(f"Confidence: {probs[0][pred_class]:.4f}")

    # -------------------------------
    # Utility: Denormalize
    # -------------------------------
    def denormalize(img_tensor):
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img_tensor.cpu().numpy().transpose(1, 2, 0)
        return np.clip(std * img + mean, 0, 1)

    # -------------------------------
    # Visualization Helper
    # -------------------------------
    def show_map(title, data, cmap="hot"):
        plt.imshow(data, cmap=cmap)
        plt.title(title)
        plt.axis('off')
        plt.show()

    # -------------------------------
    # Run Explainers
    # -------------------------------
    if args.explainer in ["gradcam", "all"]:
        print("Running Grad-CAM...")
        cam = gradcam(model, image, pred_class)
        show_map("Grad-CAM", cam)

    if args.explainer in ["ig", "all"]:
        print("Running Integrated Gradients...")
        ig_attr = get_ig_attribution(model, image, pred_class)
        ig_map = ig_attr.squeeze().cpu().detach().numpy().mean(axis=0)
        show_map("Integrated Gradients", ig_map)

    if args.explainer in ["shap", "all"]:
        print("Running SHAP...")
        shap_vals = get_shap_values(model, image, device)
        print("SHAP values computed (visualization optional due to heavy plotting)")

    if args.explainer in ["occlusion", "all"]:
        print("Running Occlusion...")
        occ_map = occlusion(model, image, pred_class)
        show_map("Occlusion Sensitivity", occ_map)

    if args.explainer in ["lime", "all"]:
        print("Running LIME...")
        image_np = denormalize(image[0])
        lime_exp = get_lime_explanation(model, image_np, device)

        from skimage.segmentation import mark_boundaries

        temp, mask = lime_exp.get_image_and_mask(
            lime_exp.top_labels[0],
            positive_only=True,
            num_features=10,
            hide_rest=False
        )

        plt.imshow(mark_boundaries(temp, mask))
        plt.title("LIME Explanation")
        plt.axis('off')
        plt.show()

    print("✅ All requested explanations generated.")