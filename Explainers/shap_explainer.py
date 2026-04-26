import shap
import torch

def get_shap_values(model, image, device):
    background = torch.zeros((1, 3, 224, 224)).to(device)

    explainer = shap.GradientExplainer(model, background)

    shap_values, indexes = explainer.shap_values(
        image,
        ranked_outputs=1
    )

    return shap_values