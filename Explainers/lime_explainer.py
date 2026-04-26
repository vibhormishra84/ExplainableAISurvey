import numpy as np
from lime import lime_image
import torch
from torchvision import transforms

def get_lime_explanation(model, image_np, device):
    model.eval()

    def predict_fn(images):
        preprocess = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize(
                [0.485,0.456,0.406],
                [0.229,0.224,0.225]
            )
        ])

        imgs = [preprocess(img) for img in images]
        batch = torch.stack(imgs).to(device)

        with torch.no_grad():
            probs = torch.nn.functional.softmax(model(batch), dim=1)

        return probs.cpu().numpy()

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        image_np,
        predict_fn,
        top_labels=1,
        num_samples=1000
    )

    return explanation