import torch
import numpy as np

def occlusion(model, image, target_class, patch_size=20, stride=10):
    _, _, H, W = image.shape
    heatmap = np.zeros((H, W))

    with torch.no_grad():
        base_prob = torch.softmax(model(image), dim=1)[0, target_class].item()

    for y in range(0, H, stride):
        for x in range(0, W, stride):
            occluded = image.clone()
            occluded[:, :, y:y+patch_size, x:x+patch_size] = 0

            with torch.no_grad():
                prob = torch.softmax(model(occluded), dim=1)[0, target_class].item()

            heatmap[y:y+patch_size, x:x+patch_size] = base_prob - prob

    return heatmap