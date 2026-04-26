import torch

def get_single_image(loader, device):
    images, labels = next(iter(loader))
    return images[0].unsqueeze(0).to(device), labels[0].item()


def get_prediction(model, image):
    model.eval()
    with torch.no_grad():
        output = model(image)
        probs = torch.softmax(output, dim=1)
        pred = torch.argmax(probs, dim=1).item()
    return pred, probs