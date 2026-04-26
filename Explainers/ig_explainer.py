from captum.attr import IntegratedGradients

def get_ig_attribution(model, image, target_class):
    ig = IntegratedGradients(model)

    attributions = ig.attribute(
        image,
        target=target_class,
        n_steps=50
    )

    return attributions