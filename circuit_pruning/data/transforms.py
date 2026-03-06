"""Standard image transforms for ViT-B/16 input (224×224, ImageNet normalization)."""
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

VIT_INPUT_SIZE = 224


def get_train_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((VIT_INPUT_SIZE, VIT_INPUT_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Deterministic center-crop pipeline for validation/test/patching."""
    return transforms.Compose(
        [
            transforms.Resize((VIT_INPUT_SIZE, VIT_INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_patching_transform() -> transforms.Compose:
    """Same as eval but returns PIL-compatible resized tensor (no random ops)."""
    return get_eval_transform()
