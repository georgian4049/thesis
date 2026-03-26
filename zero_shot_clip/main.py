import torch
import clip
from torchvision.datasets import CIFAR100
from torchvision import transforms
from torch.utils.data import DataLoader

# Load the CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Define batch size
bs = 32

# Superclass mapping for CIFAR-100
cifar100_superclass_mapping = [
    "aquatic mammals", "fish", "flowers", "food containers", "fruit and vegetables",
    "household electrical devices", "household furniture", "insects", "large carnivores",
    "large man-made outdoor things", "large natural outdoor scenes", "large omnivores and herbivores",
    "medium-sized mammals", "non-insect invertebrates", "people", "reptiles", "small mammals",
    "trees", "vehicles 1", "vehicles 2"
]

def get_superclasses(class_idx):
    """Map a class index to its corresponding superclass."""
    return cifar100_superclass_mapping[class_idx // 5]

# Define the evaluation function
def evaluate_clip(dataset, hierarchical=False):
    dataloader = DataLoader(dataset, batch_size=bs, shuffle=False)
    total = 0
    correct = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)

            if hierarchical:
                text_inputs = torch.cat([
                    clip.tokenize(f"a photo of a {dataset.classes[label]}, which is a type of {get_superclasses(label)}")
                    for label in range(len(dataset.classes))
                ]).to(device)
            else:
                text_inputs = torch.cat([
                    clip.tokenize(f"a photo of a {label}")
                    for label in dataset.classes
                ]).to(device)

            # Forward pass through the model
            logits_per_image, logits_per_text = model(images, text_inputs)
            probs = logits_per_image.softmax(dim=-1).cpu().numpy()

            # Get predictions
            preds = probs.argmax(axis=-1)

            # Update counts
            total += labels.size(0)
            correct += (preds == labels.numpy()).sum()

    if total == 0:
        return 0.0
    return correct / total

# Load the CIFAR-100 dataset
cifar100 = CIFAR100(root="../data", download=True, transform=preprocess)

# Evaluate on CIFAR-100 without hierarchical information
cifar100_accuracy_no_hierarchy = evaluate_clip(cifar100, hierarchical=False)
print(f"CIFAR-100 Accuracy without hierarchical information: {cifar100_accuracy_no_hierarchy:.4f}")

# Evaluate on CIFAR-100 with hierarchical information
cifar100_accuracy_hierarchy = evaluate_clip(cifar100, hierarchical=True)
print(f"CIFAR-100 Accuracy with hierarchical information: {cifar100_accuracy_hierarchy:.4f}")

