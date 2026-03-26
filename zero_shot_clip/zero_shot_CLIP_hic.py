# Install required libraries
import clip
import torch
from torchvision.datasets import CIFAR100
from torchvision import transforms
from tqdm import tqdm

# Load CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# Load CIFAR-100 dataset
cifar100 = CIFAR100(root='./data', download=True, train=False)
print("=--------")
# print(cifar100['labels'])

# CIFAR-100 hierarchical structure
coarse_labels = [
    "aquatic mammals", "fish", "flowers", "food containers", "fruit and vegetables", 
    "household electrical devices", "household furniture", "insects", "large carnivores", 
    "large man-made outdoor things", "large natural outdoor scenes", "large omnivores and herbivores", 
    "medium-sized mammals", "non-insect invertebrates", "people", "reptiles", 
    "small mammals", "trees", "vehicles 1", "vehicles 2"
]

# Mapping of CIFAR-100 fine-grained labels to coarse labels (as per CIFAR-100 structure)
fine_to_coarse = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13
]

# CIFAR-100 fine-grained labels
fine_labels = cifar100.classes

# Generate hierarchical prompts for all classes
prompts = [f"A photo of a {coarse_labels[fine_to_coarse[i]]}, specifically a {fine_labels[i]}." for i in range(100)]
text_inputs = clip.tokenize(prompts).to(device)

# Preprocess images
transform = transforms.Compose([preprocess])

# Initialize counters
correct = 0

# Evaluate on the entire dataset
for i, (image, true_label) in enumerate(tqdm(cifar100, desc="Processing images")):
    # Encode image
    image_input = transform(image).unsqueeze(0).to(device)
    
    # Run through CLIP model
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_inputs)

        # Calculate cosine similarity and find best match
        similarity = (image_features @ text_features.T).squeeze(0)
        predicted_label = similarity.argmax().item()
        
        # Check if prediction is correct
        if predicted_label == true_label:
            correct += 1

# Calculate accuracy
accuracy = correct / len(cifar100)
print(f"Zero-shot classification accuracy on CIFAR-100: {accuracy * 100:.2f}%")
