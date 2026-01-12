import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from model import CIFAR100_DeepCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CIFAR-100 test normalization
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762)
    )
])

# Load CIFAR-100
testset = torchvision.datasets.CIFAR100(
    root="./data", train=False, download=False, transform=transform_test
)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

# CIFAR-100 Superclass mapping (20 groups × 5 subclasses)
superclass_mapping = [
    [4, 30, 55, 72, 95],   # aquatic mammals
    [1, 32, 67, 73, 91],   # fish
    [54, 62, 70, 82, 92],  # flowers
    [9, 10, 16, 28, 61],   # food containers
    [0, 51, 53, 57, 83],   # fruit and vegetables
    [22, 39, 40, 86, 87],  # household electrical devices
    [5, 20, 25, 84, 94],   # household furniture
    [6, 7, 14, 18, 24],    # insects
    [3, 42, 43, 88, 97],   # large carnivores
    [12, 17, 37, 68, 76],  # large man-made outdoor things
    [23, 33, 49, 60, 71],  # large natural outdoor scenes
    [15, 19, 21, 31, 38],  # large omnivores and herbivores
    [34, 63, 64, 66, 75],  # medium-sized mammals
    [26, 45, 77, 79, 99],  # non-insect invertebrates
    [2, 11, 35, 46, 98],   # people
    [27, 29, 44, 78, 93],  # reptiles
    [36, 50, 65, 74, 80],  # small mammals
    [47, 52, 56, 59, 96],  # trees
    [8, 13, 48, 58, 90],   # vehicles 1
    [41, 69, 81, 85, 89],  # vehicles 2
]

# Reverse map: class → superclass index
class_to_super = {}
for super_id, class_list in enumerate(superclass_mapping):
    for c in class_list:
        class_to_super[c] = super_id

superclass_names = [
    "aquatic mammals", "fish", "flowers", "food containers",
    "fruit & veg", "electrical", "furniture", "insects",
    "large carnivores", "man-made", "natural scenes",
    "herbivores", "med. mammals", "non-invert.",
    "people", "reptiles", "small mammals", "trees",
    "vehicles 1", "vehicles 2"
]

# Load trained model
model = CIFAR100_DeepCNN().to(device)
model.load_state_dict(torch.load(
    "cifar100_deepcnn.pth", map_location=device))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in testloader:
        images = images.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        for t, p in zip(labels.cpu().numpy(), predicted.cpu().numpy()):
            all_labels.append(class_to_super[t])
            all_preds.append(class_to_super[p])

# Create confusion matrix (20×20)
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    cmap="Blues",
    annot=False,
    xticklabels=superclass_names,
    yticklabels=superclass_names
)
plt.xticks(rotation=45, ha="right")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()
