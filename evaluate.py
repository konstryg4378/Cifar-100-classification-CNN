import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from model import CIFAR100_DeepCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762)
    )
])

testset = torchvision.datasets.CIFAR100(
    root="./data", train=False, download=False, transform=transform_test
)
testloader = DataLoader(testset, batch_size=64, shuffle=False)

model = CIFAR100_DeepCNN().to(device)
model.load_state_dict(torch.load("cifar100_deepcnn.pth", map_location=device))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print(f"Test Accuracy: {100 * correct / total:.2f}%")
