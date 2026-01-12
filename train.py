import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from model import CIFAR100_DeepCNN
import time
from torch.optim.lr_scheduler import CosineAnnealingLR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Stronger augmentation
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762)
    )
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5071, 0.4865, 0.4409),
        (0.2673, 0.2564, 0.2762)
    )
])

trainset = torchvision.datasets.CIFAR100(
    root="./data", train=True, download=True, transform=transform_train)
trainloader = DataLoader(trainset, batch_size=128, shuffle=True)

testset = torchvision.datasets.CIFAR100(
    root="./data", train=False, download=True, transform=transform_test)
testloader = DataLoader(testset, batch_size=128, shuffle=False)

model = CIFAR100_DeepCNN().to(device)

criterion = torch.nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(),
                      lr=0.1, momentum=0.9, weight_decay=5e-4)

scheduler = CosineAnnealingLR(optimizer, T_max=80)

EPOCHS = 80
start = time.time()

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    scheduler.step()
    print(
        f"Epoch {epoch+1}/{EPOCHS} | Loss: {running_loss/len(trainloader):.4f} | LR: {scheduler.get_last_lr()[0]:.5f}")

torch.save(model.state_dict(), "cifar100_deepcnn.pth")
print("Training finished in", time.time() - start, "seconds")
