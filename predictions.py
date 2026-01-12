import torch
import torchvision
import torchvision.transforms as transforms
from model import CIFAR100_DeepCNN
import matplotlib.pyplot as plt
import numpy as np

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
testloader = torch.utils.data.DataLoader(testset, batch_size=1, shuffle=False)

classes = testset.classes

model = CIFAR100_DeepCNN().to(device)
model.load_state_dict(torch.load("cifar100_deepcnn.pth"))
model.eval()

correct_examples = []
wrong_examples = []

with torch.no_grad():
    for img, label in testloader:
        img = img.to(device)
        output = model(img)
        _, pred = torch.max(output, 1)

        if pred == label.to(device):
            correct_examples.append((img.cpu(), int(label), int(pred)))
        else:
            wrong_examples.append((img.cpu(), int(label), int(pred)))

        if len(correct_examples) >= 10 and len(wrong_examples) >= 10:
            break

print("Collected:", len(correct_examples),
      "correct,", len(wrong_examples), "wrong")


def show_example(img, true_label, pred_label):
    mean = np.array([0.5071, 0.4865, 0.4409])
    std = np.array([0.2673, 0.2564, 0.2762])

    img = img.numpy().transpose((1, 2, 0))
    img = std * img + mean
    img = np.clip(img, 0, 1)

    plt.imshow(img)
    plt.title(f"True: {classes[true_label]}   Pred: {classes[pred_label]}")
    plt.axis('off')
    plt.show()


print("Correct predictions:")
for img, t, p in correct_examples[:5]:
    show_example(img[0], t, p)

print("Wrong predictions:")
for img, t, p in wrong_examples[:5]:
    show_example(img[0], t, p)
