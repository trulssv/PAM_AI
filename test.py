import torch
import torchvision
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


transform = torchvision.transforms.ToTensor()




train_dataset = MNIST(root='./data', train=True, transform=transform, download=True)

print(len(train_dataset))
print(train_dataset[0])