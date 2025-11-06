"""fl-app: A Flower / PyTorch app."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import Compose, Normalize, ToTensor
from medmnist import DermaMNIST
import numpy as np


class Net(nn.Module):
    """Model (CNN adapted for DermaMNIST)"""

    def __init__(self):
        super(Net, self).__init__()
        # First conv layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # Added padding
        self.bn1 = nn.BatchNorm2d(32)
        # Second conv layer
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)  # Added padding
        self.bn2 = nn.BatchNorm2d(64)
        # Third conv layer
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)  # Added padding
        self.bn3 = nn.BatchNorm2d(64)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        # Calculate the correct size for the fully connected layer
        # DermaMNIST images are 28x28x3
        # After 3 conv layers with padding and 2 max poolings:
        # 28 -> 14 -> 7
        # So final feature map will be 7x7x64
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 7)  # 7 classes in DermaMNIST

    def forward(self, x):
        # First conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)
        
        # Third conv block
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        
        x = self.dropout(x)
        # Flatten the feature maps
        x = x.view(-1, 64 * 7 * 7)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


pytorch_transforms = Compose([
    ToTensor(),
    Normalize(mean=[.5], std=[.5])
])

train_dataset = None
test_dataset = None

def load_data(partition_id: int, num_partitions: int):
    """Load partition DermaMNIST data."""
    global train_dataset, test_dataset
    
    # Only initialize datasets once
    if train_dataset is None:
        data_flag = 'dermamnist'
        download = True
        train_dataset = DermaMNIST(split='train', download=download, transform=pytorch_transforms)
        test_dataset = DermaMNIST(split='test', download=download, transform=pytorch_transforms)

    # Calculate partition size and indices
    n_train = len(train_dataset)
    partition_size = n_train // num_partitions
    partition_start = partition_id * partition_size
    partition_end = partition_start + partition_size

    # Create partition indices
    indices = list(range(n_train))
    np.random.shuffle(indices)
    partition_indices = indices[partition_start:partition_end]

    # Create partition subset
    train_partition = Subset(train_dataset, partition_indices)
    
    # Split partition into train/test (80/20)
    train_size = int(0.8 * len(partition_indices))
    train_indices = partition_indices[:train_size]
    test_indices = partition_indices[train_size:]
    
    train_subset = Subset(train_dataset, train_indices)
    test_subset = Subset(train_dataset, test_indices)

    # Create data loaders with GPU optimizations
    trainloader = DataLoader(
        train_subset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    testloader = DataLoader(
        test_subset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    return trainloader, testloader


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    torch.backends.cudnn.benchmark = True  # Enable cuDNN auto-tuner
    
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    scaler = torch.amp.GradScaler('cuda' if torch.cuda.is_available() else 'cpu')
    
    net.train()
    running_loss = 0.0
    
    for _ in range(epochs):
        for images, labels in trainloader:  # Changed from batch["img"] to direct unpacking
            images = images.to(device, non_blocking=True)
            labels = labels.squeeze().long().to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                outputs = net(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            running_loss += loss.item()
            
            # Clear cache periodically
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss().to(device)
    correct, total_loss = 0, 0.0
    
    with torch.no_grad(), torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
        for images, labels in testloader:  # Changed from batch["img"] to direct unpacking
            images = images.to(device, non_blocking=True)
            labels = labels.squeeze().long().to(device, non_blocking=True)
            
            outputs = net(images)
            total_loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    
    accuracy = correct / len(testloader.dataset)
    avg_loss = total_loss / len(testloader)
    return avg_loss, accuracy
