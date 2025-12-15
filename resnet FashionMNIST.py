import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torch import nn
from torchvision.transforms import ToTensor, Lambda
import matplotlib.pyplot as plt
from torchvision import datasets, models, transforms
import time

from tqdm import tqdm # This is a library that implements loading bars
import sys
import os

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"

data_transform=transforms.Compose([
    transforms.Resize((32,32)),
    transforms.Grayscale(3),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
train_data=datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform =data_transform

)

test_data = datasets.FashionMNIST(
  root="data",
  train=False,
  download=True,
  transform =data_transform

)

#pasirenkam bazines reiksmes
img_size=28
patch_size=4
in_channels=1
embed_dim=64
#data
batch_size=128

train_dataloader=DataLoader(
    train_data,
    batch_size=batch_size,
    shuffle=True
)

test_dataloader=DataLoader(test_data, batch_size=batch_size, shuffle=False)

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss=0.0

    for imgs, labels in loader:
        imgs, labels=imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits=model(imgs)
        loss=criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()*imgs.size(0)

    return total_loss/ len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            preds = model(imgs).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return correct / total

num_classes=10

model=models.resnet18(weights='DEFAULT')
model.fc=nn.Linear(model.fc.in_features, num_classes)
model=model.to(device)

optimizer=torch.optim.AdamW(model.parameters(), lr=3e-4)
criterion=nn.CrossEntropyLoss()

#issaugosim modeli
def save_checkpoint(epoch, model, optimizer, loss, path="checkpoint.pth"):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)

epochs=1
save_path="saves/best_resnet_FashionMNIST.pth"

#jei esam issaugoje versija
start_epoch = 1
if os.path.exists(save_path):
    checkpoint = torch.load(save_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    #atnaujinam geriausia acc
    best_acc=evaluate(model,test_dataloader, device)
    print(f"Resumed from epoch {checkpoint['epoch']} | Acc: {best_acc}")

#atnaujinam geriausia acc
best_acc=evaluate(model,test_dataloader, device)

for epoch in range(start_epoch,start_epoch+epochs):
    t0=time.time()
    loss=train_one_epoch(model, train_dataloader, optimizer, criterion, device)
    acc=evaluate(model, test_dataloader, device)
    t1=time.time()

    save_checkpoint(epoch, model, optimizer, loss, path=f"saves/resnet_FashionMNIST_epoch_{epoch}.pth")

    if acc>best_acc:
            best_acc=acc
            save_checkpoint(epoch, model, optimizer, loss, save_path)
            print("New best found!")

    print(
        f"Epoch {epoch:02d} |"
        f"Loss: {loss:.4f} |"
        f"Test Acc: {acc:.4f} |"
        f"Time: {t1-t0:.1f}s"
    )

with torch.no_grad():
  y_pred = torch.tensor([])
  y_true = torch.tensor([])
  for X, y in test_dataloader:
    X, y = X.to(device), y.to(device)
    y_pred = torch.cat((y_pred, model(X).argmax(dim=1)))
    y_true = torch.cat((y_true,y))
  print(classification_report(y_true.cpu().numpy(), y_pred.cpu().numpy(), target_names=test_data.classes))