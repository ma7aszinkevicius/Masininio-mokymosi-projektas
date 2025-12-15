import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
from torchvision.transforms import ToTensor, Lambda
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import time

import sys
import os

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report


device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"


train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.1
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    ),
])

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    ),
])


#CIFAR10 data
train_data=datasets.CIFAR10(
    root="data",
    train=True,
    download=True,
    transform=train_transform
)

test_data = datasets.CIFAR10(
  root="data",
  train=False,
  download=True,
  transform=test_transform
)

#norim pamatyti paveiksliuka train_data[#paveiksliuko_sk][0(nes 1 bus klase)]
def show(img):
    npimg=img.numpy()
    plt.imshow(np.transpose(npimg, (1,2,0)))
    plt.axis("off")

#norim paversti paveiksliukus "patchais"
class PatchEmbedding(nn.Module):
    def __init__(self, img_size:int, patch_size: int, in_channels: int, embed_dim: int):
        super().__init__()
        assert img_size % patch_size ==0
        self.num_patches = (img_size//patch_size)**2
        self.patch_size=patch_size
        self.proj=nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    #mes passinsim x su dimensijom (N,C,H,W)=(paveiksliuku sk, spalvos (3 spalvotiems, 1 nespalvotiems), aukstis, ilgis)
    def forward(self, x):
        x=self.proj(x) #x(N,embed_dim,H/patch_size,W/patch_size)
        x=x.flatten(2) #x(N,embed_dim, num_patches), nes H/patch_size*W/patch_size=num_patches
        x=x.transpose(1,2) #x(N, num_patches, embed_dim)
        return x

#pasirenkam bazines reiksmes
img_size=32
patch_size=4
in_channels=3
embed_dim=128

#Rasome transformeri

class TransformerModel(nn.Module):
    def __init__(self,
                 img_size: int = 32,
                 patch_size: int = 4,
                 in_channels: int = 3,
                 num_classes: int = 10,
                 embed_dim: int = 128,
                 depth: int = 6, 
                 num_heads: int = 4,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.1):
        #depth = L is straipsnio
        super().__init__()
        self.patch_embed=PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches=self.patch_embed.num_patches
        self.token=nn.Parameter(torch.zeros(1,1,embed_dim)) #0 token'as
        self.pos_embed=nn.Parameter(torch.zeros(1, num_patches+1, embed_dim)) #duosim pozicijas embeddingams
        self.pos_drop=nn.Dropout(p=dropout)

        encoder_layer=nn.TransformerEncoderLayer(d_model=embed_dim,
                                                 nhead=num_heads,
                                                 dim_feedforward=int(embed_dim * mlp_ratio),
                                                 dropout=dropout,
                                                 activation='gelu',
                                                 batch_first=True)
        self.transformer=nn.TransformerEncoder(encoder_layer, num_layers=depth) #visi zingsniai is "transformer encoder" diagramos straipsnyje

        self.norm=nn.LayerNorm(embed_dim)
        self.head=nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.token, std=0.02)
        self.apply(self._init_weights)

    #pradedam su atsitiktiniais svoriais, 0 bias
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight) 
 
    #x bus formoje (N, C,H,W)
    def forward(self, x):
        N=x.shape[0] #istraukiam N
        x=self.patch_embed(x) #padarom patchus (N,num_patches,embed_dim)
        tokens=self.token.expand(N,-1,-1) # nulinis tokenas (N,1,embed_dim)
        x=torch.cat((tokens,x),dim=1) #pridedam nulini tokena x(N,num_patches+1,embed_dim)
        x=x+self.pos_embed #pridedam embeddingus, kurie treniruosis
        x=self.pos_drop(x) #nunulinam dali elementu

        x=self.transformer(x) #padarom transformerio zingsni
        cls_out=x[:,0] #nulinis tokenas reprezentuoja paveiksliuka
        cls_out=self.norm(cls_out) #normalizuojam vektoriu
        logits=self.head(cls_out) #(N, num_classes) gaunam klasiu spejimus
        return logits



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


model=TransformerModel(
    img_size=32,
    patch_size=4,
    embed_dim=128,
    depth=6,
    num_heads=4
).to(device)

optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion=nn.CrossEntropyLoss(label_smoothing=0.1)


#issaugosim modeli
def save_checkpoint(epoch, model, optimizer, loss, path="checkpoint.pth"):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "loss": loss,
    }, path)

epochs=0
save_path="saves/improved_best_CIFAR10.pth"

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

    save_checkpoint(epoch, model, optimizer, loss, path=f"saves/improved_CIFAR10_epoch_{epoch}.pth")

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

