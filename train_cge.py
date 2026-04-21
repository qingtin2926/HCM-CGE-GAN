import os
import time
import random
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torchvision import models
import sys

from models.generator import Generator


torch.set_num_threads(36)


current_time_seed = int(time.time() * 1000) % (2**32 - 1)
random.seed(current_time_seed)
np.random.seed(current_time_seed)
torch.manual_seed(current_time_seed)


PROJECT_ROOT = ""
DATA_DIR = os.path.join(PROJECT_ROOT, "training_data_labeled/")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints_hcm/")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 2      
EPOCHS = 200
LR_G = 2e-4
LR_D = 2e-4
DEVICE = torch.device("cpu") 


class HCMDataset(Dataset):
    def __init__(self, data_dir):
        self.files = list(Path(data_dir).glob("*.npz"))
        if len(self.files) == 0:
            sys.exit(1)
            
    def __len__(self): 
        return len(self.files)
        
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        
        cine_np = data['cine']
        cine4d = torch.from_numpy(cine_np).unsqueeze(0).unsqueeze(0) 
        
        closest_cine = torch.from_numpy(cine_np[1]).unsqueeze(0)

        lge = torch.from_numpy(data['lge']).unsqueeze(0)
        class_id = torch.tensor(data['class_id'], dtype=torch.long)
        
        return closest_cine, cine4d, lge, class_id


class ProjectionDiscriminator(nn.Module):
    def __init__(self, in_channels=1, num_classes=5, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_channels, ndf, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            nn.utils.spectral_norm(nn.Conv2d(ndf, ndf*2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            nn.utils.spectral_norm(nn.Conv2d(ndf*2, ndf*4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            nn.utils.spectral_norm(nn.Conv2d(ndf*4, ndf*8, 4, 2, 1)), nn.LeakyReLU(0.2, True),
        )
        self.fc = nn.utils.spectral_norm(nn.Linear(ndf*8, 1))
        self.embed = nn.utils.spectral_norm(nn.Embedding(num_classes, ndf*8))

    def forward(self, x, class_id):
        feat = self.net(x)
        feat = torch.sum(feat, dim=[2, 3]) 
        out = self.fc(feat)
        

        embed = self.embed(class_id)
        proj = torch.sum(feat * embed, dim=1, keepdim=True)
        return out + proj


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1).features
        self.blocks = nn.ModuleList([
            vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23] 
        ]).to(DEVICE).eval()
        for param in self.parameters():
            param.requires_grad = False
            
    def forward(self, x, y):
        x_3c = x.repeat(1, 3, 1, 1)
        y_3c = y.repeat(1, 3, 1, 1)
        loss = 0.0
        for block in self.blocks:
            x_3c = block(x_3c)
            y_3c = block(y_3c)
            loss += F.l1_loss(x_3c, y_3c)
        return loss


def train():
    dataset = HCMDataset(DATA_DIR)
    print(f"✅ 成功找到 {len(dataset)} 个样本，开始加载内存...")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, drop_last=True)
    

    netG = Generator(image_size=192).to(DEVICE)
    netD = ProjectionDiscriminator().to(DEVICE)
    
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    criterion_Perceptual = PerceptualLoss()
    

    optimizer_G = optim.Adam(netG.parameters(), lr=LR_G, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(netD.parameters(), lr=LR_D, betas=(0.5, 0.999))
    

    LAMBDA_L1 = 100.0
    LAMBDA_PERCEPTUAL = 20.0 
    
    for epoch in range(1, EPOCHS + 1):
        pbar = tqdm(dataloader, desc=f"Epoch [{epoch}/{EPOCHS}]")
        loss_G_epoch, loss_D_epoch = 0.0, 0.0
        
        for batch in pbar:
            closest_cine, cine4d, lge, class_id = [x.to(DEVICE) for x in batch]
            
            optimizer_D.zero_grad()
            
            fake_lge, _ = netG(closest_cine, cine4d, class_id=class_id)
            
            pred_real = netD(lge, class_id)
            pred_fake = netD(fake_lge.detach(), class_id)
            
            loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))
            loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            
            loss_D.backward()
            optimizer_D.step()
            
            optimizer_G.zero_grad()
            
            pred_fake_G = netD(fake_lge, class_id)
            
            loss_G_GAN = criterion_GAN(pred_fake_G, torch.ones_like(pred_fake_G))
            loss_G_L1 = criterion_L1(fake_lge, lge) * LAMBDA_L1
            loss_G_Perceptual = criterion_Perceptual(fake_lge, lge) * LAMBDA_PERCEPTUAL
            
            loss_G = loss_G_GAN + loss_G_L1 + loss_G_Perceptual
            
            loss_G.backward()
            optimizer_G.step()
            
            loss_G_epoch += loss_G.item()
            loss_D_epoch += loss_D.item()
            
            pbar.set_postfix({
                "D_loss": f"{loss_D.item():.4f}", 
                "G_loss": f"{loss_G.item():.4f}", 
                "L1": f"{loss_G_L1.item():.4f}"
            })
            
        print(f"Epoch [{epoch}/{EPOCHS}] Average Loss - G: {loss_G_epoch/len(dataloader):.4f}, D: {loss_D_epoch/len(dataloader):.4f}")
        
        if epoch % 10 == 0 or epoch == EPOCHS:
            save_path = Path(CHECKPOINT_DIR) / f"hcm_generator_e{epoch}.ckpt"
            torch.save(netG.state_dict(), save_path)

if __name__ == "__main__":
    train()