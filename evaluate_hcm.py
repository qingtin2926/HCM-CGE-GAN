import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 导入生成器
from models.generator import Generator


PROJECT_ROOT = ""
DATA_DIR = os.path.join(PROJECT_ROOT, "training_data_labeled/")
WEIGHT_PATH = os.path.join(PROJECT_ROOT, "checkpoints_hcm/hcm_generator_e200.ckpt")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "evaluation_results/")

os.makedirs(OUTPUT_DIR, exist_ok=True)
DEVICE = torch.device("cpu") 

def calculate_dice(mask1, mask2):

    intersection = np.sum(mask1 * mask2)
    return (2. * intersection) / (np.sum(mask1) + np.sum(mask2) + 1e-7)

def fwhm_segmentation(image):
 
    if image.max() == image.min():
        return np.zeros_like(image)
    norm_img = (image - image.min()) / (image.max() - image.min() + 1e-7)
    threshold = 0.5  
    return (norm_img > threshold).astype(np.float32)

def main():

    if not os.path.exists(WEIGHT_PATH):
        print(f"❌ 找不到权重文件: {WEIGHT_PATH}")
        return
        

    model = Generator(image_size=192).to(DEVICE)

    checkpoint = torch.load(WEIGHT_PATH, map_location=DEVICE)

    if 'netG_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['netG_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()


    npz_files = list(Path(DATA_DIR).glob("*.npz"))
    all_metrics = []
    
    with torch.no_grad():
        for i, file_path in enumerate(tqdm(npz_files, desc="Processing Samples")):
            data = np.load(file_path)
            patient_id = str(data['patient_id'])
            cine_np = data['cine']
            lge_real = data['lge']
            pseudo_mask = data['pseudo_mask']
            class_id_val = data['class_id']
            
            cine4d = torch.from_numpy(cine_np).unsqueeze(0).unsqueeze(0).to(DEVICE)
            closest_cine = torch.from_numpy(cine_np[1]).unsqueeze(0).unsqueeze(0).to(DEVICE)
            class_id = torch.tensor([class_id_val], dtype=torch.long).to(DEVICE)
            
            cge_tensor, _ = model(closest_cine, cine4d, class_id=class_id)
            cge_fake = cge_tensor.squeeze().cpu().numpy()
            

            if cge_fake.max() > cge_fake.min():
                cge_fake_norm = (cge_fake - cge_fake.min()) / (cge_fake.max() - cge_fake.min())
            else:
                cge_fake_norm = cge_fake
                
            if lge_real.max() > lge_real.min():
                lge_real_norm = (lge_real - lge_real.min()) / (lge_real.max() - lge_real.min())
            else:
                lge_real_norm = lge_real

            current_psnr = psnr(lge_real_norm, cge_fake_norm, data_range=1.0)
            current_ssim = ssim(lge_real_norm, cge_fake_norm, data_range=1.0)
            

            cge_scar_mask = fwhm_segmentation(cge_fake)
            current_dice = calculate_dice(pseudo_mask, cge_scar_mask)
            
            cge_scar_percent = (np.sum(cge_scar_mask) / cge_scar_mask.size) * 100
            real_scar_percent = (np.sum(pseudo_mask) / pseudo_mask.size) * 100
            
            all_metrics.append({
                'PatientID': patient_id,
                'Class_ID': class_id_val,
                'PSNR': current_psnr,
                'SSIM': current_ssim,
                'Dice': current_dice,
                'CGE_ScarSize_Percent': cge_scar_percent,
                'Real_ScarSize_Percent': real_scar_percent
            })
            
            if i < 20:
                plt.figure(figsize=(16, 4))
                
                plt.subplot(1, 4, 1)
                plt.title("Source Cine (Non-contrast)")
                plt.imshow(cine_np[1], cmap='gray')
                plt.axis('off')
                
                plt.subplot(1, 4, 2)
                plt.title(f"Generated CGE (Class {class_id_val})")
                plt.imshow(cge_fake, cmap='gray')
                plt.axis('off')
                
                plt.subplot(1, 4, 3)
                plt.title("Real LGE")
                plt.imshow(lge_real, cmap='gray')
                plt.axis('off')
                
                plt.subplot(1, 4, 4)
                plt.title("GT Pseudo Fibrosis Mask")
                plt.imshow(pseudo_mask, cmap='hot')
                plt.axis('off')
                
                plt.tight_layout()
                vis_path = os.path.join(OUTPUT_DIR, f"{patient_id}_comparison.png")
                plt.savefig(vis_path, dpi=150)
                plt.close()


    df = pd.DataFrame(all_metrics)
    csv_path = os.path.join(OUTPUT_DIR, "hcm_cge_evaluation_metrics.csv")
    df.to_csv(csv_path, index=False)
   

if __name__ == "__main__":
    main()