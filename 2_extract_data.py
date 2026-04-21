# Phase 1.5: 图像重采样、中心裁剪与张量提取
import os
import pydicom
import pandas as pd
import numpy as np
import SimpleITK as sitk
from pathlib import Path
from tqdm import tqdm

# --- 配置 ---
LOG_FILE = "./matched_pairs_log.csv"
OUTPUT_DIR = "./training_data_raw/"
TARGET_SPACING = (0.89, 0.89)  
CROP_SIZE = (192, 192)         

os.makedirs(OUTPUT_DIR, exist_ok=True)

def resample_and_crop(dicom_path):

    pixel_array = ds.pixel_array.astype(np.float32)
    

    pixel_spacing = getattr(ds, 'PixelSpacing', [1.0, 1.0])
    original_spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]), 1.0)
    
    itk_image = sitk.GetImageFromArray(pixel_array[np.newaxis, ...])
    itk_image.SetSpacing(original_spacing)
    

    original_size = itk_image.GetSize()
    new_size = [
        int(round(original_size[0] * (original_spacing[0] / TARGET_SPACING[0]))),
        int(round(original_size[1] * (original_spacing[1] / TARGET_SPACING[1]))),
        1
    ]
    
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing((TARGET_SPACING[0], TARGET_SPACING[1], 1.0))
    resample.SetSize(new_size)
    resample.SetOutputDirection(itk_image.GetDirection())
    resample.SetOutputOrigin(itk_image.GetOrigin())
    resample.SetTransform(sitk.Transform())
    resample.SetInterpolator(sitk.sitkLinear)
    resampled_image = resample.Execute(itk_image)
    

    center_x, center_y = new_size[0] // 2, new_size[1] // 2
    start_x = max(0, center_x - CROP_SIZE[0] // 2)
    start_y = max(0, center_y - CROP_SIZE[1] // 2)
    

    size_x = min(CROP_SIZE[0], new_size[0] - start_x)
    size_y = min(CROP_SIZE[1], new_size[1] - start_y)
    
    cropped_image = sitk.RegionOfInterest(resampled_image, (size_x, size_y, 1), (start_x, start_y, 0))
    array = sitk.GetArrayFromImage(cropped_image).squeeze()
    
    if array.shape != CROP_SIZE:
        pad_y = max(0, CROP_SIZE[0] - array.shape[0])
        pad_x = max(0, CROP_SIZE[1] - array.shape[1])
        array = np.pad(array, ((0, pad_y), (0, pad_x)), mode='constant', constant_values=0)
        

    if array.max() > array.min():
        array = (array - array.min()) / (array.max() - array.min() + 1e-7)
        
    return array

def extract_and_save_pairs():
    df = pd.read_csv(LOG_FILE)
    

    df = df[df['TimeError_ms'] <= 100.0]

    
    success_count = 0
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Images"):
        patient_id = row['PatientID']
        lge_path = row['LGE_FilePath']
        cine_path = row['Cine_FilePath']
        slice_loc = row['LGE_SliceLoc']
        
        try:

            lge_array = resample_and_crop(lge_path)
            cine_array = resample_and_crop(cine_path)
            

            cine_stack = np.stack([cine_array, cine_array, cine_array], axis=0)
            
            save_filename = Path(OUTPUT_DIR) / f"{patient_id}_loc{slice_loc:.1f}.npz"
            np.savez_compressed(
                save_filename, 
                cine=cine_stack.astype(np.float32), 
                lge=lge_array.astype(np.float32),
                patient_id=patient_id
            )
            success_count += 1
            
        except Exception as e:

            continue
            
if __name__ == "__main__":
    extract_and_save_pairs()
