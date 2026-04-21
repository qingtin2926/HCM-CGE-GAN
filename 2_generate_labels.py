
import os
import numpy as np
import cv2
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from tqdm import tqdm


INPUT_DIR = "./training_data_raw/"
OUTPUT_DIR = "./training_data_labeled/"
os.makedirs(OUTPUT_DIR, exist_ok=True)


CENTER = (96, 96)
BLOOD_POOL_RADIUS = 15   
MYO_INNER_RADIUS = 20    
MYO_OUTER_RADIUS = 45    

def create_geometric_masks(shape=(192, 192)):

    bp_mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(bp_mask, CENTER, BLOOD_POOL_RADIUS, 1, -1)
    
    myo_mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(myo_mask, CENTER, MYO_OUTER_RADIUS, 1, -1)
    cv2.circle(myo_mask, CENTER, MYO_INNER_RADIUS, 0, -1)
    
    return bp_mask, myo_mask

def process_phase2():
    npz_files = list(Path(INPUT_DIR).glob("*.npz"))

    
    bp_mask, myo_mask = create_geometric_masks()
    
    dataset_info = []
    

    for f in tqdm(npz_files, desc="提取血池信号"):
        data = np.load(f)
        lge = data['lge']
        
        bp_intensity = lge[bp_mask == 1].mean()
        dataset_info.append({
            'file_path': f,
            'patient_id': str(data['patient_id']),
            'bp_intensity': bp_intensity
        })



    intensities = np.array([item['bp_intensity'] for item in dataset_info]).reshape(-1, 1)
    

    kmeans = KMeans(n_clusters=5) 
    labels = kmeans.fit_predict(intensities)
    
    centers = kmeans.cluster_centers_.flatten()
    sorted_idx = np.argsort(centers)
    label_mapping = {old_lbl: new_lbl for new_lbl, old_lbl in enumerate(sorted_idx)}
    

    
    for i, info in tqdm(enumerate(dataset_info), total=len(dataset_info), desc="生成伪标签并保存"):
        f_path = info['file_path']
        class_id = label_mapping[labels[i]]
        
        data = np.load(f_path)
        cine = data['cine']
        lge = data['lge']
        patient_id = data['patient_id']
        

        myo_pixels = lge[myo_mask == 1].reshape(-1, 1)
        
        pseudo_mask = np.zeros_like(lge)
        

        if len(myo_pixels) > 50:

            gmm = GaussianMixture(n_components=2, covariance_type='tied')
            gmm.fit(myo_pixels)
            

            fibrosis_cluster = np.argmax(gmm.means_)
            predictions = gmm.predict(myo_pixels)
            

            pseudo_mask[myo_mask == 1] = (predictions == fibrosis_cluster).astype(np.float32)
        

        save_path = Path(OUTPUT_DIR) / f_path.name
        np.savez_compressed(
            save_path,
            cine=cine,                 
            lge=lge,                  
            class_id=class_id,        
            pseudo_mask=pseudo_mask,  
            patient_id=patient_id
        )


if __name__ == "__main__":
    process_phase2()
