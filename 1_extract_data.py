#Phase 1: Cine-LGE 自动化元数据配对
import os
import pydicom
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# --- 全局配置 ---
ROOT_DIR = ""
OUTPUT_LOG = "./matched_pairs_log.csv"


CINE_KEYWORDS = ['cine', 'fisp', 'bssfp', 'trufi', 'sax']
LGE_KEYWORDS = ['de', 'lge', 'psir', 'enhancement']
EXCLUDE_KEYWORDS = ['2ch', '3ch', '4ch', 'chamber', 'long']

def identify_sequence(description):
    desc = str(description).lower()
    if any(k in desc for k in EXCLUDE_KEYWORDS):
        return 'Other'
    if any(k in desc for k in LGE_KEYWORDS):
        return 'LGE'
    if any(k in desc for k in CINE_KEYWORDS):
        return 'Cine'
    return 'Other'

def scan_and_pair_patient(patient_dir):
    patient_id = patient_dir.name
    dicom_info = []

    for root, _, files in os.walk(patient_dir):
        for file in files:
            file_path = Path(root) / file
            try:
                ds = pydicom.dcmread(file_path, stop_before_pixels=True)
                
                seq_type = identify_sequence(ds.get('SeriesDescription', ''))
                if seq_type == 'Other':
                    continue
                    
                dicom_info.append({
                    'PatientID': patient_id,
                    'FilePath': str(file_path),
                    'SeriesUID': ds.get('SeriesInstanceUID', ''),
                    'SeriesDesc': ds.get('SeriesDescription', ''),
                    'SeqType': seq_type,
                    'SliceLocation': float(ds.get('SliceLocation', ds.get('ImagePositionPatient', [0,0,0])[2])),
                    'TriggerTime': float(ds.get('TriggerTime', 0)),
                    'InstanceNumber': int(ds.get('InstanceNumber', 0))
                })
            except Exception:
                continue

    df = pd.DataFrame(dicom_info)
    if df.empty:
        return []

    matched_pairs = []
    
    lge_slices = df[df['SeqType'] == 'LGE']
    cine_slices = df[df['SeqType'] == 'Cine']

    if lge_slices.empty or cine_slices.empty:
        return []

    unique_lge_locations = lge_slices['SliceLocation'].unique()

    for lge_loc in unique_lge_locations:
        current_lge = lge_slices[lge_slices['SliceLocation'] == lge_loc].iloc[0]
        

        cine_slices['Distance'] = np.abs(cine_slices['SliceLocation'] - lge_loc)
        spatial_matched_cine = cine_slices[cine_slices['Distance'] <= 4.0]
        
        if spatial_matched_cine.empty:
            continue
            
        lge_trigger = current_lge['TriggerTime']
        spatial_matched_cine['TimeDiff'] = np.abs(spatial_matched_cine['TriggerTime'] - lge_trigger)
        
        best_cine_match = spatial_matched_cine.loc[spatial_matched_cine['TimeDiff'].idxmin()]
        
        matched_pairs.append({
            'PatientID': patient_id,
            'LGE_FilePath': current_lge['FilePath'],
            'Cine_FilePath': best_cine_match['FilePath'],
            'LGE_SliceLoc': lge_loc,
            'Cine_SliceLoc': best_cine_match['SliceLocation'],
            'SpatialError_mm': best_cine_match['Distance'],
            'LGE_TriggerTime': lge_trigger,
            'Cine_TriggerTime': best_cine_match['TriggerTime'],
            'TimeError_ms': best_cine_match['TimeDiff'],
            'LGE_Desc': current_lge['SeriesDesc'],
            'Cine_Desc': best_cine_match['SeriesDesc']
        })

    return matched_pairs

def main():
    patient_dirs = [d for d in Path(ROOT_DIR).iterdir() if d.is_dir()]
    
    all_matched_pairs = []
    

    for p_dir in tqdm(patient_dirs, desc="Processing Patients"):
        pairs = scan_and_pair_patient(p_dir)
        all_matched_pairs.extend(pairs)
        
    df_results = pd.DataFrame(all_matched_pairs)
    df_results.to_csv(OUTPUT_LOG, index=False)
    

if __name__ == "__main__":
    main()
