import os
import random
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from scipy.ndimage import rotate, zoom, shift, map_coordinates
from tqdm import tqdm

class MedicalImageDataset(Dataset):
    def __init__(self, mri_paths, pet_paths, augment=False):
        self.mri_paths = mri_paths
        self.pet_paths = pet_paths
        self.augment = augment
        

        assert len(self.mri_paths) == len(self.pet_paths), "Number of MRI and PET images is not matched"
        
    def __len__(self):
        return len(self.mri_paths)

    def apply_shift_transform(self, img, shift_i, shift_j, shift_z):

        d, h, w = img.shape
        

        transformed = np.zeros_like(img)
        

        src_start_i = max(0, -shift_i)
        src_end_i = min(d, d - shift_i)
        src_start_j = max(0, -shift_j)
        src_end_j = min(h, h - shift_j)
        src_start_z = max(0, -shift_z)
        src_end_z = min(w, w - shift_z)
        
        dst_start_i = max(0, shift_i)
        dst_end_i = min(d, d + shift_i)
        dst_start_j = max(0, shift_j)
        dst_end_j = min(h, h + shift_j)
        dst_start_z = max(0, shift_z)
        dst_end_z = min(w, w + shift_z)
        

        transformed[dst_start_i:dst_end_i, dst_start_j:dst_end_j, dst_start_z:dst_end_z] = \
            img[src_start_i:src_end_i, src_start_j:src_end_j, src_start_z:src_end_z]
            
        return transformed

    def __getitem__(self, idx):

        mri_img = nib.load(self.mri_paths[idx]).get_fdata()
        pet_img = nib.load(self.pet_paths[idx]).get_fdata()

     
        mri_min = mri_img.min()
        mri_max = mri_img.max()
        if mri_max - mri_min > 1e-6:  
            mri_img = (mri_img - mri_min) / (mri_max - mri_min)
        else:
            mri_img = np.zeros_like(mri_img)  
        

        pet_min_orig = pet_img.min()
        pet_max_orig = pet_img.max()

    
        if self.augment:
          
            seed = random.randint(0, 100000)
            
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                
                
                shift_i = torch.randint(-2, 3, (1,)).item()
                shift_j = torch.randint(-2, 3, (1,)).item()
                shift_z = torch.randint(-2, 3, (1,)).item()
                
            
                mri_img = self.apply_shift_transform(mri_img, shift_i, shift_j, shift_z)
                pet_img = self.apply_shift_transform(pet_img, shift_i, shift_j, shift_z)

       
        mri_img = torch.tensor(mri_img, dtype=torch.float32).unsqueeze(0)
        pet_img = torch.tensor(pet_img, dtype=torch.float32).unsqueeze(0)
        
       
        filename = os.path.splitext(os.path.basename(self.pet_paths[idx]))[0]
        
        return {
            'MRI': mri_img,  
            'PET': pet_img,  
            'MRI_path': self.mri_paths[idx], 
            'PET_path': self.pet_paths[idx],
            'filename': filename,
            'pet_min_orig': torch.tensor(pet_min_orig, dtype=torch.float32),
            'pet_max_orig': torch.tensor(pet_max_orig, dtype=torch.float32),
            'pet_min_pop': torch.tensor(pet_min_orig, dtype=torch.float32),
            'pet_p995_pop': torch.tensor(pet_max_orig, dtype=torch.float32)
        }

def get_train_val_test_loaders(
    data_dir, batch_size=4, val_size=0.1, test_size=0.2, 
    shuffle=True, num_workers=4, pin_memory=True
):

    mri_dir = os.path.join(data_dir, 'T1')
    pet_dir = os.path.join(data_dir, 'sSUVR')
    

    if not os.path.exists(mri_dir):
        raise ValueError(f"MRI directory {mri_dir} is not exist")
    
    if not os.path.exists(pet_dir):
        raise ValueError(f"PET directory {pet_dir} is not exist")
    

    all_mri_paths = sorted([
        os.path.join(mri_dir, f) 
        for f in os.listdir(mri_dir) 
        if f.endswith('.nii') or f.endswith('.nii.gz')
    ])
    
    all_pet_paths = sorted([
        os.path.join(pet_dir, f) 
        for f in os.listdir(pet_dir) 
        if f.endswith('.nii') or f.endswith('.nii.gz')
    ])
    

    if len(all_mri_paths) == 0:
        raise ValueError(f"No MRI data in {mri_dir}")
    
    if len(all_pet_paths) == 0:
        raise ValueError(f"No PET data in {pet_dir}")
    
    if len(all_mri_paths) != len(all_pet_paths):
        raise ValueError(f"Number of MRI data ({len(all_mri_paths)}) and number of PET data ({len(all_pet_paths)}) is not matched")
    

    total_samples = len(all_mri_paths)
    required_samples = 1 / (1 - val_size - test_size)
    
    if total_samples < required_samples:
        raise ValueError(
            f"Insufficient data to split into training:validation:test sets in a {1-val_size-test_size:.0%}:{val_size:.0%}:{test_size:.0%} "
            f"ratio. A minimum of {int(required_samples)} samples is required,"
            f"but only {total_samples} were found."
        )
    

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        all_mri_paths, all_pet_paths, test_size=test_size, random_state=42, shuffle=True
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_size/(1-test_size), random_state=42, shuffle=True
    )
    

    train_dataset = MedicalImageDataset(X_train, y_train, augment=True)
    val_dataset = MedicalImageDataset(X_val, y_val, augment=False)
    test_dataset = MedicalImageDataset(X_test, y_test, augment=False)
    

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    

    test_paths = list(zip(X_test, y_test))
    
    print(f"Data loading complete - Training set: {len(train_dataset)} samples, Validation set: {len(val_dataset)} samples, Test set: {len(test_dataset)} samples")
    
    return train_loader, val_loader, test_loader, test_paths

def get_external_test_loader(
    data_dir, batch_size=4, num_workers=4, pin_memory=True
):


    mri_dir = os.path.join(data_dir, 'T1')
    pet_dir = os.path.join(data_dir, 'sSUVR')
    

    if not os.path.exists(mri_dir):
        raise ValueError(f"External MRI directory {mri_dir} is not exist")
    
    if not os.path.exists(pet_dir):
        raise ValueError(f"External PET directory {pet_dir} is not exist")
    
 
    all_mri_paths = sorted([
        os.path.join(mri_dir, f) 
        for f in os.listdir(mri_dir) 
        if f.endswith('.nii') or f.endswith('.nii.gz')
    ])
    
    all_pet_paths = sorted([
        os.path.join(pet_dir, f) 
        for f in os.listdir(pet_dir) 
        if f.endswith('.nii') or f.endswith('.nii.gz')
    ])
    
   
    if len(all_mri_paths) == 0:
        raise ValueError(f"Found no MRI data in {mri_dir}")
    
    if len(all_pet_paths) == 0:
        raise ValueError(f"Found no MRI data in {pet_dir}")
    
    if len(all_mri_paths) != len(all_pet_paths):
        raise ValueError(f"Number of MRI and PET data is not matchedd")
    

    external_dataset = MedicalImageDataset(all_mri_paths, all_pet_paths, augment=False)

    external_loader = DataLoader(
        external_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    external_paths = list(zip(all_mri_paths, all_pet_paths))
    
    print(f"External data loading complete - {len(external_dataset)} samples")
    
    return external_loader, external_paths