import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import numpy as np
import pandas as pd
from models import DiffusionUNetWithAttn, VQGAN, VQGANDiscriminator
from diffusion import GaussianDiffusion
from trainer import DiffusionTrainer, VQGANTrainer
from data_loader import get_train_val_test_loaders, get_external_test_loader
import torch.nn as nn

def main():
  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
   
    current_dir = os.getcwd()
    

    data_dir = os.path.join(current_dir, 'internal')
    print(f"Training dir: {data_dir}")
    

    if not os.path.exists(data_dir):
        raise ValueError(f"Directory is not exist: {data_dir}")
    

    external_data_dir = os.path.join(current_dir, 'external')
    print(f"External dir: {external_data_dir}")
    
  
    save_dir = './results'
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'generated_images'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'generated_images/test'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'generated_images/external'), exist_ok=True)
    

    metrics_save_dir = os.path.join(save_dir, 'metrics')
    os.makedirs(metrics_save_dir, exist_ok=True)
    

    print("Loading data...")
    train_loader, val_loader, test_loader, test_paths = get_train_val_test_loaders(
        data_dir, batch_size=2, val_size=0.1, test_size=0.2)


    print("\n=== Data checking ===")
    first_batch = next(iter(train_loader))
    mri_batch = first_batch['MRI']
    pet_batch = first_batch['PET']
    print(f"MRI voxel value range: [{mri_batch.min().item():.4f}, {mri_batch.max().item():.4f}]")
    print(f"PET voxel value range: [{pet_batch.min().item():.4f}, {pet_batch.max().item():.4f}]")

   
    external_loader, external_paths = None, None
    if os.path.exists(external_data_dir):
        external_loader, external_paths = get_external_test_loader(external_data_dir, batch_size=2)
    

    print("\nTraining VQ-GAN...")
    vqgan = VQGAN(in_channels=1, out_channels=1, latent_dim=1, num_embeddings=256, ngf=32, beta=0.25).to(device)
    discriminator = VQGANDiscriminator(in_channels=1).to(device)
    vqgan_save_path = os.path.join(save_dir, 'models', 'vqgan.pth')
    
    if os.path.exists(vqgan_save_path):
        checkpoint = torch.load(vqgan_save_path, map_location=device)
        vqgan.load_state_dict(checkpoint['vqgan'])
        discriminator.load_state_dict(checkpoint['discriminator'])
        print(f"Loaded VQ-GAN from {vqgan_save_path}")
    else:
        print("No pre-trained VQ-GAN found, training from scratch...")
        vqgan_trainer = VQGANTrainer(
            vqgan, discriminator, device, 
            lr=2e-4, recon_weight=1.0, adv_weight=0.25, vq_weight=1.0,
            patience=10, min_delta=0.001, use_amp=True
        )
        vqgan_trainer.train_vqgan(train_loader, epochs=300, save_path=vqgan_save_path)
    
    vqgan.eval()  

  
    unet = DiffusionUNetWithAttn(
        input_nc=1,           
        context_dim=1,
        cond_dim=128,        
        output_nc=1,         
        ngf=128,               
        time_emb_dim=128,    
        norm_groups=32,       
        num_timesteps=1000, 
        res_blocks=2,        
        attn_res=(4,),    
        n_heads=1           
    ).to(device)
    
  
    def init_weights(m):
        if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d, nn.Linear)):
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.xavier_normal_(m.weight)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.GroupNorm, nn.LayerNorm)):
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    unet.apply(init_weights)
    
    unet_save_path = os.path.join(save_dir, 'models', 'best_ldm.pth')
    
    if os.path.exists(unet_save_path):
        checkpoint = torch.load(unet_save_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            model_state_dict = checkpoint['model']
            current_state_dict = unet.state_dict()
            
          
            matched_state_dict = {}
            for k, v in model_state_dict.items():
                if k in current_state_dict and v.shape == current_state_dict[k].shape:
                    matched_state_dict[k] = v
                else:
                    print(f"Skipping {k} due to shape mismatch")
            
            unet.load_state_dict(matched_state_dict, strict=False)
            print(f"Loaded UNet from {unet_save_path} (Weighted loaded)")
        else:
            print("Checkpoint format not recognized, initializing from scratch")
    else:
        print("No pre-trained UNet found, initializing from scratch")

  
    diffusion = GaussianDiffusion(unet, vqgan, device, num_timesteps=1000, ddim_timesteps=4, schedule_type="linear")
    

    print("\nTraining Latent Diffusion Model...")
    model_save_path = os.path.join(save_dir, 'models', 'best_ldm.pth')
    trainer = DiffusionTrainer(
        diffusion, device, 
        lr=1e-4,
        beta1=0.5, 
        beta2=0.9, 
        use_adamw=True,
        weight_decay=0,
        num_epochs=4000,
        scheduler_type='cosine',
        ema_decay=0.9995,
        accumulation_steps=8,
        min_lr=1e-6,
        step_start_ema=200,
        use_amp=True
    )
    
    trainer.train(
        train_loader, 
        val_loader, 
        test_loader=test_loader,
        test_paths=test_paths,
        num_epochs=4000, 
        model_save_path=model_save_path,
        metrics_save_dir=metrics_save_dir
    )
    

    print("\nEvaluating on test set...")
    test_save_dir = os.path.join(save_dir, 'generated_images/test')
    test_metrics_name = 'test_metrics.csv'
    test_mse, test_nrmse, test_mae, test_ssim, test_psnr, test_metrics = trainer.test(
        test_loader, test_paths, test_save_dir, metrics_save_dir, test_metrics_name
    )
    print(f'Test Results - MSE: {test_mse:.4f}, NRMSE: {test_nrmse:.4f}, MAE: {test_mae:.4f}, '
          f'SSIM: {test_ssim:.4f}, PSNR: {test_psnr:.4f}')
    

    if external_loader is not None and external_paths is not None:
        print("\nEvaluating on external test set...")
        external_save_dir = os.path.join(save_dir, 'generated_images/external')
        external_test_metrics_name = 'external_test_metrics.csv'
        ext_mse, ext_nrmse, ext_mae, ext_ssim, ext_psnr, ext_metrics = trainer.test(
            external_loader, external_paths, external_save_dir, metrics_save_dir, external_test_metrics_name
        )
        print(f'External Test Results - MSE: {ext_mse:.4f}, NRMSE: {ext_nrmse:.4f}, MAE: {ext_mae:.4f}, '
              f'SSIM: {ext_ssim:.4f}, PSNR: {ext_psnr:.4f}')
    
    print("\nTraining and evaluation complete!")

if __name__ == "__main__":
    main() 