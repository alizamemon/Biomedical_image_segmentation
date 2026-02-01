import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import requests
import zipfile
import io

# 1. Setup Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using {device}")

# 2. Download and Extract BraTS Dataset (Subset)
extract_dir = "extracted_files"
if not os.path.exists(extract_dir):
    print("Downloading Dataset...")
    url = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/EFOEudjvmSIMYp700qwtrg/dataset.zip'
    response = requests.get(url)
    with zipfile.ZipFile(io.BytesIO(response.content), 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("Extraction Done!")

# 3. Model Definition (U-Net with Padding & BatchNorm)
def double_convolution(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class BrainUNet(nn.Module):
    def __init__(self, num_classes=1):
        super(BrainUNet, self).__init__()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Change names to match checkpoint exactly
        self.down_convolution_1 = double_convolution(1, 64)
        self.down_convolution_2 = double_convolution(64, 128)
        self.down_convolution_3 = double_convolution(128, 256)
        self.down_convolution_4 = double_convolution(256, 512)
        self.down_convolution_5 = double_convolution(512, 1024)
        
        self.up_transpose_1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_convolution_1 = double_convolution(1024, 512)
        self.up_transpose_2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_convolution_2 = double_convolution(512, 256)
        self.up_transpose_3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_convolution_3 = double_convolution(256, 128)
        self.up_transpose_4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_convolution_4 = double_convolution(128, 64)
        self.out = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        # Encoder - use updated names
        d1 = self.down_convolution_1(x)
        d2 = self.down_convolution_2(self.max_pool2d(d1))
        d3 = self.down_convolution_3(self.max_pool2d(d2))
        d4 = self.down_convolution_4(self.max_pool2d(d3))
        d5 = self.down_convolution_5(self.max_pool2d(d4))
        
        # Decoder - use updated names
        u1 = self.up_transpose_1(d5)
        u1 = self.up_convolution_1(torch.cat([d4, u1], 1))
        u2 = self.up_transpose_2(u1)
        u2 = self.up_convolution_2(torch.cat([d3, u2], 1))
        u3 = self.up_transpose_3(u2)
        u3 = self.up_convolution_3(torch.cat([d2, u3], 1))
        u4 = self.up_transpose_4(u3)
        u4 = self.up_convolution_4(torch.cat([d1, u4], 1))
        return self.out(u4)

# 4. Load Pre-trained Checkpoint
model = BrainUNet().to(device)
checkpoint_path = 'checkpoint-epoch-29.pt'
if not os.path.exists(checkpoint_path):
    print("Downloading Checkpoint...")
    cp_url = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/HATpl02lA0ykn9aAU9K6sA/checkpoint-epoch-29.pt'
    r = requests.get(cp_url)
    with open(checkpoint_path, 'wb') as f:
        f.write(r.content)

checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print("Model Loaded Successfully!")

# 5. Inference (Test on a brain slice)
# Note: Iske liye file paths sahi hona zaroori hain
TRAIN_PATH = 'extracted_files/dataset/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/BraTS20_Training_001/'
t2_img = nib.load(TRAIN_PATH + 'BraTS20_Training_001_t2.nii').get_fdata()
seg_img = nib.load(TRAIN_PATH + 'BraTS20_Training_001_seg.nii').get_fdata()

# Ek slice pakrein (e.g. slice number 70)
slice_idx = 70
input_slice = t2_img[:, :, slice_idx]
input_slice = input_slice / np.max(input_slice) # Normalize
input_tensor = torch.from_numpy(input_slice).unsqueeze(0).unsqueeze(0).float().to(device)

with torch.no_grad():
    prediction = model(input_tensor)
    pred_mask = torch.sigmoid(prediction).squeeze().cpu().numpy() > 0.5

# 6. Plot Result
plt.figure(figsize=(10, 5))
plt.subplot(1, 3, 1); plt.imshow(input_slice, cmap='gray'); plt.title("MRI Slice (T2)")
plt.subplot(1, 3, 2); plt.imshow(seg_img[:,:,slice_idx], cmap='gray'); plt.title("Ground Truth")
plt.subplot(1, 3, 3); plt.imshow(pred_mask, cmap='jet'); plt.title("AI Prediction")
plt.show()