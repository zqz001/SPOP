import torch
import torch.nn as nn
import torch.nn.functional as F
from osgeo import gdal
import numpy as np

eps = 10**-8

def load_image(filepath):
    img = gdal.Open(filepath)
    img = img.ReadAsArray().astype(np.float32)
    return img

class SAMLoss(nn.Module):
    def __init__(self):
        super(SAMLoss, self).__init__()

    def forward(self, img1, img2):
        inner_product = (img1 * img2).sum(dim=1)
        img1_spectral_norm = torch.sqrt((img1**2).sum(dim=1)+ eps)
        img2_spectral_norm = torch.sqrt((img2**2).sum(dim=1)+ eps)

        # numerical stability
        cos_theta = (inner_product / (img1_spectral_norm * img2_spectral_norm + eps)).clamp(min=0, max=0.99999)
        cos_theta = cos_theta.reshape(cos_theta.shape[0], -1)
        cos_theta = torch.mean(torch.acos(cos_theta), dim=-1).mean()

        return (cos_theta / torch.pi) * 180/90
#

# class SAMLoss(nn.Module):
#     def __init__(self):
#         super(SAMLoss, self).__init__()
#
#     def forward(self, img1, img2):
#         # Calculate the inner product
#         inner_product = (img1 * img2).sum(dim=1)
#
#         # Calculate the spectral norm
#         img1_spectral_norm = torch.sqrt((img1 ** 2).sum(dim=1) + eps)
#         img2_spectral_norm = torch.sqrt((img2 ** 2).sum(dim=1) + eps)
#
#         # Compute the cosine of the spectral angle
#         cos_theta = (inner_product / (img1_spectral_norm * img2_spectral_norm + eps)).clamp(-1.0, 1.0)
#
#         # Compute the spectral angle in radians and then convert to degrees
#         theta = torch.acos(cos_theta)
#         theta_deg = (theta * 180.0 / torch.pi).mean()  # Convert to degrees and take the mean
#
#         return theta_deg

if __name__ == '__main__':
    criterion = SAMLoss()
    x = torch.rand([8, 8, 256, 256])
    y = torch.rand([8, 8, 256, 256])
    sam = criterion(x, y)
    print(sam)
