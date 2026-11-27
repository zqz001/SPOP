
import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import Adam
from torch.utils.data import DataLoader

from dataload.dataloader_osp import Datasetreach
from model import model_SPOP
from loss import spectal_loss, ssim_loss


# ============================================================
# 1. Training Arguments
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument('--cuda', dest='cuda', action='store_true')
parser.add_argument('--no-cuda', dest='cuda', action='store_false')
parser.set_defaults(cuda=True)

parser.add_argument('--epochs', type=int, default=50,
                    help='number of epochs of training')

parser.add_argument('--batch_size', type=int, default=8,
                    help='size of the batches')

parser.add_argument('--lr', type=float, default=0.001,
                    help='Adam learning rate')

parser.add_argument('--dr', type=float, default=0.99,
                    help='Adam decay rate')

parser.add_argument('--savemodel_interval', type=int, default=20,
                    help='interval between model saving')

parser.add_argument('--delr_interval', type=int, default=1000,
                    help='interval for decreasing learning rate')

parser.add_argument('--max_value', type=int, default=2047,
                    help='# GF:1023  QB:2047  WV2:2047')

parser.add_argument('--method', type=str, default='SPOP',
                    help='method name')

parser.add_argument('--satallite', type=str, default='WV2',
                    help='data sources')

args = parser.parse_args()

print(args)


# ============================================================
# 2. Device and Basic Parameters
# ============================================================

device = torch.device(
    "cuda" if args.cuda and torch.cuda.is_available() else "cpu"
)

scaling_factor = 1
checkpoint1 = None

pin_memory = True
model_backup_freq = 20
num_workers = 12
log_interval = 30

NFN_checkpoint = "./Checkpoint/checkpoint_SPOP.pth"

bands = 4


# ============================================================
# 3. Loss Weights (SPOP, Equation 24)
# ============================================================

# Spatial loss weight
alpha = 0.4

# Spectral loss weight
beta = 0.1

# Combined spatial-spectral loss weight
gamma = 0.5


# ============================================================
# 4. Dataset and Model Paths
# ============================================================

train_path = '/hdd5/zhouqingze/wv2/train2'
test_path = '/hdd3/zqz/pan/dataset/test'

model_weight_path = './weights'
model_littleweight_path = './littleweights'

eval_path = './eval'
checkpoint_path = './checkpoint'
record_path = './record'


# Create necessary directories
os.makedirs(model_weight_path, exist_ok=True)
os.makedirs(eval_path, exist_ok=True)
os.makedirs(record_path, exist_ok=True)


# ============================================================
# 5. Model Initialization
# ============================================================

model = model_SPOP.STGFEM(
    ms_channels=8,
    pan_channels=1
).to(device)


# ============================================================
# 6. Loss Function Initialization
# ============================================================

# Spectral loss: L_spe = SAM(HRMS, UPMS)
criterion_sam = spectal_loss.SAMLoss().to(device)

# Spatial loss: L_spa = 1 - SSIM(HRMS, stack(P))
criterion_SSIM = ssim_loss.SSIMLoss().to(device)

# Combined spatial-spectral loss: L_css = KL(p || q)
criterion_KL = nn.KLDivLoss(reduction='sum').to(device)


# ============================================================
# 7. Optimizer
# ============================================================

optim_adam = Adam(
    model.parameters(),
    lr=args.lr
)


# ============================================================
# 8. Tensor Conversion
# ============================================================

class ToTensor(object):

    def __call__(self, input):

        if input.ndim == 3:
            input = torch.from_numpy(input).type(torch.FloatTensor)

        else:
            input = torch.from_numpy(input).unsqueeze(0).type(
                torch.FloatTensor
            )

        return input


# ============================================================
# 9. Replicate PAN Channels
# ============================================================

def replicate_channels(input_tensor, num_channels):

    return input_tensor.repeat(
        1, num_channels, 1, 1
    )


# ============================================================
# 10. Training Function
# ============================================================

def train(model, traindataload, optimizer, n_epoch):

    print('===> Begin Training!')

    start_time = time.time()

    for epoch in range(n_epoch, args.epochs):

        model.train()

        # Accumulate epoch losses
        epoch_loss_spa = 0.0
        epoch_loss_spe = 0.0
        epoch_loss_css = 0.0
        epoch_total_loss = 0.0

        count = len(traindataload)

        for step, (
            input_lr,
            input_pan,
            input_lr_up,
            prior_img
        ) in enumerate(traindataload):

            optimizer.zero_grad()

            # Move inputs to device
            input_pan = input_pan.to(device)
            input_lr_up = input_lr_up.to(device)
            prior_img = prior_img.to(device)

            # Forward propagation
            train_fused_images, lrms_up_gray = model(
                input_pan,
                input_lr_up,
                prior_img
            )

            # =================================================
            # Loss 1: Spatial Loss (Equation 18)
            # L_spa = 1 - SSIM(HRMS, stack(P))
            # =================================================

            pan_stack = replicate_channels(
                input_pan,
                train_fused_images.shape[1]
            )

            loss_spa = criterion_SSIM(
                train_fused_images,
                pan_stack
            )


            # =================================================
            # Loss 2: Spectral Loss (Equation 20)
            # L_spe = SAM(HRMS, UPMS)
            # =================================================

            loss_spe = criterion_sam(
                train_fused_images,
                input_lr_up
            )


            # =================================================
            # Loss 3: Combined Spatial-Spectral Loss
            # (Equations 22 and 23)
            #
            # MS residual: UPMS - UPMS_G
            # PAN residual: HRMS - stack(P)
            #
            # L_css = KL(
            #     softmax(UPMS - UPMS_G) ||
            #     softmax(HRMS - stack(P))
            # )
            # =================================================

            res_ms = input_lr_up - lrms_up_gray

            res_pan = train_fused_images - pan_stack

            # PyTorch KLDivLoss:
            # input  = log(q)
            # target = p
            #
            # Therefore:
            # input  = log_softmax(res_pan)
            # target = softmax(res_ms)

            loss_css = criterion_KL(
                F.log_softmax(res_pan, dim=-1),
                F.softmax(res_ms, dim=-1)
            )


            # =================================================
            # Loss 4: Total Joint Loss (Equation 24)
            #
            # L = alpha * L_spa
            #   + beta  * L_spe
            #   + gamma * L_css
            # =================================================

            train_loss = (
                alpha * loss_spa
                + beta * loss_spe
                + gamma * loss_css
            )


            # =================================================
            # Backpropagation and Optimization
            # =================================================

            train_loss.backward()

            optimizer.step()


            # =================================================
            # Accumulate Loss Values
            # =================================================

            epoch_loss_spa += loss_spa.item()
            epoch_loss_spe += loss_spe.item()
            epoch_loss_css += loss_css.item()
            epoch_total_loss += train_loss.item()


            # =================================================
            # Training Log
            # =================================================

            if (step + 1) % 10 == 0:

                print(
                    'epoch:[{}/{}] batch:[{}/{}] '
                    'L_spa:{:.5f} L_spe:{:.5f} '
                    'L_css:{:.5f} Total:{:.5f}'.format(
                        epoch + 1,
                        args.epochs,
                        step + 1,
                        count,
                        loss_spa.item(),
                        loss_spe.item(),
                        loss_css.item(),
                        train_loss.item()
                    )
                )


        # =====================================================
        # Average Epoch Loss
        # =====================================================

        avg_loss_spa = epoch_loss_spa / count
        avg_loss_spe = epoch_loss_spe / count
        avg_loss_css = epoch_loss_css / count
        avg_total_loss = epoch_total_loss / count

        print(
            'Epoch:[{}/{}] '
            'L_spa:{:.5f} '
            'L_spe:{:.5f} '
            'L_css:{:.5f} '
            'Total:{:.5f}'.format(
                epoch + 1,
                args.epochs,
                avg_loss_spa,
                avg_loss_spe,
                avg_loss_css,
                avg_total_loss
            )
        )


    # =========================================================
    # 11. Save Final Model
    # =========================================================

    final_weights_path = (
        model_weight_path
        + '/final_{}_{}_{}_weights.pth'.format(
            args.method,
            args.satallite,
            args.epochs
        )
    )

    torch.save(
        {
            'epoch': args.epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        },
        final_weights_path
    )

    print(
        "Finally save the model weights to {}".format(
            final_weights_path
        )
    )

    end_time = time.time()

    spend_time = end_time - start_time

    print("All time spends:", spend_time)


# ============================================================
# 12. Main Function
# ============================================================

def main():

    print('Get ready to start training')

    # Load dataset
    trainset = Datasetreach(train_path)

    traindataload = DataLoader(
        trainset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and device.type == "cuda"
    )

    # Resume training if checkpoint is enabled
    n_epoch = 0

    if checkpoint1 is True:

        checkpoint = torch.load(
            NFN_checkpoint,
            map_location=device
        )

        model.load_state_dict(
            checkpoint['model_state_dict']
        )

        optim_adam.load_state_dict(
            checkpoint['optimizer_state_dict']
        )

        n_epoch = checkpoint['epoch']

        print(
            "Loading pretrained weights successfully. "
            "Continue from epoch {}".format(n_epoch + 1)
        )

    else:

        print(
            'No saved model, will start training from scratch!'
        )

    # Start training
    train(
        model,
        traindataload,
        optim_adam,
        n_epoch
    )


# ============================================================
# 13. Entry Point
# ============================================================

if __name__ == '__main__':

    main()
