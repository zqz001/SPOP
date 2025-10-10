import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torch.autograd import Variable
from dataload.dataloader_osp import Datasetreach
from model import model_SPOP
from loss import  spatial_loss,spectal_loss,ssim_loss

parser = argparse.ArgumentParser()
parser.add_argument('--cuda', default=True, action='store_true', help='enables cuda')
parser.add_argument('--epochs', type=int, default=50, help='number of epochs of training')
parser.add_argument('--batch_size', type=int, default=8, help='size of the batches')
parser.add_argument('--lr', type=float, default=0.001, help='adam: learning rate')
parser.add_argument('--dr', type=float, default=0.99, help='adam: decay rate')
parser.add_argument('--savemodel_interval', type=int, default=20, help='interval between model saving')
parser.add_argument('--delr_interval', type=int, default=1000, help='interval for decreasing learning rate')
parser.add_argument('--max_value', type=int, default=2047, help='# GF:1023  QB:2047  WV2:2047')
parser.add_argument('--method', type=str, default='SPOP', help='method name')
parser.add_argument('--satallite', type=str, default='WV2', help='data sources')
args = parser.parse_args()
print(args)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")#GPU?

#Reserved parameters
scaling_factor=1 #scale between input
checkpoint1 = None  #Pre training model
pin_memory=True
model_backup_freq = 20
num_workers = 12
log_interval = 30
NFN_checkpoint="./Checkpoint/checkpoint_SPOP.pth"
bands=4

train_path= '/hdd5/zhouqingze/wv2/train2'
test_path='/hdd3/zqz/pan/dataset/test'
model_weight_path='./weights'
model_littleweight_path='./littleweights'
eval_path='./eval'
checkpoint_path='./checkpoint'
record_path='./record'# Loss during training phase

model = model_SPOP.STGFEM(ms_channels=8,pan_channels=1)
#F_loss
criterion_sam=spectal_loss.SAMLoss()
criterion_UIQI=spatial_loss.UIQILoss()
criterion_SSIM=ssim_loss.SSIMLoss()
criterion_KL = torch.nn.KLDivLoss(reduction='sum')
criterion_sam.to(device)
criterion_UIQI.to(device)
criterion_SSIM.to(device)
criterion_KL.to(device)
# criterion3=nn.
#Set optimizer
optim_adam = Adam(model.parameters(), lr=args.lr)
# optim_sgd = SGD(model.parameters(), lr=args.lr, momentum=args.dr)

#No file creation exists
if not os.path.exists(model_weight_path):
    os.makedirs(model_weight_path)
if not os.path.exists(eval_path):
    os.makedirs(eval_path)
if not os.path.exists(record_path):
    os.makedirs(record_path)


class ToTensor(object):  # 转换成张量
    def __call__(self, input):
        if input.ndim == 3:  # 针对MS
            input = torch.from_numpy(input).type(torch.FloatTensor)  # 输出的数据格式：   （C,W,H）    类型：Tensor
        else:  # 针对pan
            input = torch.from_numpy(input).unsqueeze(0).type(
                torch.FloatTensor)  # 输出的数据格式：    (1,W,H)     类型：Tensor.Float32
        return input

def replicate_channels(input_tensor, num_channels):

  return input_tensor.repeat(1, num_channels, 1, 1)

def train(model,traindataload,optimizer,n_epoch):
    print('===>Begin Training!')
    model.train()
    start_time=time.time()
    for epoch in range(n_epoch,args.epochs):
        loss_spa=0
        loss_spe=0
        loss_klm=0
        loss=0
        count=len(traindataload)
        for step,(input_lr,input_pan,input_lr_up,prior_img) in enumerate(traindataload):
            optimizer.zero_grad()
            if args.cuda:
                input_pan = Variable(input_pan).cuda()
                input_lr_up = Variable(input_lr_up).cuda()
                prior_img=Variable(prior_img).cuda()
            train_fused_images, lrms_up_gray = model(input_pan, input_lr_up, prior_img)
            # loss
            loss_sam=criterion_sam(train_fused_images,input_lr_up)
            loss_q = criterion_UIQI(replicate_channels(input_pan, 8), train_fused_images, 11)
            loss_ssim = criterion_SSIM(replicate_channels(input_pan, 8), train_fused_images)
            res1 = input_lr_up - lrms_up_gray
            res2 = train_fused_images - replicate_channels(input_pan, 8)
            loss_kl = criterion_KL(res1.softmax(dim=-1).log(), res2.softmax(dim=-1))
            train_loss = 0.4 * loss_sam + 0.1 * loss_ssim + 0.5 * loss_kl  # tbw3
            train_loss.backward()
            optimizer.step()
        # 记录一个的loss函数
            loss_spa= loss_q
            loss_spe= loss_sam
            loss_klm=loss_kl
            loss = 0.4 * loss_spe + 0.1 * loss_spa + 0.5* loss_klm
            if (step + 1) % 10 == 0:
                print('epoch:[{}/{}] batch:[{}/{}] loss_spa:{:.5f} loss_spe:{:.5f} loss_pri:{:.5f} loss_kl:{:.5f}'
                  .format(epoch, args.epochs, step, count, loss_spa, loss_spe, loss_kl, train_loss
                    ))
        print('epoch:[{}/{}]  loss_ssim:{:.5f} loss_sam:{:.5f}loss_kl:{:.5f} '
                .format(epoch, args.epochs, loss_spa, loss_spe, loss_klm,
                                                         loss))
    final_weights_path=model_weight_path+'/final_{}_{}_{}_weights.pth'.format(args.method,args.satallite,args.epochs)
    torch.save({
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, final_weights_path)
    print(f"Finally save the model weights to {final_weights_path}")
    end_time=time.time()
    spend_time=end_time-start_time
    print("all time spends" ,spend_time)
def main():
    print('Get ready to start training')
    trainset=Datasetreach(train_path)
    traindataload=DataLoader(trainset,batch_size=args.batch_size, shuffle=True)
    if(torch.cuda.is_available()):
        model.cuda()
    n_epoch=0
    if checkpoint1 == True :
        checkpoint = torch.load(NFN_checkpoint)
        model.load_state_dict(checkpoint['model_state_dict'])
        optim_adam.load_state_dict(checkpoint['optimizer_state_dict'])
        n_epoch = checkpoint['epoch']
        print(f"==>Loading pre trained weights successfully, continue training from the beginning{n_epoch + 1} Cycle begins...")
    else:
        print('==> No saved model, will start training from scratch!')
    train(model, traindataload, optim_adam,n_epoch)

if __name__=='__main__':
    main()