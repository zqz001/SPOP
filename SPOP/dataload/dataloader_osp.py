import torch
from osgeo import gdal, osr
import numpy as np
import os
from os.path import join
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
max_value=2047
# Determine if it is a tif file
def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".tif"])  # endswith()
# class ToTensor(object):  # 转换成张量
#     def __call__(self, input):
#         if input.ndim == 3:  # 针对MS
#             # input = np.transpose(input, (2, 0, 1))                                   #输出的数据格式：   （C,W,H）    类型：numpy
#             input = torch.from_numpy(input).type(torch.FloatTensor)  # 输出的数据格式：   （C,W,H）    类型：Tensor
#         else:  # 针对pan
#             input = torch.from_numpy(input).unsqueeze(0).type(
#                 torch.FloatTensor)  # 输出的数据格式：    (1,W,H)     类型：Tensor.Float32
#         return input
# def load_image(filepath,max_value):
#     img = gdal.Open(filepath)  # data_ori
#     img = img.ReadAsArray()  # [C,W,H]
#     img = img.astype(np.float32) / max_value
#     img = torch.Tensor(img)
#     if img.ndim == 2:
#         img = img.unsqueeze(0)
#     return img

# 归一化 对图像块中每一个波段进行线性拉伸，得到波段的最大值最小值
def load_image(filepath):
    # 输入的数据是numpy格式的
    # img0 = np.squeeze(img0, 0)
    # 全色图像（1, H，W）
    img = gdal.Open(filepath)  # data_ori
    img = img.ReadAsArray()  # [C,W,H]
    img0 = img.astype(np.float32)
    if img0.shape[0] == 1:
        max_ = np.array(img0.max()).astype(np.float32)
        min_ = np.array(img0.min()).astype(np.float32)
        img0 = (img0 - min_) / (max_ - min_)
        # img0 = np.expand_dims(img0, axis=0)
    # 多光谱图像(C,H,W)
    if img0.shape[0] != 3:
        max_ = []
        min_ = []
        for i in range(img0.shape[0]):
            max_.append(img0[i].max())
            min_.append(img0[i].min())
            max_v = np.array(img0[i].max()).astype(np.float32)
            min_v = np.array(img0[i].min()).astype(np.float32)
            img0[i] = (img0[i] - min_v) / (max_v - min_v)
    img0 = torch.Tensor(img0)
    if img0.ndim == 2:
        img0 = img0.unsqueeze(0)
    return img0

class Datasetreach(Dataset):
    def __init__(self, path_dir):
        super(Datasetreach, self).__init__()
        # 设置地址，列表
        self.transform = transforms.Compose([
            transforms.Normalize(0.5, 0.5),
        ])
        self.ms_dir = path_dir + '/MS_64/'
        self.pan_dir = path_dir + '/PAN_256/'
        self.up_MS_dir = path_dir + '/UPMS_256/'
        self.pri_dir =path_dir + '/PRI_GS_256/'
        img_filenames = [img_name.split('/')[-1] for img_name in os.listdir(self.ms_dir)]
        self.img_filenumbers = [num.split('_')[0] for num in img_filenames]

    def __getitem__(self, index):
        # 设置索引
        ms = load_image(self.ms_dir + self.img_filenumbers[index] + '_ms.tif')
        pan = load_image(self.pan_dir + self.img_filenumbers[index] + '_pan.tif')
        up_ms = load_image(self.up_MS_dir + self.img_filenumbers[index] + '_mul.tif')
        pri = load_image(self.pri_dir + self.img_filenumbers[index] + '_pri.tif')
        return ms, pan, up_ms, pri

    def __len__(self):
        # 返回数据长度
        return len(self.img_filenumbers)

if __name__ == '__main__':
    max_value=2047
    train_path_dir = '/hdd5/zhouqingze/wv2/train2'
    train_dataset = Datasetreach(train_path_dir)
    Remote_loader = DataLoader(dataset=train_dataset, batch_size=32, shuffle=True)
    for nums, (ms, pan, upms,pri) in enumerate(Remote_loader):
        print(pan.shape)
        print(ms.shape)
        print(upms.shape)
        print(pri.shape)
        if nums == 1:
            break



