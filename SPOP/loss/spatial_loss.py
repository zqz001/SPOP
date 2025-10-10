import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
# from scipy.ndimage.filters import uniform_filter


def sum_filter(input, filtersize=1):  # sum for the 4-D Tensor(No padding)
    if len(input.shape) < 3:
        input = torch.unsqueeze(input, 0)  # expand the 2-D Tensor to 3-D
    if len(input.shape) < 4:
        input = torch.unsqueeze(input, 0)  # expand the 3-D Tensor to 4-D
    # window = nn.Parameter(torch.ones([input.shape[1], input.shape[1], filtersize, filtersize]))  # the sum-filter CPU for test
    window = nn.Parameter(torch.ones([input.shape[1], input.shape[1], filtersize, filtersize])).cuda()  # the sum-filter GPU for execuate
    # output = F.conv2d(input, window, stride=(1, 1), padding=(filtersize - 1) // 2)  #Padding
    output = F.conv2d(input, window, stride=(1, 1))  # No Padding
    return output


def UIQIsingle(GT, P, ws):  #input as a 2-D image
    N = ws ** 2

    GT_sq = GT * GT
    P_sq = P * P
    GT_P = GT * P

    GT_sum = sum_filter(GT, ws)/N
    P_sum = sum_filter(P, ws)/N
    GT_sq_sum = sum_filter(GT_sq, ws)/N
    P_sq_sum = sum_filter(P_sq, ws)/N
    GT_P_sum = sum_filter(GT_P, ws)/N

    GT_P_sum_mul = GT_sum * P_sum
    GT_P_sum_sq_sum_mul = GT_sum * GT_sum + P_sum * P_sum

    # numerator = torch.mul(four, torch.sub(torch.mul(N, GT_P_sum), GT_P_sum_mul), GT_P_sum_mul)
    # denominator1 = torch.sub(torch.mul(N, torch.add(GT_sq_sum + P_sq_sum)), GT_P_sum_sq_sum_mul)
    # denominator = torch.mul(denominator1, GT_P_sum_sq_sum_mul)
    numerator = 4 * (N * GT_P_sum - GT_P_sum_mul) * GT_P_sum_mul
    denominator1 = N * (GT_sq_sum + P_sq_sum) - GT_P_sum_sq_sum_mul
    denominator = denominator1 * GT_P_sum_sq_sum_mul

    q_map = torch.zeros_like(denominator)
    index1_1 = torch.eq(denominator1, torch.zeros_like(denominator1))  # denominator is 0
    # nnmerator is not 0
    # A=torch.ones_like(GT_P_sum_sq_sum_mul)
    # B=torch.zeros_like(GT_P_sum_sq_sum_mul)
    # C=torch.eq(GT_P_sum_sq_sum_mul,torch.zeros_like(GT_P_sum_sq_sum_mul)).float()
    # D=A-C
    index1_2 = torch.ones_like(GT_P_sum_sq_sum_mul) - (
        torch.eq(GT_P_sum_sq_sum_mul, torch.zeros_like(GT_P_sum_sq_sum_mul)).float())

    index1 = index1_1.float() * index1_2
    numerator_index = GT_P_sum_mul * index1
    denominator_index = GT_P_sum_sq_sum_mul * index1
    q_map = numerator_index / denominator_index

    # denominator is not 0
    index2 = torch.ones_like(denominator1) - torch.eq(denominator1, torch.zeros_like(denominator1)).float()
    numerator_index2 = numerator * index2
    denominator_index2 = denominator * index2
    q_map = numerator_index2 / denominator_index2

    result = torch.mean(q_map)
    return result

def UIQI(GT, P, ws):
    # if len(GT.shape) < 3:
    #     GT = torch.unsqueeze(GT, 0)
    # if len(P.shape) < 3:
    #     P = torch.unsqueeze(P, 0)
    if len(GT.shape) < 4:
        GT = torch.unsqueeze(GT, 0)
    if len(P.shape) < 4:
        P = torch.unsqueeze(P, 0)

    result = torch.zeros([GT.shape[0], GT.shape[1]])

    for i in range(GT.shape[0]):
        for j in range(GT.shape[1]):
            result[i, j] = UIQIsingle(GT[i, j, :, :], P[i, j, :, :], ws)

    result_m = torch.mean(result)
    return result_m

class UIQILoss(nn.Module):
    """calculates universal image quality index (uqi).

    :param GT: first (original) input image.
    :param P: second (deformed) input image.
    :param ws: sliding window size (default = 8).

    :returns:  float -- uqi value.
    """

    def __init__(self):
        super().__init__()

    def forward(self, GT, P, ws):
        if len(GT.shape) < 4:
            GT = torch.unsqueeze(GT, 0)
        if len(P.shape) < 4:
            P = torch.unsqueeze(P, 0)

        result = torch.zeros([GT.shape[0], GT.shape[1]])

        for i in range(GT.shape[0]):
            for j in range(GT.shape[1]):
                result[i, j] = UIQIsingle(GT[i, j, :, :], P[i, j, :, :], ws)

        result_m=1-torch.mean(result)
        return  result_m

if __name__ == '__main__':
    # Create random tensors to simulate ground truth (GT) and predicted (P) images
    # 假设这些图像有3个通道，大小为256x256，批次大小为10
    GT = torch.rand(10, 3, 256, 256).cuda() # Random ground truth images
    P = torch.rand(10, 3, 256, 256).cuda()   # Random predicted images

    # Initialize UIQI loss function
    uiqi_loss_function = UIQILoss()

    # Compute the UIQI loss
    # 假定使用窗口大小为8进行计算
    loss = uiqi_loss_function(GT, GT, ws=11)

    # Print the computed UIQI loss
    print("Computed UIQI Loss:", loss.item())