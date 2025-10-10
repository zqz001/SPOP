#model_name:Self-Supervised Tri-Streamline Global Feature Enhancement Model(STG-FEM)
import torch.nn as nn
import  torch
import torch.nn.functional as F


class DownsampleModule(nn.Module):
    def __init__(self, scale_factor):
        super(DownsampleModule, self).__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=scale_factor)
    def forward(self, input_tensor):
        avg_pooled = self.avg_pool(input_tensor)
        return avg_pooled


class MRCFEM(nn.Module):
    def __init__(self):
        super(MRCFEM, self).__init__()
        self.conv1=nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2=nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv1_Res=nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv2_Res = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.conv1_Fusion = nn.Conv2d(in_channels=64, out_channels=8, kernel_size=3, stride=1, padding=1)
        self.prelu = nn.PReLU()
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
    def forward(self, x,y):
        T_stream=torch.cat([x,y],dim=1)
        Cursory_out=self.prelu(self.conv1(T_stream))
        Cursory_out = self.prelu(self.conv2(Cursory_out))
        #1
        mid_out = Cursory_out
        RES_out=self.prelu(self.bn1(self.conv1_Res(mid_out)))
        RES_out = self.bn2(self.conv2_Res(RES_out))
        RES_out = torch.add(RES_out, mid_out)
        RES_out = self.prelu(RES_out)
        #2
        mid_out = RES_out
        RES_out = self.prelu(self.bn1(self.conv1_Res(mid_out)))
        RES_out = self.bn2(self.conv2_Res(RES_out))
        RES_out = torch.add(RES_out, mid_out)
        RES_out = self.prelu(RES_out)
        # 3
        mid_out = RES_out
        RES_out = self.prelu(self.bn1(self.conv1_Res(mid_out)))
        RES_out = self.bn2(self.conv2_Res(RES_out))
        RES_out = torch.add(RES_out, mid_out)
        RES_out = self.prelu(RES_out)
        out=self.prelu(self.conv1_Fusion(RES_out))
        return out
class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction),
            nn.ReLU(),
            nn.Linear(in_channels // reduction, in_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_pool = self.avg_pool(x).view(x.size(0), -1)
        channel_weights = self.fc(avg_pool).view(x.size(0), -1, 1, 1)
        x = x * channel_weights
        return x

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        pool_cat = torch.cat([max_pool, avg_pool], dim=1)
        attention_map = self.sigmoid(self.conv(pool_cat))
        x = x * attention_map
        return x

class ChannelSpatialAttention(nn.Module):
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(ChannelSpatialAttention, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
        self.conv_shape=nn.Conv2d(in_channels=24, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu=nn.ReLU()
    def forward(self, x):
        x_channel = self.channel_attention(x)
        x_spatial = self.spatial_attention(x)
        x_combined = x_channel + x_spatial
        x_out=self.relu(self.conv_shape(x_combined))
        return x_out

class DenseFea(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(DenseFea, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channel, in_channel*2, kernel_size=3, stride=1, padding=1),
            nn.PReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(3 * in_channel, in_channel*3, kernel_size=3, stride=1, padding=1),
            nn.PReLU()
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(6 * in_channel, out_channel, kernel_size=3, stride=1, padding=1),
            nn.ReLU()
        )

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(torch.cat([x, x1], dim=1))
        x3 = self.conv3(torch.cat([x, x1, x2], dim=1))
        return x3

class UpsampleModule(nn.Module):
    def __init__(self, scale_factor, mode='bicubic', align_corners=False):#bicubic/bilinear
        super(UpsampleModule, self).__init__()
        self.scale_factor = scale_factor
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x):
        # 使用 interpolate 函数进行上采样
        x_upsampled = torch.nn.functional.interpolate(x, scale_factor=self.scale_factor, mode=self.mode, align_corners=self.align_corners)
        return x_upsampled
def stack(pan, r=8):
    return torch.cat([pan for _ in range(r)], dim=1)
class Gray(nn.Module):
    def __init__(self, in_channel=8, retio=4):#gf4 wv8
        super(Gray, self).__init__()
        self.conv1 = nn.Conv2d(in_channel, in_channel, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(in_channel, in_channel, kernel_size=1)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.in_channel = in_channel
        self.fc = nn.Sequential(
            nn.Linear(in_channel, in_channel * retio, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channel * retio, in_channel, bias=False),
            nn.Sigmoid(),
            nn.Softmax()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        y = self.avg(x2).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        out = x * y.expand_as(x)
        out = torch.sum(out, dim=1, keepdim=True)
        out = stack(out, r=self.in_channel)

        return out

class STGFEM(nn.Module):
    def __init__(self,pan_channels,ms_channels):
        super(STGFEM, self).__init__()
        self.pan_encoder = nn.Conv2d(in_channels=pan_channels, out_channels=32, kernel_size=3,stride=1,  padding=1)
        self.ms_encoder = nn.Conv2d(in_channels=ms_channels, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.prior_encoder = nn.Conv2d(in_channels=ms_channels, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu=nn.ReLU()
        self.PFE=MRCFEM()
        self.downsample_module=DownsampleModule(scale_factor=2)
        self.two_att=ChannelSpatialAttention(in_channels=24,reduction=16,kernel_size=7)
        self.densefeature=DenseFea(in_channel=96, out_channel=32)
        self.conv1=nn.Conv2d(in_channels=96, out_channels=8, kernel_size=3, padding=1)
        self.upimg1=UpsampleModule(scale_factor=2)
        self.upimg2=UpsampleModule(scale_factor=4)
        self.fusion=nn.Conv2d(in_channels=24, out_channels=8, kernel_size=3, padding=1)
        self.gray = Gray(in_channel=ms_channels)
    def forward(self, pan,ms,prior_img):
        pan_encode = self.relu(self.pan_encoder(pan))
        ms_encode = self.relu(self.ms_encoder(ms))
        prior_img_encode = self.relu(self.prior_encoder(prior_img))
        PFE_pm0 = self.PFE(pan_encode, ms_encode)
        PFE_ppri0 = self.PFE(pan_encode, prior_img_encode)
        PFE_mpri0 = self.PFE(ms_encode, prior_img_encode)
        combined_features0 = torch.cat([PFE_pm0, PFE_ppri0, PFE_mpri0], dim=1)  # 24
        ATT_cI0 = self.two_att(combined_features0)  # once
        Res_ATT0 = torch.cat([ATT_cI0, pan_encode, ms_encode], dim=1)
        DFI0 = self.densefeature(Res_ATT0)
        Rout0 = torch.cat([DFI0, pan_encode, ms_encode], dim=1)
        REFI0 = self.conv1(Rout0)
        pan_down1 = self.downsample_module(pan)
        ms_down1 = self.downsample_module(ms)
        prior_img_down1 = self.downsample_module(prior_img)
        pan_down1_encode = self.relu(self.pan_encoder(pan_down1))
        ms_down1_encode = self.relu(self.ms_encoder(ms_down1))
        prior_img_down1_encode = self.relu(self.prior_encoder(prior_img_down1))
        PFE_pm1 = self.PFE(pan_down1_encode, ms_down1_encode)
        PFE_ppri1 = self.PFE(pan_down1_encode, prior_img_down1_encode)
        PFE_mpri1 = self.PFE(ms_down1_encode, prior_img_down1_encode)
        combined_features1 = torch.cat([PFE_pm1, PFE_ppri1, PFE_mpri1], dim=1)
        ATT_cI1 = self.two_att(combined_features1)
        Res_ATT1 = torch.cat([ATT_cI1, pan_down1_encode, ms_down1_encode], dim=1)
        DFI1 = self.densefeature(Res_ATT1)
        Rout1 = torch.cat([DFI1, pan_down1_encode, ms_down1_encode], dim=1)
        REFI1 = self.conv1(Rout1)
        res1 = self.upimg1(REFI1)
        pan_down2 = self.downsample_module(pan_down1)
        ms_down2 = self.downsample_module(ms_down1)
        prior_img_down2 = self.downsample_module(prior_img_down1)
        pan_down2_encode = self.relu(self.pan_encoder(pan_down2))
        ms_down2_encode = self.relu(self.ms_encoder(ms_down2))
        prior_img_down2_encode = self.relu(self.prior_encoder(prior_img_down2))
        PFE_pm2 = self.PFE(pan_down2_encode, ms_down2_encode)
        PFE_ppri2 = self.PFE(pan_down2_encode, prior_img_down2_encode)
        PFE_mpri2 = self.PFE(ms_down2_encode, prior_img_down2_encode)
        combined_features2 = torch.cat([PFE_pm2, PFE_ppri2, PFE_mpri2], dim=1)
        ATT_cI2 = self.two_att(combined_features2)
        Res_ATT2 = torch.cat([ATT_cI2, pan_down2_encode, ms_down2_encode], dim=1)
        DFI2 = self.densefeature(Res_ATT2)
        Rout2 = torch.cat([DFI2, pan_down2_encode, ms_down2_encode], dim=1)
        REFI2 = self.conv1(Rout2)
        res2 = self.upimg2(REFI2)
        lrms_up_gray = self.gray(ms)
        out = torch.cat([REFI0, res1, res2], dim=1)
        out = self.fusion(out)
        return out,lrms_up_gray

if __name__=='__main__':
    net=STGFEM(ms_channels=4,pan_channels=1)
    x = torch.zeros([32, 1, 256, 256])
    y = torch.zeros([32, 4, 256, 256])
    z = torch.zeros([32, 4, 256, 256])
    out,lrms_up_gray=net(x,y,z)
    print(lrms_up_gray.shape)
    # total = sum([param.nelement() for param in net.parameters()])  # 计算总参数量

