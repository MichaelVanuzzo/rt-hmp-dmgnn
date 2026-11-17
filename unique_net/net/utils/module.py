import torch
import torch.nn as nn
import torch.nn.functional as F

from .operation import *


class St_gcn(nn.Module):

    def __init__(self, in_channels, out_channels,
                 kernel_size, t_kernel_size=1, stride=1,
                 dropout=0.5, residual=True):
        super().__init__()

        assert len(kernel_size) == 2
        assert kernel_size[0] % 2 == 1
        padding = ((kernel_size[0]-1)//2, 0)

        self.gcn = SpatialConv(in_channels, out_channels, kernel_size[1], t_kernel_size)
        self.tcn = nn.Sequential(nn.BatchNorm2d(out_channels),
                                 nn.ReLU(inplace=True),
                                 nn.Conv2d(out_channels, out_channels, (kernel_size[0], 1), (stride, 1), padding),
                                 nn.BatchNorm2d(out_channels),
                                 nn.Dropout(dropout, inplace=True))
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                                          nn.BatchNorm2d(out_channels))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A_skl):
        res = self.residual(x)
        x = self.gcn(x, A_skl)
        x = self.tcn(x) + res
        return self.relu(x)


class SpatialConv(nn.Module):

    def __init__(self, in_channels, out_channels, k_num, 
                 t_kernel_size=1, t_stride=1, t_padding=0,
                 t_dilation=1, bias=True):
        super().__init__()

        self.k_num = k_num
        self.conv = nn.Conv2d(in_channels=in_channels,
                              out_channels=out_channels*(k_num),
                              kernel_size=(t_kernel_size, 1),
                              padding=(t_padding, 0),
                              stride=(t_stride, 1),
                              dilation=(t_dilation, 1),
                              bias=bias)

    def forward(self, x, A_skl):
        x = self.conv(x)                                                   # [64, 128, 49, 21]
        n, kc, t, v = x.size()                                             # n = 64(batchsize), kc = 128, t = 49, v = 21
        x = x.view(n, self.k_num,  kc//(self.k_num), t, v)             # [64, 4, 32, 49, 21]
        A_all = A_skl
        x = torch.einsum('nkctv, kvw->nctw', (x, A_all))
        return x.contiguous()


class DecodeGcn(nn.Module):
    
    def __init__(self, in_channels, out_channels, k_num,
                 kernel_size=1, stride=1, padding=0,
                 dilation=1, dropout=0.5, bias=True):
        super().__init__()

        self.k_num = k_num
        self.conv = nn.Conv1d(in_channels=in_channels,
                              out_channels=out_channels*(k_num), 
                              kernel_size=kernel_size,
                              stride=stride, 
                              padding=padding, 
                              dilation=dilation, 
                              bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, A_skl):      # x: [64, 256, 21] = N, d, V
        x = self.conv(x)
        x = self.dropout(x)
        n, kc, v = x.size()
        x = x.view(n, (self.k_num), kc//(self.k_num), v)          # [64, 4, 256, 21]
        x = torch.einsum('nkcv,kvw->ncw', (x, A_skl))           # [64, 256, 21]
        return x.contiguous()


class AveargeJoint(nn.Module):

    def __init__(self, layout='cmu'):
        super().__init__()
        self.joint={}
        if layout == 'cmu':
            self.joint={"left_leg_up": [0,1],
                        "left_leg_down": [2,3],
                        "right_leg_up": [4,5],
                        "right_leg_down": [6,7],
                        "torso": [8,9,10],
                        "head": [11,12,13],
                        "left_arm_up": [14,15],
                        "left_arm_down": [16,17,18,19],
                        "right_arm_up": [20,21],
                        "right_arm_down": [22,23,24,25]}
        elif layout == 'h36m':
            self.joint={"left_leg_up": [0,1],
                        "left_leg_down": [2,3],
                        "right_leg_up": [4,5],
                        "right_leg_down": [6,7],
                        "torso": [8,9],
                        "head": [10,11],
                        "left_arm_up": [12,13],
                        "left_arm_down": [14,15],
                        "right_arm_up": [16,17],
                        "right_arm_down": [18,19]}
        elif layout == 'amass':
            self.joint={"left_leg_up": [1,4],
                        "left_leg_down": [7,10],
                        "right_leg_up": [2,5],
                        "right_leg_down": [8,11],
                        "torso": [0,3,6,9],
                        "head": [12,15],
                        "left_arm_up": [13,16,18],
                        "left_arm_down": [20,22],
                        "right_arm_up": [14,17,19],
                        "right_arm_down": [21,23]}
        elif layout == 'cs_coro':
            self.joint={"left_leg_up": [1,4],
                        "left_leg_down": [7,10],
                        "right_leg_up": [2,5],
                        "right_leg_down": [8,11],
                        "torso": [0,3,6,9],
                        "head": [12,15],
                        "left_arm_up": [13,16,18],
                        "left_arm_down": [20,22],
                        "right_arm_up": [14,17,19],
                        "right_arm_down": [21,23]}
        
    def forward(self, x):
        x_joint={}
        for key in self.joint.keys():
            x_joint[key] = F.avg_pool2d(x[:, :, :, self.joint[key]], kernel_size=(1, len(self.joint[key]))) # [N, C, T, V=1]
        x_part = torch.cat((list(x_joint.values())), dim=-1)               # [N, C, T, V=1]), dim=-1)        # [N, C, T, 10]
        return x_part


class AveargePart(nn.Module):

    def __init__(self, layout='cmu'):
        super().__init__()
        self.part={}
        if layout == 'cmu':
            self.part = {"left_leg": [0,1,2,3],
                        "right_leg": [4,5,6,7],
                        "torso": [8,9,10,11,12,13],
                        "left_arm": [14,15,16,17,18,19],
                        "right_arm": [20,21,22,23,24,25]}
        elif layout == 'h36m':
            self.part = {"left_leg": [0,1,2,3],
                        "right_leg": [4,5,6,7],
                        "torso": [8,9,10,11],
                        "left_arm": [12,13,14,15],
                        "right_arm": [16,17,18,19]}
        elif layout == 'amass':
            self.part = {"left_leg": [1,4,7,10],
                        "right_leg": [2,5,8,11],
                        "torso": [0,3,6,9,12,15],
                        "left_arm": [13,16,18,20,22],
                        "right_arm": [14,17,19,21,23]}
        elif layout == 'cs_coro':
            self.part = {"left_leg": [1,4,7,10],
                        "right_leg": [2,5,8,11],
                        "torso": [0,3,6,9,12,15],
                        "left_arm": [13,16,18,20,22],
                        "right_arm": [14,17,19,21,23]}
        
    def forward(self, x):
        x_part={}
        for key in self.part.keys():
            x_part[key] = F.avg_pool2d(x[:, :, :, self.part[key]], kernel_size=(1, len(self.part[key]))) # [N, C, T, V=1]
        x_body = torch.cat((list(x_part.values())), dim=-1) # [N, C, T, V=1]), dim=-1)        # [N, C, T, 10]
        return x_body


class SA_to_SB(nn.Module):

    def __init__(self, n_a1, n_a2, n_b1, n_b2, t_kernel, t_stride, t_padding, a, b):
        super().__init__()

        self.a = a
        self.b = b
        self.__setattr__(f"embed_s{a}", AttInform(n_a1, n_a2, t_stride[1], t_kernel, t_padding, drop=0.2, nmp=True))
        self.__setattr__(f"embed_s{b}", AttInform(n_b1, n_b2, t_stride[1], t_kernel, t_padding, drop=0.2, nmp=True))
        self.softmax = nn.Softmax(dim=-1)
        if b>a:
            self.einsum = 'nwv, nvd->nwd'
        elif b<a:
            self.einsum = 'nvw, nwd->nvd'
        else:
            raise Exception


    def forward(self, x_sa, x_sb, relrec_sa, relsend_sa, relrec_sb, relsend_sb):             # x: [64, 3, 49, 21]
        N, d, T, V = x_sa.size()
        N, d, T, W = x_sb.size()

        x_sa_att = self.__getattr__(f"embed_s{self.a}")(x_sa, relrec_sa, relsend_sa)                                # [64, 21, 784]
        x_sb_att = self.__getattr__(f"embed_s{self.b}")(x_sb, relrec_sb, relsend_sb)
        Att = self.softmax(torch.matmul(x_sa_att, x_sb_att.permute(0,2,1)).permute(0,2,1))   # [64, 10, 21]

        x_sa = x_sa.permute(0,3,2,1).contiguous().view(N,V,-1)                               # [64, 21, 49, 3] -> [64, 21, 147]
        x_sb_glb = torch.einsum(self.einsum, (Att, x_sa))                                    # [64, 10, 147]
        x_sb_glb = x_sb_glb.contiguous().view(N, W, -1, d).permute(0,3,2,1)                  # [64, 10, 784] -> [64, 10, 49, 16] -> [64, 3, 49, 10]

        return x_sb_glb

class S1_to_S2(SA_to_SB):
    def __init__(self, n_j1, n_j2, n_p1, n_p2, t_kernel, t_stride, t_padding):
        super().__init__(n_j1, n_j2, n_p1, n_p2, t_kernel, t_stride, t_padding, a=1, b=2)

class S2_to_S3(SA_to_SB):
    def __init__(self, n_p1, n_p2, n_b1, n_b2, t_kernel, t_stride, t_padding):
        super().__init__( n_p1, n_p2, n_b1, n_b2, t_kernel, t_stride, t_padding, a=2, b=3)

class S2_to_S1(SA_to_SB):
    def __init__(self, n_p1, n_p2, n_j1, n_j2, t_kernel, t_stride, t_padding):
        super().__init__(n_p1, n_p2, n_j1, n_j2, t_kernel, t_stride, t_padding, a=2, b=1)

class S3_to_S2(SA_to_SB):
    def __init__(self, n_b1, n_b2, n_p1, n_p2, t_kernel, t_stride, t_padding):
        super().__init__(n_b1, n_b2, n_p1, n_p2, t_kernel, t_stride, t_padding, a=3, b=2)
