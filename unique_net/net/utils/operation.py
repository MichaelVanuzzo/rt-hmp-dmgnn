import torch
import torch.nn as nn
import torch.nn.functional as F


class Mlp_JpTrans(nn.Module):

    def __init__(self, n_in, n_hid, n_out, do_prob=0.5, out_act=True):
        super().__init__()
        self.fc1 = nn.Linear(n_in, n_hid)
        self.fc2 = nn.Linear(n_hid+n_in, n_out)
        self.bn = nn.BatchNorm1d(n_out)
        self.dropout = nn.Dropout(p=do_prob)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.init_weights()
        self.out_act = out_act

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.1)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def batch_norm(self, inputs):
        x = inputs.view(inputs.size(0) * inputs.size(1), -1)
        x = self.bn(x)
        return x.view(inputs.size(0), inputs.size(1), -1)

    def forward(self, x):
        x_skip = x
        x = self.fc1(x)
        x = self.leaky_relu(x)
        x = self.dropout(x)
        x = self.fc2(torch.cat((x,x_skip),-1))
        x = self.batch_norm(x)
        x = self.leaky_relu(x) if self.out_act==True else x
        return x


# class PartLocalInform(nn.Module):

#     def __init__(self, n_in, n_hid, s_kernel, t_kernel, t_stride, t_padding, drop=0.5):
#         super().__init__()
#         self.space_conv = nn.Sequential(nn.Conv2d(n_in, n_hid, kernel_size=(1, s_kernel), bias=True),
#                                         nn.BatchNorm2d(n_hid),
#                                         nn.ReLU(inplace=True))
#         self.time_conv = nn.Sequential(nn.Conv2d(n_hid, n_hid, kernel_size=(t_kernel, 1), stride=(t_stride, 1), padding=(t_padding, 0), bias=True))

#     def forward(self, x):
#         x_space = self.space_conv(x)
#         x_time = self.time_conv(x_space)
#         return x_time


class PartLocalInform(nn.Module):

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
            self.dim = 26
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
            self.dim = 20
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
            self.dim = 24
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
            self.dim = 24

    def forward(self, part):
        N, d, T, w = part.size()  # [64, 256, 7, 10]
        x = part.new_zeros((N, d, T, self.dim))
        for i, key in enumerate(self.joint.keys()):
            part_unsqueezed=[part[:,:,:,i].unsqueeze(-1) for _ in range(len(self.joint[key]))]
            x[:,:,:,self.joint[key]] = torch.cat(part_unsqueezed, dim=-1)
        return x


class BodyLocalInform(nn.Module):

    def __init__(self, layout='cmu'):
        super().__init__()
        self.part={}
        if layout == 'cmu':
            self.part = {"left_leg": [0,1,2,3],
                        "right_leg": [4,5,6,7],
                        "torso": [8,9,10,11,12,13],
                        "left_arm": [14,15,16,17,18,19],
                        "right_arm": [20,21,22,23,24,25]}
            self.dim = 26
        elif layout == 'h36m':
            self.part = {"left_leg": [0,1,2,3],
                        "right_leg": [4,5,6,7],
                        "torso": [8,9,10,11],
                        "left_arm": [12,13,14,15],
                        "right_arm": [16,17,18,19]}
            self.dim = 20
        elif layout == 'amass':
            self.part = {"left_leg": [1,4,7,10],
                        "right_leg": [2,5,8,11],
                        "torso": [0,3,6,9,12,15],
                        "left_arm": [13,16,18,20,22],
                        "right_arm": [14,17,19,21,23]}
            self.dim = 24
        elif layout == 'cs_coro':
            self.part = {"left_leg": [1,4,7,10],
                        "right_leg": [2,5,8,11],
                        "torso": [0,3,6,9,12,15],
                        "left_arm": [13,16,18,20,22],
                        "right_arm": [14,17,19,21,23]}
            self.dim = 24
        
    def forward(self, body):
        N, d, T, w = body.size()  # [64, 256, 7, 10]
        x = body.new_zeros((N, d, T, self.dim))
        for i, key in enumerate(self.part.keys()):
            body_unsqueezed=[body[:,:,:,slice(i,i+1)] for _ in range(len(self.part[key]))]
            x[:,:,:,self.part[key]] = torch.cat(body_unsqueezed, dim=-1)
        return x
        

def node2edge(x, rel_rec, rel_send):
    receivers = torch.matmul(rel_rec, x)
    senders = torch.matmul(rel_send, x)
    distance = receivers - senders
    edges = torch.cat([receivers, distance], dim=2)
    return edges

def edge2node_mean(x, rel_rec, rel_send):
    incoming = torch.matmul(rel_rec.t(), x)
    nodes = incoming/incoming.size(1)
    return nodes

class AttInform(nn.Module):

    def __init__(self, n_1, n_2, t_stride, t_kernel, t_padding, drop=0.2, layer1=False, nmp=False):
        super().__init__()
        self.time_conv = nn.Sequential(nn.Conv2d(n_1, n_1, kernel_size=(t_kernel, 1), stride=(t_stride, 1), padding=(t_padding, 0), bias=True),
                                                 nn.BatchNorm2d(n_1),
                                                 nn.Dropout(drop, inplace=True))
        if nmp==True:
            self.mlp1 = Mlp_JpTrans(n_2[0], n_2[1], n_2[1], drop)
            self.mlp2 = Mlp_JpTrans(n_2[1]*2, n_2[1], n_2[1], drop)
            self.mlp3 = Mlp_JpTrans(n_2[1]*2, n_2[1], n_2[1], drop, out_act=False)
        else:
            self.mlp1 = Mlp_JpTrans(n_2[0], n_2[1], n_2[1], drop, out_act=False)
        self.init_weights()
        self.layer1 = layer1
        self.nmp = nmp

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight.data)
                m.bias.data.fill_(0.1)

    def forward(self, x, rel_rec, rel_send):                   # x: [64, 32, 49, 10]
        N, D, T, V = x.size()
        x_ = x if self.layer1==True else self.time_conv(x)
        x_ = x_.permute(0,2,3,1)
        x_ = x_.contiguous().view(N,V,-1)
        x_node = self.mlp1(x_)
        if self.nmp==True:
            x_node_skip = x_node
            x_edge = node2edge(x_node, rel_rec, rel_send)      # [64, 420, 512]
            x_edge = self.mlp2(x_edge)                         # [64, 420, 256]
            x_node = edge2node_mean(x_edge, rel_rec, rel_send) # [64, 21, 256]
            x_node = torch.cat((x_node, x_node_skip), -1)      # [64, 21, 512]
            x_node = self.mlp3(x_node)                         # [64, 21, 256]
        return x_node
