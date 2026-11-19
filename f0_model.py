"""100Hz CNN with availability-aware normalization and two-level readout.

Availability A describes observed time support, including SSL-hidden positions.
It is never inferred from signal amplitude and is never a clinical feature.
Fractional occupancy weights statistics/pooling; only A==0 gates features.
"""
from __future__ import annotations
import copy
import torch
from torch import nn
from torch.nn import functional as F

MODEL_SPEC = {
    'name':'chagas_cnn_full_v3', 'input_shape':[12,1000], 'sample_rate_hz':100,
    'channels':[64,128,196,256,320], 'stage_strides':[4,4,4,1],
    'lengths':[1000,250,63,16,16], 'kernel_size':5, 'encoder_dropout':0,
    'normalization':{'type':'availability-weighted GroupNorm','groups':4,'eps':1e-5,'affine':True},
    'mask_propagation':'Right-zero-pad availability to stride multiple, then average disjoint bins; stride1 unchanged',
    'gate':'Zero iff availability==0; fractional occupancy is not multiplied into features',
    'skip_pool':'MaxPool4/stride4/ceilTrue; unavailable input=-inf, unavailable output=0',
    'skip_carry':'Pre-normalization residual sum is gated before next block',
    'readout':'PostGN/ReLU Block3(256,16) and Block4(320,16); availability-weighted GAP each; Linear128/GELU each; concat256/Linear128/GELU/Dropout0.2/Linear1',
    'decoder_lengths':[16,64,256,1024], 'decoder_channels':[256,128,64],
    'decoder':'Deterministic linear x4/Conv7/MaskedGN4/GELU three times, Conv1 64to12, symmetric trim12+12',
    'decoder_masks':'Original A centered-pad12+12 to1024, area-average at64/256/1024; never SSL visibility mask',
    'interpolation':'Native align_cornersFalse forward; exact ordered x4 backward, no atomic scatter',
    'bias':{'normalized_convolution':False,'linear':True,'decoder_output':True},
    'precision':'FP32 full forward; autocast disabled','initialization':'PyTorch defaults; from scratch',
    'age_sex':False,'transformer':False,'PPA_reproduction':False,
    'boundary':'Masked statistics remove direct padding contributions, not every possible acquisition/source cue.'}


def gate(x, available):
    return torch.where(available > 0, x, torch.zeros((),device=x.device,dtype=x.dtype))


def validate_available(x, available):
    if x.ndim != 3 or available.shape != (len(x),1,x.shape[-1]):
        raise ValueError('Expected Bx1xT availability aligned with BxCxT features')
    a=available.to(device=x.device,dtype=torch.float32)
    if not torch.isfinite(a).all() or ((a<0)|(a>1)).any() or (a.sum(-1)<=0).any():
        raise ValueError('Availability must be finite[0,1] with nonempty support per record')
    return a


def downsample_available(available, stride):
    if stride==1:return available
    padding=(-available.shape[-1])%stride
    return F.avg_pool1d(F.pad(available,(0,padding)),stride,stride)


class MaskedGroupNorm(nn.Module):
    def __init__(self,channels,groups=4,eps=1e-5):
        super().__init__()
        if channels%groups:raise ValueError('Channels must be divisible by groups')
        self.num_groups,self.num_channels,self.eps=groups,channels,eps
        self.weight=nn.Parameter(torch.ones(channels));self.bias=nn.Parameter(torch.zeros(channels))

    def forward(self,x,available):
        if available.shape!=(len(x),1,x.shape[-1]):raise ValueError('GN availability shape differs')
        with torch.autocast(device_type=x.device.type,enabled=False):
            x=gate(x.float(),available)
            b,c,t=x.shape;g=self.num_groups
            grouped=x.reshape(b,g,c//g,t);w=available.float().reshape(b,1,1,t)
            denominator=w.sum(-1,keepdim=True)*(c//g)
            if (denominator<=0).any():raise ValueError('Empty availability in masked GroupNorm')
            mean=(grouped*w).sum((2,3),keepdim=True)/denominator
            centered=torch.where(w>0,grouped-mean,torch.zeros((),device=x.device))
            variance=(centered.square()*w).sum((2,3),keepdim=True)/denominator
            normalized=(grouped-mean)*torch.rsqrt(variance+self.eps)
            y=normalized.reshape(b,c,t)*self.weight[None,:,None]+self.bias[None,:,None]
            return gate(y,available)


class ResidualBlock(nn.Module):
    def __init__(self,a,b,stride):
        super().__init__();self.stride=stride
        self.conv1=nn.Conv1d(a,b,5,padding=2,bias=False);self.norm1=MaskedGroupNorm(b)
        self.conv2=nn.Conv1d(b,b,5,stride=stride,padding=2,bias=False);self.norm2=MaskedGroupNorm(b)
        self.projection=nn.Conv1d(a,b,1,bias=False)

    def forward(self,x,skip,available):
        x=F.relu(self.norm1(self.conv1(gate(x,available)),available))
        next_a=downsample_available(available,self.stride)
        if self.stride==4:
            s=torch.where(available>0,skip,torch.full((),-float('inf'),device=skip.device))
            s=F.max_pool1d(s,4,4,ceil_mode=True)
            s=gate(s,next_a)
        else:s=gate(skip,available)
        summed=gate(self.conv2(x)+self.projection(s),next_a)
        return F.relu(self.norm2(summed,next_a)),summed,next_a


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Conv1d(12,64,5,padding=2,bias=False);self.stem_norm=MaskedGroupNorm(64)
        self.blocks=nn.ModuleList([ResidualBlock(a,b,s) for a,b,s in
          zip((64,128,196,256),(128,196,256,320),(4,4,4,1))])

    def forward(self,x,available):
        if x.ndim!=3 or tuple(x.shape[1:])!=(12,1000):raise ValueError('Expected Bx12x1000')
        with torch.autocast(device_type=x.device.type,enabled=False):
            a=validate_available(x,available)
            x=self.stem_norm(self.stem(gate(x.float(),a)),a);skip=x
            result={}
            for index,block in enumerate(self.blocks,1):
                x,skip,a=block(x,skip,a)
                if index in (3,4):result.update({f'block{index}':x,f'mask{index}':a})
            return result


def weighted_gap(x,available):
    denominator=available.sum(-1)
    if (denominator<=0).any():raise ValueError('Empty availability in readout')
    return (gate(x,available)*available).sum(-1)/denominator


class DualReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.block3=nn.Sequential(nn.Linear(256,128),nn.GELU())
        self.block4=nn.Sequential(nn.Linear(320,128),nn.GELU())
        self.fusion=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))

    def forward(self,features):
        with torch.autocast(device_type=features['block4'].device.type,enabled=False):
            a=self.block3(weighted_gap(features['block3'],features['mask3']))
            b=self.block4(weighted_gap(features['block4'],features['mask4']))
            return self.fusion(torch.cat((a,b),dim=1)).squeeze(-1)


class _LinearUpsample4(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.length=x.shape[-1]
        return F.interpolate(x,scale_factor=4,mode='linear',align_corners=False)
    @staticmethod
    def backward(ctx,gradient):
        g=gradient.reshape(*gradient.shape[:-1],ctx.length,4)
        y=.625*g[...,0]+.875*g[...,1]+.875*g[...,2]+.625*g[...,3]
        y[...,:-1]+=.375*g[...,1:,0]+.125*g[...,1:,1]
        y[...,1:]+=.125*g[...,:-1,2]+.375*g[...,:-1,3]
        y[...,0]+=.375*g[...,0,0]+.125*g[...,0,1]
        y[...,-1]+=.125*g[...,-1,2]+.375*g[...,-1,3]
        return y


class LinearUpsample4(nn.Module):
    def forward(self,x):return _LinearUpsample4.apply(x)


def decoder_available(original,length):
    padded=F.pad(original.float(),(12,12))
    if length not in (64,256,1024):raise ValueError('Unexpected decoder mask length')
    return F.avg_pool1d(padded,1024//length,1024//length)


class SSLDecoder(nn.Module):
    def __init__(self):
        super().__init__();self.upsample=LinearUpsample4()
        self.convs=nn.ModuleList([nn.Conv1d(a,b,7,padding=3,bias=False) for a,b in
                                zip((320,256,128),(256,128,64))])
        self.norms=nn.ModuleList([MaskedGroupNorm(c) for c in (256,128,64)])
        self.output=nn.Conv1d(64,12,1,bias=True)

    def forward(self,features,available):
        with torch.autocast(device_type=features.device.type,enabled=False):
            x=features.float()
            for conv,norm in zip(self.convs,self.norms):
                x=self.upsample(x)
                a=decoder_available(available,x.shape[-1])
                x=F.gelu(norm(conv(gate(x,a)),a))
            return gate(self.output(x),a)[...,12:-12]


class ChagasCNNFull(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=CNNEncoder();self.readout=DualReadout();self.decoder=SSLDecoder()
    def encode(self,x,available):return self.encoder(x,available)
    def forward_supervised(self,x,available):return self.readout(self.encode(x,available))
    def forward_ssl(self,x,available):return self.decoder(self.encode(x,available)['block4'],available)
    def forward(self,x,available):return self.forward_supervised(x,available)


def build_model():return ChagasCNNFull()


def model_metadata(model=None):
    if model is None:
        with torch.random.fork_rng(devices=[]):model=build_model()
    counts={name:sum(p.numel() for p in getattr(model,name).parameters()) for name in ('encoder','readout','decoder')}
    return {**copy.deepcopy(MODEL_SPEC),'parameters_by_module':counts,'parameters':sum(counts.values()),
      'readout_parameters_by_branch':{name:sum(p.numel() for p in getattr(model.readout,name).parameters())
                                       for name in ('block3','block4','fusion')},
      'inference_parameters':counts['encoder']+counts['readout'],
      'SSL_trainable_parameters':counts['encoder']+counts['decoder'],
      'HEAD_initial_trainable_parameters':counts['readout'],
      'JOINT_trainable_parameters':counts['encoder']+counts['readout']}
