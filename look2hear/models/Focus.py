import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import math

from . import normalizations, activations

from .base_model import BaseModel

class LayerScale(torch.nn.Module):
    def __init__(self, dims, input_size, Layer_scale_init=1.0e-5):
        super().__init__()
        if dims == 1:
            self.layer_scale = torch.nn.Parameter(torch.ones(input_size)*Layer_scale_init, requires_grad=True)
        elif dims == 2:
            self.layer_scale = torch.nn.Parameter(torch.ones(1,input_size)*Layer_scale_init, requires_grad=True)
        elif dims == 3:
            self.layer_scale = torch.nn.Parameter(torch.ones(1,1,input_size)*Layer_scale_init, requires_grad=True)
    
    def forward(self, x):
        return x*self.layer_scale

class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_chan: int = 1,
        out_chan: int = 1,
        kernel_size: int = -1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        padding: int = None,
        pre_norm_type: str = None,
        pre_act_type: str = None,
        norm_type: str = None,
        act_type: str = None,
        xavier_init: bool = False,
        bias: bool = True,
        is2d: bool = False,
        eps: float = 1e-8,
    ):
        super(ConvNormAct, self).__init__()
        self.in_chan = in_chan
        self.out_chan = out_chan if kernel_size > 0 else self.in_chan
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.dilation = dilation
        self.padding = padding
        self.pre_norm_type = pre_norm_type
        self.pre_act_type = pre_act_type
        self.norm_type = norm_type
        self.act_type = act_type
        self.xavier_init = xavier_init
        self.bias = bias
        self.eps = eps

        if self.padding is None:
            self.padding = dilation * (kernel_size - 1) // 2 if self.stride > 1 else "same"

        if kernel_size > 0:
            conv = nn.Conv2d if is2d else nn.Conv1d

            conv = conv(
                in_channels=self.in_chan,
                out_channels=self.out_chan,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
                bias=self.bias,
            )
            if self.xavier_init:
                nn.init.xavier_uniform_(conv.weight)
        else:
            conv = nn.Identity()

        pre_norm = normalizations.get(self.pre_norm_type)(self.in_chan)
        pre_act = activations.get(self.pre_act_type)()
        norm = normalizations.get(self.norm_type)(self.out_chan)
        act = activations.get(self.act_type)()

        self.full_layer = nn.Sequential(pre_norm, pre_act, conv, norm, act)

    def forward(self, x: torch.Tensor):
        return self.full_layer(x)

class ConvActNorm(nn.Module):
    def __init__(
        self,
        in_chan: int = 1,
        out_chan: int = 1,
        kernel_size: int = -1,
        stride: int = 1,
        groups: int = 1,
        dilation: int = 1,
        padding: int = None,
        norm_type: str = None,
        act_type: str = None,
        n_freqs: int = -1,
        xavier_init: bool = False,
        bias: bool = True,
        is2d: bool = False,
        *args,
        **kwargs,
    ):
        super(ConvActNorm, self).__init__()
        self.in_chan = in_chan
        self.out_chan = out_chan
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.dilation = dilation
        self.padding = padding
        self.norm_type = norm_type
        self.act_type = act_type
        self.n_freqs = n_freqs
        self.xavier_init = xavier_init
        self.bias = bias

        if self.padding is None:
            self.padding = 0 if self.stride > 1 else "same"

        if kernel_size > 0:
            conv = nn.Conv2d if is2d else nn.Conv1d

            self.conv = conv(
                in_channels=self.in_chan,
                out_channels=self.out_chan,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups,
                bias=self.bias,
            )
            if self.xavier_init:
                nn.init.xavier_uniform_(self.conv.weight)
        else:
            self.conv = nn.Identity()

        self.act = activations.get(self.act_type)()
        self.norm = normalizations.get(self.norm_type)(
            (self.out_chan, self.n_freqs) if self.norm_type == "LayerNormalization4D" else self.out_chan
        )

    def forward(self, x: torch.Tensor):
        output = self.conv(x)
        output = self.act(output)
        output = self.norm(output)
        return output

class FFN1D(nn.Module):
    def __init__(self, in_channels, expand_factor, dropout_rate, Layer_scale_init=1.0e-5):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.RMSNorm(in_channels),
            nn.Linear(in_channels, in_channels * expand_factor))
        self.depthwise = nn.Conv1d(in_channels * expand_factor, in_channels * expand_factor, 3, padding=1, groups=in_channels * expand_factor)
        self.net2 = nn.Sequential(
            nn.GLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_channels * expand_factor // 2, in_channels),
            nn.Dropout(dropout_rate))
        self.Layer_scale = LayerScale(dims=3, input_size=in_channels, Layer_scale_init=Layer_scale_init)

    def forward(self, x):
        y = self.net1(x)
        y = y.permute(0, 2, 1).contiguous()
        y = self.depthwise(y)
        y = y.permute(0, 2, 1).contiguous()
        y = self.net2(y)
        return x + self.Layer_scale(y)

class FFN2D(nn.Module):
    def __init__(self, in_channels, expand_factor, dropout_rate, Layer_scale_init=1.0e-5):
        super().__init__()
        self.net1 = nn.Sequential(
            nn.RMSNorm(in_channels),
            nn.Linear(in_channels, in_channels * expand_factor))
        
        self.depthwise = nn.Conv2d(
            in_channels * expand_factor, 
            in_channels * expand_factor, 
            kernel_size=3, 
            padding=1, 
            groups=in_channels * expand_factor)
        
        self.net2 = nn.Sequential(
            nn.GLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(in_channels * expand_factor // 2, in_channels),
            nn.Dropout(dropout_rate))
        
        self.Layer_scale = LayerScale(dims=3, input_size=in_channels, Layer_scale_init=Layer_scale_init)
    
    def forward(self, x):
        y = self.net1(x)
        y = y.permute(0, 3, 1, 2).contiguous()
        y = self.depthwise(y)
        y = y.permute(0, 2, 3, 1).contiguous()
        y = self.net2(y)  # (B, F, T, C)
        
        return x + self.Layer_scale(y)

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention layer.
        :param int n_head: the number of head s
        :param int n_feat: the number of features
        :param float dropout_rate: dropout rate
    """
    def __init__(self, n_head: int, in_channels: int, dropout_rate: float, Layer_scale_init=1.0e-5):
        super().__init__()
        assert in_channels % n_head == 0
        self.d_k = in_channels // n_head # We assume d_v always equals d_k
        self.h = n_head
        self.layer_norm = nn.LayerNorm(in_channels)
        self.linear_q = nn.Linear(in_channels, in_channels)
        self.linear_k = nn.Linear(in_channels, in_channels)
        self.linear_v = nn.Linear(in_channels, in_channels)
        self.linear_out = nn.Linear(in_channels, in_channels)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout_rate)
        self.Layer_scale = LayerScale(dims=3, input_size=in_channels, Layer_scale_init=Layer_scale_init)
    
    def forward(self, x, pos_k, mask):
        """
        Compute 'Scaled Dot Product Attention'.
            :param torch.Tensor mask: (batch, time1, time2)
            :param nn.Dropout dropout:
            :return torch.Tensor: attentined and transformed `value` (batch, time1, d_model)
            weighted by the query dot key attention (batch, head, time1, time2)
        """
        n_batch = x.size(0)
        x = self.layer_norm(x)
        q = self.linear_q(x).view(n_batch, -1, self.h, self.d_k)  #(b, t, d)
        k = self.linear_k(x).view(n_batch, -1, self.h, self.d_k)  #(b, t, d)
        v = self.linear_v(x).view(n_batch, -1, self.h, self.d_k)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)  # (batch, head, time2, d_k)
        v = v.transpose(1, 2)  # (batch, head, time2, d_k)
        A = torch.matmul(q, k.transpose(-2, -1))
        reshape_q = q.contiguous().view(n_batch * self.h, -1, self.d_k).transpose(0,1)
        if pos_k is not None:
            B = torch.matmul(reshape_q, pos_k.transpose(-2, -1))
            B = B.transpose(0, 1).view(n_batch, self.h, pos_k.size(0), pos_k.size(1))
            scores = (A + B) / math.sqrt(self.d_k)
        else:
            scores = A / math.sqrt(self.d_k)
        if mask is not None:
            mask = mask.unsqueeze(1).eq(0)  # (batch, 1, time1, time2)
            min_value = float(np.finfo(torch.tensor(0, dtype=scores.dtype).numpy().dtype).min)
            scores = scores.masked_fill(mask, min_value)
            self.attn = torch.softmax(scores, dim=-1).masked_fill(mask, 0.0)  # (batch, head, time1, time2)
        else:
            self.attn = torch.softmax(scores, dim=-1)  # (batch, head, time1, time2)
        p_attn = self.dropout(self.attn)
        x = torch.matmul(p_attn, v)  # (batch, head, time1, d_k)
        x = x.transpose(1, 2).contiguous().view(n_batch, -1, self.h * self.d_k)  # (batch, time1, d_model)
        return self.Layer_scale(self.dropout(self.linear_out(x)))  # (batch, time1, d_model)

class DU_MHSA(nn.Module):
    def __init__(self, in_channels: int, num_mha_heads: int, dropout_rate: float):
        super().__init__()
        self.block = nn.ModuleDict({
            'self_attn': MultiHeadAttention(
                n_head=num_mha_heads, in_channels=in_channels, dropout_rate=dropout_rate),
            'linear': nn.Sequential(
                nn.LayerNorm(normalized_shape=in_channels), 
                nn.Linear(in_features=in_channels, out_features=in_channels), 
                nn.Sigmoid())
        })
    
    def forward(self, x: torch.Tensor, pos_k: torch.Tensor):
        """
        Compute encoded features.
            :param torch.Tensor x: encoded source features (batch, max_time_in, size)
            :param torch.Tensor mask: mask for x (batch, max_time_in)
            :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        down_len = pos_k.shape[0]
        x_down = nn.functional.adaptive_avg_pool1d(input=x.permute([0, 2, 1]), output_size=down_len)
        x_down = x_down.permute([0, 2, 1])
        x_down = self.block['self_attn'](x_down, pos_k, None)
        x_down = x_down.permute([0, 2, 1])
        x_downup = nn.functional.interpolate(input=x_down, size=x.shape[1])
        x_downup = x_downup.permute([0, 2, 1])
        x = x + self.block['linear'](x) * x_downup
        return x

class CLA(nn.Module):
    def __init__(self, in_channels, kernel_size, dropout_rate, Layer_scale_init=1.0e-5):
        super().__init__()
        # self.layer_norm = nn.LayerNorm(in_channels)
        self.dw_conv_1d_1 = nn.Conv1d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels) 
        self.GN1 = nn.GroupNorm(1, in_channels)
        self.dw_conv_1d_2= nn.Conv1d(in_channels, in_channels, kernel_size, padding='same', groups=in_channels)  
        self.GN2 = nn.GroupNorm(1, in_channels)
        self.linear3 = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.Dropout(dropout_rate))
        self.Layer_scale = LayerScale(dims=3, input_size=in_channels, Layer_scale_init=Layer_scale_init) 
    
    def forward(self, x):
        # y = self.layer_norm(x)
        y = self.dw_conv_1d_1(x)
        y = self.GN1(y)
        y = self.dw_conv_1d_2(y)
        y = self.linear3(y)
        y = self.GN2(y)  # [B, in_channels, T] 
        return x.permute([0, 2, 1]).contiguous() + self.Layer_scale(y.permute([0, 2, 1]).contiguous())

class MultiHeadSelfAttention2D(nn.Module):
    def __init__(
        self,
        in_chan: int,
        n_freqs: int,
        n_head: int = 4,
        hid_chan: int = 4,
        act_type: str = "PReLU",
        norm_type: str = "LayerNormalization4D",
        dim: int = 3,
        *args,
        **kwargs,
    ):
        super(MultiHeadSelfAttention2D, self).__init__()
        self.in_chan = in_chan
        self.n_freqs = n_freqs
        self.n_head = n_head
        self.hid_chan = hid_chan
        self.act_type = act_type
        self.norm_type = norm_type
        self.dim = dim

        assert self.in_chan % self.n_head == 0

        self.Queries = nn.ModuleList()
        self.Keys = nn.ModuleList()
        self.Values = nn.ModuleList()

        for _ in range(self.n_head):
            self.Queries.append(
                ConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.hid_chan,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )
            self.Keys.append(
                ConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.hid_chan,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )
            self.Values.append(
                ConvActNorm(
                    in_chan=self.in_chan,
                    out_chan=self.in_chan // self.n_head,
                    kernel_size=1,
                    act_type=self.act_type,
                    norm_type=self.norm_type,
                    n_freqs=self.n_freqs,
                    is2d=True,
                )
            )

        self.attn_concat_proj = ConvActNorm(
            in_chan=self.in_chan,
            out_chan=self.in_chan,
            kernel_size=1,
            act_type=self.act_type,
            norm_type=self.norm_type,
            n_freqs=self.n_freqs,
            is2d=True,
        )

    def forward(self, x: torch.Tensor):
        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()

        batch_size, _, time, freq = x.size()
        residual = x

        all_Q = [q(x) for q in self.Queries]  # [B, E, T, F]
        all_K = [k(x) for k in self.Keys]  # [B, E, T, F]
        all_V = [v(x) for v in self.Values]  # [B, C/n_head, T, F]

        Q = torch.cat(all_Q, dim=0)  # [B', E, T, F]    B' = B*n_head
        K = torch.cat(all_K, dim=0)  # [B', E, T, F]
        V = torch.cat(all_V, dim=0)  # [B', C/n_head, T, F]

        Q = Q.transpose(1, 2).flatten(start_dim=2)  # [B', T, E*F]
        K = K.transpose(1, 2).flatten(start_dim=2)  # [B', T, E*F]
        V = V.transpose(1, 2)  # [B', T, C/n_head, F]
        old_shape = V.shape
        V = V.flatten(start_dim=2)  # [B', T, C*F/n_head]
        emb_dim = Q.shape[-1]  # C*F/n_head

        attn_mat = torch.matmul(Q, K.transpose(1, 2)) / (emb_dim**0.5)  # [B', T, T]
        attn_mat = F.softmax(attn_mat, dim=2)  # [B', T, T]
        V = torch.matmul(attn_mat, V)  # [B', T, C*F/n_head]
        V = V.reshape(old_shape)  # [B', T, C/n_head, F]
        V = V.transpose(1, 2)  # [B', C/n_head, T, F]
        emb_dim = V.shape[1]  # C/n_head

        x = V.view([self.n_head, batch_size, emb_dim, time, freq])  # [n_head, B, C/n_head, T, F]
        x = x.transpose(0, 1).contiguous()  # [B, n_head, C/n_head, T, F]

        x = x.view([batch_size, self.n_head * emb_dim, time, freq])  # [B, C, T, F]
        x = self.attn_concat_proj(x)  # [B, C, T, F]

        x = x + residual

        if self.dim == 4:
            x = x.transpose(-2, -1).contiguous()

        return x

class RelativePositionalEncoding(nn.Module):
    def __init__(self, in_channels: int, num_heads: int, maxlen: int, embed_v=False):
        super().__init__()
        self.in_channels = in_channels
        self.num_heads = num_heads
        self.embedding_dim = self.in_channels // self.num_heads
        self.maxlen = maxlen
        self.pe_k = nn.Embedding(num_embeddings=2*maxlen, embedding_dim=self.embedding_dim)
        self.pe_v = nn.Embedding(num_embeddings=2*maxlen, embedding_dim=self.embedding_dim) if embed_v else None
    
    def forward(self, pos_seq: torch.Tensor):
        pos_seq.clamp_(-self.maxlen, self.maxlen - 1)
        pos_seq += self.maxlen
        pe_k_output = self.pe_k(pos_seq)
        pe_v_output = self.pe_v(pos_seq) if self.pe_v is not None else None
        return pe_k_output, pe_v_output

class GA(nn.Module):
    def __init__(self, in_channels: int, num_mha_heads: int, expand_factor: int, dropout_rate: float):
        super().__init__()
        self.block = nn.ModuleDict({
            'DU_MHSA': DU_MHSA(
                num_mha_heads=num_mha_heads, in_channels=in_channels, dropout_rate=dropout_rate),
            'FFN': FFN1D(in_channels=in_channels, expand_factor=expand_factor, dropout_rate=dropout_rate)
        })
    
    def forward(self, x: torch.Tensor, pos_k: torch.Tensor):
        """
        Compute encoded features.
            :param torch.Tensor x: encoded source features (batch, max_time_in, size)
            :param torch.Tensor mask: mask for x (batch, max_time_in)
            :rtype: Tuple[torch.Tensor, torch.Tensor]
        """
        x = self.block['DU_MHSA'](x, pos_k)
        x = self.block['FFN'](x)
        x = x.permute([0, 2, 1])
        return x

class LA(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, expand_factor: int, dropout_rate: float):
        super().__init__()
        self.block = nn.ModuleDict({
            'CLA': CLA(in_channels, kernel_size, dropout_rate),
            'FFN': FFN1D(in_channels=in_channels, expand_factor=expand_factor, dropout_rate=dropout_rate)
        })
    
    def forward(self, x: torch.Tensor):
        x = self.block['CLA'](x)
        x = self.block['FFN'](x)
        return x

class InjectionMultiSum2D(nn.Module):
    """2D version of InjectionMultiSum for [B, C, F, T] tensors"""
    def __init__(self, inp: int, oup: int, kernel: int = 1, norm_type="gLN") -> None:
        super().__init__()
        groups = 1
        if inp == oup:
            groups = inp
        
        # 使用 2D 卷积
        self.local_embedding = nn.Sequential(
            nn.Conv2d(inp, oup, kernel, groups=groups, padding=kernel//2, bias=False),
            normalizations.get(norm_type)(oup)
        )
        self.global_embedding = nn.Sequential(
            nn.Conv2d(inp, oup, kernel, groups=groups, padding=kernel//2, bias=False),
            normalizations.get(norm_type)(oup)
        )
        self.global_act = nn.Sequential(
            nn.Conv2d(inp, oup, kernel, groups=groups, padding=kernel//2, bias=False),
            normalizations.get(norm_type)(oup)
        )
        self.act = nn.Sigmoid()
    def forward(self, x_l, x_g):
        """
        x_g: global features [B, C, F_g, T_g]
        x_l: local features [B, C, F_l, T_l]
        """
        B, C, F, T = x_l.shape
        local_feat = self.local_embedding(x_l)
        global_act = self.global_act(x_g)
        sig_act = torch.nn.functional.interpolate(
            self.act(global_act), size=(F, T), mode="bilinear", align_corners=False
        )
        global_feat = self.global_embedding(x_g)
        global_feat = torch.nn.functional.interpolate(
            global_feat, size=(F, T), mode="bilinear", align_corners=False
        )
        out = local_feat * sig_act + global_feat
        return out

class PromptNetwork(nn.Module):
    def __init__(self, in_channels, expand_factor=4, dropout_rate=0.1, 
                 downsamples=2, Layer_scale_init=1.0e-5):
        """
        Args:
            in_channels: 输入通道数 C
            expand_factor: FFN2D 的扩展因子
            dropout_rate: Dropout 比率
            downsamples: 下采样次数
            Layer_scale_init: Layer Scale 初始化值
        """
        super().__init__()
        self.downsamples = downsamples
        self.downsample_blocks = nn.ModuleList()
        
        for i in range(downsamples):
            block = nn.ModuleDict({
                'ffn': FFN2D(in_channels, expand_factor, dropout_rate, Layer_scale_init),
                'downsample': nn.Conv2d(
                    in_channels, 
                    in_channels, 
                    kernel_size=(2, 1),  # 只在 F 维度下采样
                    stride=(2, 1),       # 只在 F 维度下采样
                    padding=(0, 0)
                )
            })
            self.downsample_blocks.append(block)
        
        # 最后一个 FFN2D
        self.final_ffn = FFN2D(in_channels, expand_factor, dropout_rate, Layer_scale_init)
    
    def forward(self, x):
        """
        Args:
            x: 输入张量，形状为 [B, F, T, C]
        Returns:
            输出张量，形状为 [B, 1, T, C]
        """
        # 多次下采样
        for block in self.downsample_blocks:
            # FFN2D 处理
            x = block['ffn'](x)  # [B, F, T, C]
            # 转换为 [B, C, F, T] 用于 Conv2d
            x = x.permute(0, 3, 1, 2).contiguous()
            # 下采样 F 维度
            x = block['downsample'](x)  # [B, C, F//2, T]
            # 转换回 [B, F//2, T, C]
            x = x.permute(0, 2, 3, 1).contiguous()
        
        x = self.final_ffn(x)  # [B, F//(2^downsamples), T, C]
        x = x.mean(dim=1)  # [B, T, C]
        return x.permute(0, 2, 1).contiguous()  # [B, C, T]

class ATTNFusionCell(nn.Module):
    def __init__(
        self,
        in_chan_a: int,
        in_chan_b: int,
        kernel_size: int = 1,
        is2d: bool = False,
    ):
        super(ATTNFusionCell, self).__init__()
        self.in_chan_a = in_chan_a
        self.in_chan_b = in_chan_b
        self.kernel_size = kernel_size
        self.is2d = is2d

        self.key_embed = ConvNormAct(
            self.in_chan_a,
            self.in_chan_a,
            1,
            groups=self.in_chan_a,
            norm_type="gLN",
            act_type="PReLU",
            bias=False,
            is2d=self.is2d,
        )
        self.value_embed = ConvNormAct(
            self.in_chan_a,
            self.in_chan_a,
            1,
            groups=self.in_chan_a,
            norm_type="gLN",
            bias=False,
            is2d=self.is2d,
        )
        self.attention_embed = ConvNormAct(
            self.in_chan_b,
            self.kernel_size * self.in_chan_a,
            1,
            groups=self.in_chan_a,
            norm_type="gLN",
        )

        self.resize = ConvNormAct(
            self.in_chan_b,
            self.in_chan_a,
            1,
            groups=self.in_chan_a,
            norm_type="gLN",
        )

    def forward(self, tensor_a: torch.Tensor, tensor_b: torch.Tensor):
        """
        Args:
            tensor_a: [B, C, F, T] - 2D 特征（频率-时间）
            tensor_b: [B, C, T] - 1D 特征（时间）
        Returns:
            fused_tensor: [B, C, F, T] - 融合后的特征
        """
        batch_size, C, freq_a, time_a = tensor_a.shape
        _, _, time_b = tensor_b.shape
        
        # 确保时间维度一致
        assert time_a == time_b, f"Time dimensions must match: tensor_a has {time_a}, tensor_b has {time_b}"
        # ========== Resize tensor_b to match tensor_a ==========
        # tensor_b: [B, C, T] -> [B, C, T]
        b_transformed = self.resize(tensor_b)  # [B, C, T]
        
        # 扩展到 [B, C, 1, T] 然后广播到 [B, C, F, T]
        b_transformed = b_transformed.unsqueeze(2)  # [B, C, 1, T]
        b_transformed = b_transformed.expand(-1, -1, freq_a, -1)  # [B, C, F, T]
        # ========== Key-Value Transformation ==========
        k1 = self.key_embed(tensor_a) * b_transformed  # [B, C, F, T]
        v = self.value_embed(tensor_a)  # [B, C, F, T]
        # ========== Attention Generation from 1D tensor_b ==========
        att = self.attention_embed(tensor_b)  # [B, C*K, T]
        
        # Reshape attention
        att = att.reshape(
            batch_size, 
            self.in_chan_a, 
            self.kernel_size, 
            time_b
        )  # [B, C, K, T]
        
        # Average over kernel dimension
        att = att.mean(2, keepdim=False)  # [B, C, T]
        
        # Apply softmax on temporal dimension
        att = torch.softmax(att, dim=-1)  # [B, C, T]
        
        # Expand to match tensor_a's spatial size
        att = att.unsqueeze(2)  # [B, C, 1, T]
        att = att.expand(-1, -1, freq_a, -1)  # [B, C, F, T]
        
        k2 = att * v  # [B, C, F, T]
        # ========== Fusion ==========
        fused_tensor = k1 + k2  # [B, C, F, T]
        return fused_tensor

class FocusBlock(nn.Module):
    def __init__(
        self, 
        in_channels, 
        num_mha_heads, 
        kernel_size, 
        expand_factor,
        tf_both_heads,
        tf_both_hid_dim,
        dropout_rate
    ):
        super().__init__()
        # 对时间维度
        self.time = nn.Sequential(
            GA(in_channels, num_mha_heads, expand_factor, dropout_rate),
            LA(in_channels, kernel_size, expand_factor, dropout_rate)
        )

        # 对频率维度
        self.freq = nn.Sequential(
            GA(in_channels, num_mha_heads, expand_factor, dropout_rate),
            LA(in_channels, kernel_size, expand_factor, dropout_rate)
        )

        self.tf_both = MultiHeadSelfAttention2D(in_channels, 1, tf_both_heads, tf_both_hid_dim)

    def forward(self, x, pos_k_time=None, pos_k_freq=None):
        """
        Args:
            x: 输入张量，形状为 [B, C, F, T]
            pos_k_time: 时间维度的位置编码，用于 GA
            pos_k_freq: 频率维度的位置编码，用于 GA
        Returns:
            输出张量，形状为 [B, C, F, T]
        """
        B, C, F, T = x.shape
        residual = x
        # ========== 时间维度处理 ==========
        # 将 [B, C, F, T] 转换为 [B*F, T, C] 以便对时间维度做attention
        x_time = x.permute(0, 2, 3, 1).contiguous()  # [B, F, T, C]
        x_time = x_time.view(B * F, T, C)  # [B*F, T, C]
        
        # 通过 GA: [B*F, T, C] -> [B*F, C, T]
        # 通过 LA: [B*F, C, T] -> [B*F, T, C]
        x_time = self.time[0](x_time, pos_k_time)  # GA: [B*F, T, C] -> [B*F, C, T]
        x_time = self.time[1](x_time)  # LA: [B*F, C, T] -> [B*F, T, C]
        
        # 恢复形状到 [B, C, F, T]
        x_time = x_time.view(B, F, T, C)  # [B, F, T, C]
        x_time = x_time.permute(0, 3, 1, 2).contiguous()  # [B, C, F, T]
        
        # ========== 频率维度处理 ==========
        # 将 [B, C, F, T] 转换为 [B*T, F, C] 以便对频率维度做attention
        x_freq = x.permute(0, 3, 2, 1).contiguous()  # [B, T, F, C]
        x_freq = x_freq.view(B * T, F, C)  # [B*T, F, C]
        
        # 通过 GA: [B*T, F, C] -> [B*T, C, F]
        # 通过 LA: [B*T, C, F] -> [B*T, F, C]
        x_freq = self.freq[0](x_freq, pos_k_freq)  # GA: [B*T, F, C] -> [B*T, C, F]
        x_freq = self.freq[1](x_freq)  # LA: [B*T, C, F] -> [B*T, F, C]
        
        # 恢复形状到 [B, C, F, T]
        x_freq = x_freq.view(B, T, F, C)  # [B, T, F, C]
        x_freq = x_freq.permute(0, 3, 2, 1).contiguous()  # [B, C, F, T]
        
        # ========== 时频联合处理 ==========
        # MultiHeadSelfAttention2D: [B, C, F, T] -> [B, C, F, T]
        x_tf = self.tf_both(x)  # [B, C, F, T]
        
        # ========== 融合三路结果 ==========
        # 可以选择相加或者其他融合方式
        x_out = x_time + x_freq + x_tf + residual  # [B, C, F, T]
        return x_out
    
class Separator(nn.Module):
    def __init__(
        self, 
        num_stages: int,
        in_channels: int,
        num_mha_heads: int,
        kernel_size: int,
        expand_factor: int,
        tf_both_heads: int,
        tf_both_hid_dim: int,
        dropout_rate: float,
        relative_positional_encoding: dict = None
    ):
        super().__init__()
        
        self.num_stages = num_stages
        self.in_channels = in_channels
        
        self.pos_emb_time = RelativePositionalEncoding(in_channels, num_mha_heads, 2000)
        self.pos_emb_freq = RelativePositionalEncoding(in_channels, num_mha_heads, 2000)
        
        # Encoder stages with FocusBlock
        self.enc_stages = nn.ModuleList()
        self.downsample_layers = nn.ModuleList()
        
        for i in range(self.num_stages):
            # FocusBlock for encoding
            self.enc_stages.append(
                FocusBlock(
                    in_channels=in_channels,
                    num_mha_heads=num_mha_heads,
                    kernel_size=kernel_size,
                    expand_factor=expand_factor,
                    tf_both_heads=tf_both_heads,
                    tf_both_hid_dim=tf_both_hid_dim,
                    dropout_rate=dropout_rate
                )
            )
            
            # Downsample layer (F//2, T//2)
            if i < num_stages - 1:  # 最后一层不需要下采样
                self.downsample_layers.append(
                    nn.Sequential(
                        nn.Conv2d(
                            in_channels, 
                            in_channels, 
                            kernel_size=3, 
                            stride=2, 
                            padding=1,
                            groups=in_channels  # depthwise
                        ),
                        nn.GroupNorm(1, in_channels)
                    )
                )
        
        # Bottleneck with global processing
        self.bottleneck = FocusBlock(
            in_channels=in_channels,
            num_mha_heads=num_mha_heads,
            kernel_size=kernel_size,
            expand_factor=expand_factor,
            tf_both_heads=tf_both_heads,
            tf_both_hid_dim=tf_both_hid_dim,
            dropout_rate=dropout_rate
        )
        
        # Top-down fusion for skip connections
        self.loc_glo_fus = nn.ModuleList()
        for i in range(self.num_stages):
            self.loc_glo_fus.append(
                InjectionMultiSum2D(in_channels, in_channels, kernel=5)
            )
        
        # Decoder stages with FocusBlock
        self.upsample_fusion = torch.nn.ModuleList()
        self.dec_stages = torch.nn.ModuleList()
        
        for i in range(self.num_stages):
            # Upsample + fusion
            if i < self.num_stages - 1:  # 除了第一个解码层
                self.upsample_fusion.append(InjectionMultiSum2D(in_channels, in_channels, kernel=5))
            else:
                self.upsample_fusion.append(nn.Identity())  # 第一个解码层不需要上采样
            
            # FocusBlock for decoding
            self.dec_stages.append(
                FocusBlock(
                    in_channels=in_channels,
                    num_mha_heads=num_mha_heads,
                    kernel_size=kernel_size,
                    expand_factor=expand_factor,
                    tf_both_heads=tf_both_heads,
                    tf_both_hid_dim=tf_both_hid_dim,
                    dropout_rate=dropout_rate
                )
            )

    def forward(self, x: torch.Tensor):
        '''
        x: [B, C, F, T]
        Returns:
            last_stage_output: [B, C, F, T]
            each_stage_outputs: list of intermediate outputs
        '''
        B, C, F, T = x.shape

        # Calculate minimum size after all downsamples
        F_min = F // (2 ** self.num_stages)
        T_min = T // (2 ** self.num_stages)
        
        # ========== Position Encoding ==========
        # Position encoding for time dimension
        pos_seq_time = torch.arange(0, T_min).long().to(x.device)
        pos_seq_time = pos_seq_time[:, None] - pos_seq_time[None, :]
        pos_k_time, _ = self.pos_emb_time(pos_seq_time)
        
        # Position encoding for frequency dimension
        pos_seq_freq = torch.arange(0, F_min).long().to(x.device)
        pos_seq_freq = pos_seq_freq[:, None] - pos_seq_freq[None, :]
        pos_k_freq, _ = self.pos_emb_freq(pos_seq_freq)
        
        # ========== Encoder Part ==========
        skip_connections = []
        
        # Initialize fusion_x for aggregating multi-scale features
        fusion_x = torch.zeros(
            [B, C, F_min, T_min], 
            dtype=x.dtype,
            device=x.device
        )
        
        for idx in range(self.num_stages):
            # FocusBlock encoding
            x = self.enc_stages[idx](x, pos_k_time, pos_k_freq)
            skip_connections.append(x)
            
            # Aggregate to minimum resolution for global context
            x_pooled = torch.nn.functional.adaptive_avg_pool2d(x, (F_min, T_min))
            fusion_x = fusion_x + x_pooled
            
            # Downsample
            if idx < self.num_stages - 1:
                x = self.downsample_layers[idx](x)  # [B, C, F//2, T//2]
        
        # ========== Bottleneck ==========
        # Use aggregated multi-scale features as bottleneck input
        global_context = self.bottleneck(fusion_x, pos_k_time, pos_k_freq)
        
        # ========== Top-down Global Fusion ==========
        # Fuse global context with skip connections
        fusion_skip = []
        for idx in range(self.num_stages):
            fused = self.loc_glo_fus[idx](skip_connections[idx], global_context)
            fusion_skip.append(fused)
        
        # ========== Decoder Part ==========
        each_stage_outputs = []
        
        for idx in range(self.num_stages):
            # 先进行上采样（如果需要）
            if idx > 0:  # 第一次迭代时 x 已经是最小分辨率，不需要上采样
                # Reverse indexing for skip connections
                idx_enc = self.num_stages - (idx + 1)
                x = self.upsample_fusion[idx-1](fusion_skip[idx_enc], x)
            
            # FocusBlock decoding
            x = self.dec_stages[idx](x, pos_k_time, pos_k_freq)
        
        last_stage_output = x
        
        return last_stage_output, each_stage_outputs

class Focus(BaseModel):
    def __init__(
        self, 
        # STFT参数
        stft_win: int = 512,
        stft_hop: int = 128,
        
        # 基础通道参数
        feature_dim: int = 512,
        bn_kernel_size: int = 3,

        # PromptNetwork参数
        prompt_downsamples: int = 2,
        prompt_expand_factor: int = 4,
        prompt_dropout_rate: float = 0.1,
        Layer_scale_init: float = 1.0e-5,

        # Fusion参数
        fusion_kernel_size: int = 4,
        
        # Separator参数
        num_stages: int = 4,
        num_mha_heads: int = 8,
        kernel_size: int = 3,
        expand_factor: int = 4,
        tf_both_heads: int = 4,
        tf_both_hid_dim: int = 4,
        dropout_rate: float = 0.1,
        
        # 其他参数
        num_spks: int = 2,
        sample_rate: int = 16000,
    ):
        super(Focus, self).__init__(sample_rate=sample_rate)
        
        # Parameters
        self.stft_win = stft_win
        self.stft_hop = stft_hop
        self.enc_dim = self.stft_win // 2 + 1  # STFT频率维度
        self.feature_dim = feature_dim
        self.num_spks = num_spks
        self.eps = torch.finfo(torch.float32).eps

        # Bottleneck for AIR (mixture)
        self.air_bottleneck = ConvNormAct(
            in_chan=2,  # 实部和虚部
            out_chan=self.feature_dim,
            kernel_size=bn_kernel_size,
            norm_type="gLN",
            xavier_init=True,
            bias=False,
            is2d=True,
            eps=self.eps,
        )

        # Bottleneck for Prompt (reference signal)
        self.prompt_bottleneck = ConvNormAct(
            in_chan=2,  # 实部和虚部
            out_chan=self.feature_dim,
            kernel_size=bn_kernel_size,
            norm_type="gLN",
            xavier_init=True,
            bias=False,
            is2d=True,
            eps=self.eps,
        )

        # Prompt Network - 提取参考信号特征
        self.prompt_network = PromptNetwork(
            in_channels=self.feature_dim,
            expand_factor=prompt_expand_factor,
            dropout_rate=prompt_dropout_rate,
            downsamples=prompt_downsamples,
            Layer_scale_init=Layer_scale_init,
        )

        # Fusion Network - 融合混合信号和参考信号特征
        self.fusion_network = ATTNFusionCell(
            in_chan_a=self.feature_dim,  # AIR特征
            in_chan_b=self.feature_dim,  # Prompt特征
            kernel_size=fusion_kernel_size,
            is2d=True,
        )

        # Separator - 主分离网络
        self.separator = Separator(
            num_stages=num_stages,
            in_channels=self.feature_dim,
            num_mha_heads=num_mha_heads,
            kernel_size=kernel_size,
            expand_factor=expand_factor,
            tf_both_heads=tf_both_heads,
            tf_both_hid_dim=tf_both_hid_dim,
            dropout_rate=dropout_rate,
        )

        # Mask Network - 生成分离mask
        self.mask_network = nn.Sequential(
            nn.PReLU(),
            ConvNormAct(
                in_chan=self.feature_dim,
                out_chan=self.feature_dim * self.num_spks,
                kernel_size=1,
                act_type="ReLU",
                is2d=True,
            ),
        )

        # Decoder
        self.decoder = nn.ConvTranspose2d(
                in_channels=self.feature_dim,
                out_channels=2,
                kernel_size=bn_kernel_size,
                stride=1,
                padding=(bn_kernel_size - 1) // 2,
                bias=False,
            )
        torch.nn.init.xavier_uniform_(self.decoder.weight)

    def forward(self, mixture: torch.Tensor, reference: torch.Tensor):
        """
        Args:
            mixture: [B, T] - 混合信号
            reference: [B, T] - 参考信号（不能为None）
        Returns:
            separated: [B, num_spks, T] - 分离后的信号
        """

        # 检查输入维度
        if mixture.dim() == 1:
            mixture = mixture.unsqueeze(0)  # [T] -> [1, T]
        if reference.dim() == 1:
            reference = reference.unsqueeze(0)  # [T] -> [1, T]

        assert mixture.dim() == 2, f"Expected mixture to be 2D [B, T], got {mixture.shape}"
        assert reference.dim() == 2, f"Expected reference to be 2D [B, T], got {reference.shape}"
        
        B = mixture.size(0)
        
        # ========== STFT ==========
        # 对混合信号做STFT
        mix_stft = torch.stft(
            mixture,
            n_fft=self.stft_win,
            hop_length=self.stft_hop,
            win_length=self.stft_win,
            window=torch.hann_window(self.stft_win).to(mixture.device),
            return_complex=True,
        )  # [B, F, T]

        # 对参考信号做STFT
        ref_stft = torch.stft(
            reference,
            n_fft=self.stft_win,
            hop_length=self.stft_hop,
            win_length=self.stft_win,
            window=torch.hann_window(self.stft_win).to(reference.device),
            return_complex=True,
        )  # [B, F, T]

        # 分离实部和虚部: [B, F, T] -> [B, 2, F, T]
        mix_feat = torch.stack([mix_stft.real, mix_stft.imag], dim=1)
        ref_feat = torch.stack([ref_stft.real, ref_stft.imag], dim=1)

        B, _, F, T = mix_feat.shape
        
        # ========== Bottleneck ==========
        mix_encoded = self.air_bottleneck(mix_feat)  # [B, C, F, T]
        ref_encoded = self.prompt_bottleneck(ref_feat)  # [B, C, F, T]

        # ========== Prompt Network ==========
        # 从参考信号提取全局特征: [B, C, F, T] -> [B, C, T]
        prompt_feat = self.prompt_network(ref_encoded.permute(0, 2, 3, 1))  # [B, C, T]
        
        # ========== Fusion ==========
        # 融合混合信号和参考信号特征: [B, C, F, T] + [B, C, T] -> [B, C, F, T]
        fused_feat = self.fusion_network(mix_encoded, prompt_feat)
        
        # ========== Separation ==========
        # 主分离网络: [B, C, F, T] -> [B, C, F, T]
        separated_feat, _ = self.separator(fused_feat)
        
        # ========== Mask Generation ==========
        # 生成mask: [B, C, F, T] -> [B, C*num_spks, F, T]
        masks = self.mask_network(separated_feat)
        masks = masks.view(B, self.num_spks, 2, self.feature_dim // 2, F, T)  # [B, num_spks, 2, F, T]
        mix_encoded = mix_encoded.view(B, 2, self.feature_dim // 2, F, T)  # [B, 2, C, F, T]
        mask_real = masks[:, :, 0]  # B, n_src, C/2, F, T
        mask_imag = masks[:, :, 1]  # B, n_src, C/2, F, T
        emb_real = mix_encoded[:, 0].unsqueeze(1)  # B, 1, C/2, F, T
        emb_imag = mix_encoded[:, 1].unsqueeze(1)  # B, 1, C/2, F, T

        est_spec_real = emb_real * mask_real - emb_imag * mask_imag  # B, n_src, C/2, F, T
        est_spec_imag = emb_real * mask_imag + emb_imag * mask_real  # B, n_src, C/2, F, T

        separated_audio_embedding = torch.cat([est_spec_real, est_spec_imag], 2)  # B, n_src, C, F, T
        decoded_separated_audio = self.decoder(separated_audio_embedding.view(B*self.num_spks, -1, F, T)).view(B*self.num_spks, 2, F, T)  # B*n_src, 2, F, T
        spec = torch.complex(decoded_separated_audio[:, 0], decoded_separated_audio[:, 1])  # B*n_src, F, T

        separated_audio = torch.istft(
            spec,
            n_fft=self.stft_win,
            hop_length=self.stft_hop,
            win_length=self.stft_win,
            window=torch.hann_window(self.stft_win).to(spec.device),
            length=mixture.size(1),
        )  # B*n_src, T

        return separated_audio.view(B, self.num_spks, -1)  # B, n_src, T

    def get_model_args(self):
        model_args = {"n_src": 2}
        return model_args
