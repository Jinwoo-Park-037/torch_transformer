import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from google.colab import drive
drive.mount('/content/drive')

# add init file to make it a module
import os

folder = '/content/drive/MyDrive/Academics/대학원 준비/AI 공부/논문 코드/transformer'

open(os.path.join(folder, '__init__.py'), 'a').close()

path = '/content/drive/My Drive/Academics/대학원 준비/AI 공부/논문 코드'

sys.path.insert(0, path)

from transformer.Modules import ScaledDotProductAttention


class MultiHeadAttention(nn.Module):
    ''' Multi-Head Attention module '''
    '''
        Parameters:
        n_head = number of attention heads
        d_model = dimension of each token
        d_k = dimension of key vector after dividing by n_head
        d_v = dimension of value vector after dividing by n_head

        d_k * n_head = size of each query, key, value vector after projection
    '''
    def __init__(self, n_head, d_model, d_k, d_v, dropout = 0.1):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        # Create linear layers representing learnable projection matrices W_q, W_k, W_v
        # d_model = n_head * d_k, 즉 (d_model, d_model)이 보통 쓰이는 구조, 그러나 바꿀 수 있음
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias = False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias = False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias = False)

        # fully connected linear layer, 다시 원래 토큰 크기로 변환하기
        self.fc = nn.Linear(n_head * d_v, d_model, bias = False)

        # attention layer
        self.attention = ScaledDotProductAttention(temperature = d_k ** 0.5)

        # dropout layer
        self.dropout = nn.Dropout(dropout)

        # layernorm layer (정규화)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)



    def forward(self, q, k, v, mask = None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        # batch size, length of q, k, v
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        # residual connection (skip connection) -> Y = F(X) + X
        residual = q

        # Pass through pre-attention projection to create key, query, value
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_qs(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_qs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose to adjust shape for attention dot product
        '''
            attention input has shape (batch_size, num_heads, seq_len, token_size) as opposed to
            the pre-attention output shape (batch_size, seq_len, num_heads, token_size)
        '''
        q, k, v = q.transpose(1, 2), k.transpose(1,2), v.transpose(1,2)

        # (batch, len, len) -> (batch, 1, len, len)
        if mask is not None:
            mask = mask.unsqueeze(1)       # the size 1 dimension can be broadcasted into num_heads, thus the same mask being applied to all attention heads

        # calculate attention scores
        q, attn = self.attention(q, k, v, mask = mask)

        # fully connected layer -> dropout layer
        q = self.dropout(self.fc(q))

        # skip / residual connection
        q += residual

        # layernorm
        q = self.layer_norm(q)

        return q, attn


class PositionwiseFeedForward(nn.Module):
    '''
        d_in : input / output dimension
        d_hid : hidden layer dimension
    '''
    def __init__(self, d_in, d_hid, dropout=0.1):
        super().__init__()
        # Linear feed forward
        self.w_1 = nn.Linear(d_in, d_hid)   # position-wise
        self.w_2 = nn.Linear(d_hid, d_in)

        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    '''
        FFN(x) = max(0, x * W + b) * W + b
        y = x + dropout(FFN(x))  <- residual connection
        y = layernorm(y)
    '''
    def forward(self, x):
        residual = x

        # FFN(x) with dropout, two linear layers used sequentially
        x = self.w_2(F.relu(self.w_1(x)))
        x = self.dropout(x)

        # residual connection
        x += residual

        # layer norm
        x = self.layer_norm(x)

        # return final position-wise feedforward networked output as a tensor
        # tensor shape ()
        return x