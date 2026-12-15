import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
from google.colab import drive
drive.mount('/content/drive')
import sys

path = '/content/drive/My Drive/Academics/대학원 준비/AI 공부/논문 코드'

sys.path.insert(0, path)

from transformer.Sublayers import MultiHeadAttention, PositionwiseFeedForward

class EncoderLayer(nn.Module):

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        # call parent function
        super(EncoderLayer, self).__init__()

        # attention layer and FFN
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input, slf_attn_mask=None):
        # insert token sequence into the attention layer
        enc_output, enc_slf_attn = self.slf_attn(
            enc_input, enc_input, enc_input, mask=slf_attn_mask
        )

        # insert attention layer output into feedforward network
        enc_output = self.pos_ffn(enc_output)
        

        # attention weights
        return enc_output, enc_slf_attn


class DecoderLayer(nn.Module):
    # Three layers, two attention and one ffn

    def __init__(self, d_model, d_inner, n_head, d_k, d_v, dropout=0.1):
        # Parent class constructor
        super(DecoderLayer, self).__init__()

        # two self attention layers, one ffn
        '''
            One att.layer is for looking at previously generated tokens to generate the next
            Another att.layer is for looking at the source input as reference
        '''
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.enc_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    '''
        dec_input: Decoder input, previously generated sequence for slf_attn layer
        enc_output: Encoder output, contextualized feature representation vector of original text,
            for enc_attn layer
        slf_attn_mask: Mask for slf_attn layer
        dec_enc_attn_mask: Mask for enc_attn layer
    '''
    def forward(
            self, dec_input, enc_output, slf_attn_mask=None, dec_enc_attn_mask=None
    ):
        # Self attention layer with decoder output only, self attention layer with decoder & encoder output, positional FFN
        '''
            What should I create/look for (Query) -> trying to create/look for values for next decoder output
            What do I have (Key) -> provided from previous decoder output
            What values does that token provide? -> values from previous decoder output 
        '''
        dec_output, dec_slf_attn = self.slf_attn(
            dec_input, dec_input, dec_input, mask=slf_attn_mask
        )
        '''
            What should I create/look for (Query) -> decoder output
            What options do I have (Key) -> encoder output
            What information does that option provide (Value) -> encoder output
        '''
        
        dec_output, dec_enc_attn = self.enc_attn(
            dec_output, enc_output, enc_output, mask=dec_enc_attn_mask
        )

        # Positional encoding
        dec_output = self.pos_ffn(dec_output)
        
        
        return dec_output, dec_slf_attn, dec_enc_attn