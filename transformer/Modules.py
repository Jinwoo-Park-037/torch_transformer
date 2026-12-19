import torch
import torch.nn as nn
import torch.nn.functional as F      # library often used for softmax, relu, etc
import transformer

# Inheriting from the nn.Module class grants train/test mode, device selection, parameter attributes (weight and bias), etc
class ScaledDotProductAttention(nn.Module):

    """
        constructor where 'temperature' is the tendency to choose a more unpredictable, unlikely answer
        but here it will be initialized as d_k ** 0.5 anyway...
    """
    def __init__(self, temperature, attn_dropout=0.1):
        # call parent constructor
        super().__init__()

        # create attributes, self.dropout is a dropout layer
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)


    """
        q, k, v tensors each have a shape of (batch_size, attention_heads, sequence_len, d_k or d_v)

        batch_size: how many batches the transformer take at once
        attention_heads: how many attention heads the transformer model has
        sequence_len: how many tokens/words per sequence
        d_k or d_v: how many numbers each tokens are represented by (I.E. embedding dimension per token)
    """
    def forward(self, q, k, v, mask=None):
        # dividing by self.temperature = dividing by sqrt of key vector dimension
        """
            .transpose(2, 3) changes the last two dimensions of the key matrix
            .transpose(-1, -2) would also work

        """
        # becomes (batch_size, attention_heads, seq_len, seq_len)
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        if mask is not None:
            """
                tensor.masked_fill(mask, fill)

                mask: boolean indicating which values to mask (replace with fill value)
                fill: value to replace with
            """
            print("attn:", attn.shape, "mask:", mask.shape)
            attn = attn.masked_fill(mask == 0, -1e9)

        # 확률값 구하기
        attn = self.dropout(F.softmax(attn, dim=-1))    # softmax over the last dimension

        # 확률값으로 문맥 (V) 반영하기 -> (batch_size, attention_heads, seq_len, d_v)
        output = torch.matmul(attn, v)

        # (batch_size, attention_heads, seq_len, d_v) -> (batch_size, seq_len, attention_heads, d_v)
        output = torch.transpose(output, 1, 2)

        # 어텐션 헤드 합치기 
        # (batch_size, seq_len, attention_heads, d_v) -> (batch_size, seq_len, attention_heads * d_v)
        output = output.contiguous().view(output.size(0), output.size(1), -1)
        '''
            output: (batch_size, seq_len, attention_heads * d_v)
            attn: (batch_size, attention_heads, seq_len, seq_len) -> attention weights
        '''
        return output, attn