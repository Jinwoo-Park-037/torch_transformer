from transformer.Models import Transformer
import torch
import torch.nn as nn
import torch.nn.functional as F

model = Transformer(
    100, 100, 0, 0,
    d_word_vec = 512, d_model = 512, d_inner = 2048,
    n_layers = 6, n_head = 8, d_k = 64, d_v = 64,
    dropout = 0.1, n_position = 200, trg_emb_prj_weight_sharing = True,
    emb_src_trg_weight_sharing = True, scale_emb_or_prj = 'prj'
)

# Works!!
print(model)
