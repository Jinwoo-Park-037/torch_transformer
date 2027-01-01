from transformer.Models import Transformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from data.Trainer import make_collate_fn
from torch.utils.data import DataLoader, Dataset
import os
import datasets
import Tokenizer

test_ds = datasets.load_dataset("knkarthick/samsum")

model = Transformer(
    100, 100, 0, 0,
    d_word_vec = 512, d_model = 512, d_inner = 2048,
    n_layers = 6, n_head = 8, d_k = 64, d_v = 64,
    dropout = 0.1, n_position = 200, trg_emb_prj_weight_sharing = True,
    emb_src_trg_weight_sharing = True, scale_emb_or_prj = 'prj'
)

# 데이터셋 토크나이징하기
dataset_path = os.path.join('./resources', 'tokenized_dataset')
tokenizer = Tokenizer.from_file(os.path.join('./resources', 'tokenizer.json'))

if os.path.exists(dataset_path):
    # 토큰화된 데이터셋 불러오기
    tokenized_ds = datasets.load_from_disk(dataset_path)

else:
    tokenized_ds = test_ds.map(
        lambda batch : {
            'dialogue' : encode_batch_ids(batch['dialogue'], tokenizer, max_length = 512),
            'summary' : encode_batch_ids(batch['summary'], tokenizer, max_length = 512)
        },
        batched=True
    )
    # 토큰화된 데이터셋 저장하기
    tokenized_ds.save_to_disk(dataset_path)

# DataLoader 만들기
test_loader = DataLoader(
    tokenized_ds,
    batch_size = 4,
    shuffle=True,
    collate_fn = make_collate_fn(pad_id=model.src_pad_idx, label_pad_id = model.trg_pad_idx) 
)

results = {
    'dialogue': [],
    'summary': [],
    'prediction': []
}

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# autograd 비활성화
with torch.no_grad():
    for batch in test_loader:
        print(batch)
        src_ids = batch['input_ids'].to(device)
        labels = batch['dialogue'].to(device)

        src_lists = src_ids.detach().cpu().tolist()
        label_lists = [
            [tok_id for tok_id in seq if tok_id >= 0]  # -100 (ignore_index) 등 음수 ID 방어
            for seq in labels.detach().cpu().tolist()
        ]

        results["dialogue"].extend(
            tokenizer.decode_batch(src_lists, skip_special_tokens=True)
        )
        results["summary"].extend(
            tokenizer.decode_batch(label_lists, skip_special_tokens=True)
        )

        predictions = [model(src_id) for src_id in src_ids].cpu().tolist()

        results['prediction'].extend(
            tokenizer.decode_batch(predictions, skip_special_tokens=True)
        )

        break
        
print(results)
        