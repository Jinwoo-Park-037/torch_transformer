import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from tokenizers.models import BPE
import datasets
import os
import logging
import pandas as pd


# 배치 단위로 받은 데이터셋을 학습 텐서로 합치는 함수, make_collate_fn 안에 넣어서
# 함수를 변수로 받기
def make_collate_fn(pad_id: int = 0, label_pad_id: int=0):
    # 데이터셋 배치를 받고 하나로 병합하기
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # 직사각형 텐서 형태를 위해 모든 샘플의 길이를 가장 긴 샘플에 맞추기 (패딩을 활용)
        # 이게 곧 각 배치의 seq_len이 됨
        max_dl = max(len(x['dialogue']) for x in batch)
        max_sm = max(len(x['summary']) for x in batch)

        # 입력값 배치, 라벨 배치
        input_ids, labels = [], []

        for x in batch:
            dialogue = list(x['dialogue'])
            summary = list(x['summary'])

            # 입력값에 패딩 추가하기
            dl_pad_len = max_dl - len(dialogue)
            input_ids.append(dialogue + [pad_id] * dl_pad_len)

            # 출력값에 패딩 추가하기
            sm_pad_len = max_sm - len(summary)
            labels.append(summary + [label_pad_id] * sm_pad_len)

        # 패딩 추가한 배치 반환하기 (batch_size, seq_len, token_dim)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),

            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate_fn

def encode_batch_ids(texts: list[str], tokenizer, max_length: int):
    encodings = tokenizer.encode_batch(texts)
    return [enc.ids[:max_length] for enc in encodings]


def train_transformer(model, train_ds: Dataset, batch_size, tokenizer, epochs, lr, device, return_attns=False, path = './'):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index = model.trg_pad_idx)

    logger = logging.getLogger(__name__)

    # 데이터셋 토크나이징하기
    dataset_path = os.path.join(path, 'tokenized_dataset')

    if os.path.exists(dataset_path):
        # 토큰화된 데이터셋 불러오기
        tokenized_ds = datasets.load_from_disk(dataset_path)
        logger.info('imported tokenized dataset')
    else:
        tokenized_ds = train_ds.map(
            lambda batch : {
                'dialogue' : encode_batch_ids(batch['dialogue'], tokenizer, max_length = 512),
                'summary' : encode_batch_ids(batch['summary'], tokenizer, max_length = 512)
            },
            batched=True
        )
        logger.info(f'no tokenized dataset, created one in {dataset_path}')

        # 토큰화된 데이터셋 저장하기
        tokenized_ds.save_to_disk(dataset_path)

    
    # DataLoader 만들기
    train_loader = DataLoader(
        tokenized_ds,
        batch_size = batch_size,
        shuffle=True,
        collate_fn = make_collate_fn(pad_id=model.src_pad_idx, label_pad_id = model.trg_pad_idx) 
    )


    # 훈련 시키기
    for epoch in range(1, epochs + 1):
        # training mode
        model.train()
        total_loss = 0.0
        count = 0

        # 배치별로 훈련하기
        for batch in train_loader:
            # 각각 (batch_size, seq_len)이고, 라벨과 src의 시퀀스 길이는 다름
            src_ids = batch['input_ids'].to(device)          # (B, S_in)
            labels = batch["labels"].to(device)             # (B, S_out)

            # 교사 강요: 정답 한칸씩 밀어서 디코더 입력 생성하기
            decoder_input_ids = labels[:, :-1].clone()
            targets = labels[:, 1:].contiguous()

            # clear computational graph
            optimizer.zero_grad()

            # forward pass
            logits = model(
                src_seq=src_ids,
                trg_seq=decoder_input_ids,
                return_attns=return_attns,
                train = True
            )

            # 손실 함수 구하기, logits을 (N, C) 형태로, targets를 N 형태로 합쳐서 계산
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            # back propagation
            loss.backward()

            # 기울기 폭발 방지
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

            count += 1
            if ((count) % 4000 == 0):
                logging.info(f'{count} sequences completed')

        avg_loss = total_loss / max(len(train_loader), 1)
        logging.info(f"Epoch {epoch}/{epochs} | Train Loss: {avg_loss:.4f}")

        # Save model
        try:
            model_path = os.path.join(path, 'saved_models')

            # 폴더 없으면 만들기
            if not os.path.exists(model_path):
                os.makedirs(model_path, exist_ok=True)

            # 모델 저장하기
            torch.save(model.state_dict(), os.path.join(model_path, 'transformer_weights_v1.pt'))

            logging.info(f'Saved model to {model_path}')

        except Exception:
            print(Exception)

        
    return model


def evaluate_model(model, test_ds, batch_size, tokenizer, device, path = './'):
    logger = logging.getLogger(__name__)
    
    # 데이터셋 토크나이징하기
    dataset_path = os.path.join(path, 'tokenized_test_dataset')

    # 모델 결과값 저장, 나중에 .csv 파일로 바꾸기
    results = {
        'dialogue': [],
        'summary': [],
        'prediction': []
    }



    if os.path.exists(dataset_path):
        # 토큰화된 데이터셋 불러오기
        tokenized_ds = datasets.load_from_disk(dataset_path)
        logger.info('imported tokenized dataset for testing')
    else:
        tokenized_ds = test_ds.map(
            lambda batch : {
                'dialogue' : encode_batch_ids(batch['dialogue'], tokenizer, max_length = 512),
                'summary' : encode_batch_ids(batch['summary'], tokenizer, max_length = 512)
            },
            batched=True
        )
        logger.info(f'no tokenized dataset, created one in {dataset_path}')

        # 토큰화된 데이터셋 저장하기
        tokenized_ds.save_to_disk(dataset_path)

    
    # DataLoader 만들기
    test_loader = DataLoader(
        tokenized_ds,
        batch_size = batch_size,
        shuffle=False,
        collate_fn = make_collate_fn(pad_id=model.src_pad_idx, label_pad_id = model.trg_pad_idx) 
    )


    # autograd 비활성화
    with torch.no_grad():
        for batch in test_loader:
            src_ids = batch['input_ids'].to(device)
            labels = batch['dialogue'].to(device)

            results['dialogue'].extend(tokenizer.batch_decode(src_ids, skip_special_tokens = True))
            results['summary'].extend(tokenizer.batch_decode(labels, skip_special_tokens = True))
        

    return 


