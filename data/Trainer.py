import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from tokenizers.models import BPE


# Will finish this later
# 배치 단위로 받은 데이터셋을 학습 텐서로 합치는 함수, make_collate_fn 안에 넣어서
# 함수를 변수로 받기
def make_collate_fn(pad_id: int = 0, label_pad_id: int=-100):
    # 데이터셋 배치를 받고 하나로 병합하기
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        # 직사각형 텐서 형태를 위해 모든 샘플의 길이를 가장 긴 샘플에 맞추기 (패딩을 활용)
        # 이게 곧 각 배치의 seq_len이 됨
        max_dl = max(len(x['dialogue']) for x in batch)
        max_sm = max(len(x['summary']) for x in batch)

        # 입력값 배치, 입력값 패딩 마스크, 라벨 배치
        input_ids, input_pad_mask, labels = [], [], []

        for x in batch:
            dialogue = list(x['dialogue'])
            summary = list(x['summary'])

            # 입력값에 패딩 추가하기
            dl_pad_len = max_dl - len(dialogue)
            input_ids.append(dialogue + [pad_id] * dl_pad_len)
            # 입력값에는 추가적으로 모델이 패딩을 구분할 수 있도록 마스크가 필요함
            input_pad_mask.append([False] * len(dialogue) + [True] * dl_pad_len)

            # 출력값에 패딩 추가하기
            sm_pad_len = max_sm - len(summary)
            labels.append(summary + [label_pad_id] * sm_pad_len)

        # 패딩 추가한 배치 반환하기 (batch_size, seq_len, token_dim)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),

            "pad_mask": torch.tensor(input_pad_mask, dtype=torch.bool),

            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate_fn

def encode_batch_ids(texts: list[str], tokenizer, max_length: int):
    encodings = tokenizer.encode_batch(texts)
    return [enc.ids[:max_length] for enc in encodings]


def train_transformer(model, train_ds: Dataset, batch_size, tokenizer, epochs, lr, device, return_attns=False):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index = -100)

    # 데이터셋 토크나이징하기
    # TODO: 저장하고 불러오는 코드 만들기
    tokenized_ds = train_ds.map(
        lambda batch : {
            'dialogue' : encode_batch_ids(batch['dialogue'], tokenizer, max_length = 512),
            'summary' : encode_batch_ids(batch['summary'], tokenizer, max_length = 512)
        },
        batched=True
    )

    
    # DataLoader 만들기
    train_loader = DataLoader(
        tokenized_ds,
        batch_size = batch_size,
        shuffle=True,
        collate_fn = make_collate_fn(pad_id=model.src_pad_idx, label_pad_id = -100) 
        # CrossEntropyLoss 기준 손실 함수에서 패딩을 배제하도록 -100로 지정
    )


    # 훈련 시키기
    for epoch in range(1, epochs + 1):
        # training mode
        model.train()
        total_loss = 0.0

        # 배치별로 훈련하기
        for batch in train_loader:
            # 각각 (batch_size, seq_len)이고, 라벨과 src의 시퀀스 길이는 다름
            src_ids = batch['input_ids'].to(device)          # (B, S_in)
            src_pad_mask = batch["pad_mask"].to(device)     # (B, S_in)
            labels = batch["labels"].to(device)             # (B, S_out)

            # 교사 강요: 정답 한칸씩 밀어서 디코더 입력 생성하기
            decoder_input_ids = labels[:, :-1].clone()
            targets = labels[:, 1:].contiguous()

            # decoder_input_ids에 -100 (패딩)을 처리하기 위해 임시로 pad_id로 바꾸기
            decoder_input_ids = torch.where(
                decoder_input_ids == -100,
                torch.full_like(decoder_input_ids, model.trg_pad_idx),
                decoder_input_ids,
            )

            # 패딩 마스크 만들기
            trg_pad_mask = (decoder_input_ids == model.trg_pad_idx)

            # clear computational graph
            optimizer.zero_grad()

            # forward pass
            logits = model(
                src_seq=src_ids,
                trg_seq=decoder_input_ids,
                return_attns=return_attns
            )

            # 손실 함수 구하기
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

        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}/{epochs} | Train Loss: {avg_loss:.4f}")

    return model

# TODO: 이것도 다음에 만들어보기 (나중에 Trainer 객체로 바꿀 예정)
# def evaluate_model():




