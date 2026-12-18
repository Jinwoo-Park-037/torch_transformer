import torch
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from tokenizers.models import BPE


# Will finish this later
# 배치 단위로 받은 데이터셋을 학습 텐서로 합치는 함수, make_collate_fn 안에 넣어서
# 함수를 변수로 받기
def make_collate_fn(pad_id: int = 0, label_pad_id: int=0):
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



def train_transformer(model, train_ds: Dataset, batch_size, tokenizer):
    # 데이터셋 토크나이징하기
    


    # DataLoader 만들기
    train_loader = DataLoader(
        train_ds,
        batch_size = batch_size,
        shuffle=True,
        collate_fn = make_collate_fn(pad_id=model.src_pad_idx, label_pad_id = model.trg_pad_idx)
    )



# 이것도 다음에 만들어보기 (나중에 Trainer 객체로 바꿀 예정)
def evaluate_model():




