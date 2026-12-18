import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence


# Will finish this later
# 배치 단위로 받은 데이터셋을 학습 텐서로 합치는 함수, make_collate_fn 안에 넣어서
# 함수를 변수로 받기
def make_collate_fn(pad_id: int = 0):
    # 데이터셋 배치를 받고 하나로 병합하기
    def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        seqs = 



# 다음에 만들어보기
def train_transformer():



# 이것도 다음에 만들어보기 (나중에 Trainer 객체로 바꿀 예정)
def evaluate_model():




