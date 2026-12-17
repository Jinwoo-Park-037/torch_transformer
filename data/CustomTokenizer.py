import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from tokenizers.models import BPE

# BpeTrainer doesn't exist from tokenizers v1.0 onwards
from tokenizers.trainers import BpeTrainer

import os

# Create iterator for tokenizer training
def TrainIterator(dataset, batch_size):
    for i in range(0, len(dataset), batch_size):
        # batch_size number of sequences
        batch = dataset['train'][i : i + batch_size]
        # list(str) + list(str) = gets appended as one list
        yield batch["dialogue"] + batch["summary"]


# tokenizers v1.0부터는 사용 불가
def train_bpe_tokenizer(path, ds):
    '''
        path: folder url to save json tokenizer file
        ds: DatasetDict object with 'train', 'test', etc
    '''
    # tokenizer가 문장을 이해하도록 하는 특수 토큰, 0-3번 ID가 순서대로 고정으로 배정됨
    special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]

    # vocab_size = 최대 토큰, min_frequency = 최소 n번은 나와야 등록됨 (n 이하로 나오면 노이즈나 오타)
    trainer = BpeTrainer(
        vocab_size = 8000,
        min_frequency = 2,
        special_tokens = special_tokens
    )

    # Tokenizer.from_pretrained() in order to get a pretrained one, specify unknown token
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))

    # .pre_tokenizer는 BPE가 단어 병합을 시작하기 전에 문장을 쪼개주는 도구, ByteLevel 방식으로 띄어쓰기나 줄바꿈, 기호를 보존
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    # .decoder은 모델이 예측한 토큰 ID를 다시 사람이 읽을 수 있는 글자로 복원하는 역변화기
    tokenizer.decoder = decoders.ByteLevel()

    # use generator function to output iterator for the .train_from_iterator function
    tokenizer.train_from_iterator(TrainIterator(ds, 4), trainer=trainer)

    # save tokenizer
    tokenizer.save(os.path.join(path, "tokenizer.json"))

    return tokenizer



