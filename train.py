from transformer.Models import Transformer
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from tokenizers.models import BPE
from data.CustomTokenizer import train_bpe_tokenizer
import os
from data.Trainer import train_transformer
import datasets
import logging
from datetime import datetime

# 로그 파일 만들기
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)

os.makedirs(name='logs', exist_ok = True)

log_file = f'logs/transformer_{datetime.now().strftime("%Y%m%d_%H%M")}.log'

# 파일에 저장하기
file_handler = logging.FileHandler(log_file, encoding="utf-8")
file_handler.setFormatter(
    logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
)
logger.addHandler(file_handler)

# 데이터셋 불러오거나 만들기
try:
    ds = datasets.load_from_disk('./dataset')
    logger.info('loaded dataset')

except Exception as e:
    logger.info('No dataset available, will create a new one')
    ds = datasets.load_dataset("knkarthick/samsum")

    # 데이터셋 정제하기
    # ['train', 'validation', 'test']
    keys = list(ds.keys())

    # DataLoader을 사용할 수 있도록 토치 데이터셋으로 변형
    for key in keys:
        # 불필요한 파일 ID를 지우기
        ds[key] = ds[key].remove_columns(column_names=['id'])

        # 토치 데이터셋으로 변경
        ds[key].set_format(type='torch', columns=['dialogue', 'summary'])


# 디바이스 지정
device = 'cuda' if torch.cuda.is_available() else 'cpu'



# 토크나이저 불러오기
path = './resources'
os.makedirs(name='resources', exist_ok=True)

# 토크나이저 없으면 만들기
try:
    tokenizer = Tokenizer.from_file(os.path.join(path, 'tokenizer.json'))
    logger.info('loaded tokenizer')
    
except Exception as e:
    logger.info("no tokenizer available, will train a new one")

    # Create tokenizer
    tokenizer = train_bpe_tokenizer(path = path, ds = ds)

    print('Finished training tokenizer at:', os.path.join(path, 'tokenizer.json'))



# Create model
model = Transformer(
    n_src_vocab = tokenizer.get_vocab_size(), n_trg_vocab = tokenizer.get_vocab_size(), src_pad_idx = 0, trg_pad_idx = 0,
    d_word_vec = 512, d_model = 512, d_inner = 2048,
    n_layers = 3, n_head = 8, d_k = 64, d_v = 64,
    dropout = 0.1, n_position = 512, trg_emb_prj_weight_sharing = True,
    emb_src_trg_weight_sharing = True, scale_emb_or_prj = 'prj'
).to(device)


logger.info('=========== TRAINING LOOP ===========')

# 트랜스포머 훈련시키기
model = train_transformer(
    model=model, 
    train_ds=ds['train'], 
    batch_size=4,
    tokenizer=tokenizer,
    epochs=2,
    lr= 3e-4,
    device=device,
    return_attns = False,
    path = path
)

