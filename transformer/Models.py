import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.Layers import EncoderLayer, DecoderLayer

'''
    이 코드는 토큰 배열값이 패딩인지 아닌지의 여부를 나타내는 배열을 생성함
    pad_idx = padding 토큰의 값 (예: 0)
    seq = 토큰 sequence (b, s)

    output example:
    [True, False, True, True, ...]
'''
def get_pad_mask(seq, pad_idx):
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)

def get_subsequent_mask(seq):
    '''
        For masking out subsequent information
    '''
    # [2, 3] means the sequence has 2 batches, with 3 tokens in each sequence
    sz_b, len_s = seq.size()

    # torch.triu() returns the upper triangular matrix (상삼각 행렬)

    subsequent_mask = (1 - torch.triu(
        torch.ones((1, len_s, len_s), device=seq.device), diagonal=1)).bool()

    '''
        if len_s = 4, the tensor becomes:
        [[
            [1., 1., 1., 1.],
            [1., 1., 1., 1.],
            [1., 1., 1., 1.],
            [1., 1., 1., 1.]
        ]]

        and then due to the .triu() function becomes:
        [[
            [0., 1., 1., 1.],
            [0., 0., 1., 1.],
            [0., 0., 0., 1.],
            [0., 0., 0., 0.]
        ]]
        which one is subtracted by, and becomes its inverse? => then becomes boolean
    '''
    return subsequent_mask

class PositionalEncoding(nn.Module):

    def __init__(self, d_hid, n_position=200):
        super(PositionalEncoding, self).__init__()

        # .register_buffer(tensor_name, tensor) creates an object attribute, but with state_dict enabled (Not trained though)
        # can be accessed as model.pos_table or self.pos_table
        '''
            By having it included as the state_dict, we can save the positional encoding as well
            within the transformer .pth file without training it
        '''
        self.register_buffer('pos_table', self._get_sinusoid_encoding_table(n_position, d_hid))

    def _get_sinusoid_encoding_table(self, n_position, d_hid):
        '''Sinusoid position encoding table'''

        # Sinusoidal positional encoding 수식
        def get_position_angle_vec(position):
            return [
                position / (10000 ** (2 * (hid_j // 2) / d_hid))
                for hid_j in range(d_hid)
            ]

        sinusoid_table = torch.tensor([
            get_position_angle_vec(pos_i) for pos_i in range(n_position)
        ])

        # 짝수 값은 사인 -> dim = 2i
        sinusoid_table[:, 0::2] = torch.sin(sinusoid_table[:, 0::2])

        # 홀수 값은 코사인 -> dim = 2i+1
        sinusoid_table[:, 1::2] = torch.cos(sinusoid_table[:, 1::2])

        return sinusoid_table.unsqueeze(0)

    '''
        .clone(): 텐서의 데이터를 새로운 메모리 공간에 복사, 기존 연산 그래프 (autograd)과의 연결 유지
        .detach(): clone한 텐서의 requires_grad을 False로 바꿈
    '''
    # adds sinusoidal positional encoding to the x (encoder/decoder input) value
    def forward(self, x):
        # register_buffer 사용
        return x + self.pos_table[:, :x.size(1)].clone().detach()


class Encoder(nn.Module):
    '''
        n_src_vocab: 입력 문장에서 사용할 수 있는 전체 단어의 개수 (e.g. 50000)
        d_word_vec: word vector 차원, 각 토큰을 임베딩하는 벡터의 차원 (e.g. 512)
        n_layers: 반복 블록 (EncoderLayer) 개수
        n_head: Multi-head Attention 헤드 개수
        d_k: key 차원
        d_v: value 차원
        d_model: 모델의 주요 벡터 차원 (보통 토큰의 벡터 차원 d_word_vec이랑 같음)
        d_inner: FFN 내부 은닉층의 차원
        pad_idx: 패딩 토큰의 Vocabulary에서의 인덱스 (e.g. 0)
        dropout: dropout 비율
        n_position: Positional Encoding에서 표현할 최대 토큰 위치 개수()
        scale_emb: 임베딩 벡터에 스케일링을 적용할지 결정하는 값
    '''
    def __init__(
            self, n_src_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, dropout, n_position, scale_emb):

        super().__init__()

        '''
            nn.Embedding(): 전체 vocabulary 길이, word vector 차원, padding ID로 임베딩을 생성함
                n_src_vocab 개수의 토큰에 각각 512차원의 벡터를 할당함, pad_idx는 패딩으로 지정됨
                => 학습 가능함!!!!! 그래서 사실상 독립된 층으로 사용됨
                => 학습을 반복하다 보면 의미적으로 연관된 단어/토큰들이 비슷한 값을 갖게 됨
        '''
        # Embedding layer: nn.Embedding()
        self.src_word_emb = nn.Embedding(n_src_vocab, d_word_vec, padding_idx=pad_idx)

        # Positional Encoding layer: requires token vector size and max position
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)

        # Dropout layer
        self.dropout = nn.Dropout(p=dropout)

        # Multiple EncoderLayers joined by nn.ModuleList()
        # Not automatically connected, but can be used as a list of modules (executed sequentially using the for each operator)
        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout) for _ in range(n_layers)
        ])

        # Layer norm
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

        # Scale emb boolean (variable)
        self.scale_emb = scale_emb

        # model dimension (dimension that model uses internally) as variable
        self.d_model = d_model


    '''
        src_seq : 인코더에 들어가는 토큰 배열 (정수 id)
        src_mask : 인코더에 사용되는 mask
        return_attns : 어텐션 값을 내보낼지에 대한 플래그

        => 이 모델은...
        1. 임베딩을 정수 ID로부터 생성하고
        2. Positional encoding과 dropout, layernorm을 적용하고
        3. 인코더 레이어 (Attention x 1, Position-wise FFN x 1)를 특정 개수만큼 적용
        4. vector representation (context vector)과 경우에 따라 어텐션을 내보냄
    '''

    def forward(self, src_seq, src_mask, return_attns=False):
        enc_slf_attn_list = []

        # 단어를 임베딩으로 변환 (input: 정수 id -> output: 정수 임베딩 텐서)
        enc_output = self.src_word_emb(src_seq)

        # 스케일링 (안할수도 있음)
        if self.scale_emb:
            enc_output *= self.d_model ** 0.5

        # Positional Encoding + dropout
        enc_output = self.dropout(self.position_enc(enc_output))

        # layer norm
        enc_output = self.layer_norm(enc_output)

        # ModuleList을 사용해서 여러 레이어 적용
        for enc_layer in self.layer_stack:
            enc_output, enc_slf_attn = enc_layer(enc_output, src_mask)
            # attention을 저장할 수 있음
            enc_slf_attn_list += [enc_slf_attn] if return_attns else []
        
        # attention을 같이 내보내거나
        if return_attns:
            return enc_output, enc_slf_attn_list
        
        # 인코더로 만들어진 vector representation을 내보냄 (배치 크기, 타겟 시퀀스 길이, d_model)
        return enc_output


class Decoder(nn.Module):
    '''
        n_trg_vocab : 타겟 vocabulary의 크기
        d_word_vec: word vector 차원, 각 토큰을 임베딩하는 벡터의 차원 (e.g. 512)
        n_layers: 반복 블록 (DecoderLayer) 개수
        n_head: Multi-head Attention 헤드 개수
        d_k: key 차원
        d_v: value 차원
        pad_idx: padding의 인덱스
    '''
    def __init__(
            self, n_trg_vocab, d_word_vec, n_layers, n_head, d_k, d_v,
            d_model, d_inner, pad_idx, n_position=200, dropout=0.1, scale_emb=False):

        # parent constructor
        super().__init__()

        # create layers
        self.trg_word_emb = nn.Embedding(n_trg_vocab, d_word_vec, padding_idx=pad_idx)
        self.position_enc = PositionalEncoding(d_word_vec, n_position=n_position)
        self.dropout = nn.Dropout(dropout)
        self.layer_stack = nn.ModuleList([
            DecoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout)
            for _ in range(n_layers)
        ])

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.scale_emb = scale_emb
        self.d_model = d_model


    '''
        trg_seq, trg_mask : sequence and mask for target sentence (what the decoder is making)
        enc_output, src_mask : vector and mask for original sentence's representation
    '''
    def forward(self, trg_seq, trg_mask, enc_output, src_mask, return_attns=False):
        # Lists of attention scores, each for decoder output and encoder output
        dec_slf_attn_list, dec_enc_attn_list = [], []

        # 1. create embeddings from word indices
        dec_output = self.trg_word_emb(trg_seq)

        # 2. scale
        if self.scale_emb:
            dec_output *= self.d_model ** 0.5

        # 3. Apply positional encoding and dropout
        dec_output = self.dropout(self.position_enc(dec_output))

        # 4. layernorm
        dec_output = self.layer_norm(dec_output)

        # 5. Apply as many decoder layers as necessary (enc_output applied), save output and attentions
        for dec_layer in self.layer_stack:
            dec_output, dec_slf_attn, dec_enc_attn = dec_layer(
                dec_output, enc_output, slf_attn_mask = trg_mask, dec_enc_attn_mask = src_mask)
            dec_slf_attn_list += [dec_slf_attn] if return_attns else []
            dec_enc_attn_list += [dec_enc_attn] if return_attns else []

        # 6. return necessary values
        if return_attns:
            return dec_output, dec_slf_attn_list, dec_enc_attn_list

        # (배치 크기, 타겟 시퀀스 길이, d_model)
        return dec_output

class Transformer(nn.Module):

    def __init__(
            self, n_src_vocab, n_trg_vocab, src_pad_idx, trg_pad_idx,
            d_word_vec = 512, d_model = 512, d_inner = 2048,
            n_layers = 6, n_head = 8, d_k = 64, d_v = 64,
            dropout = 0.1, n_position = 200, trg_emb_prj_weight_sharing = True,
            emb_src_trg_weight_sharing = True, scale_emb_or_prj = 'prj'):

        '''
            n_src_vocab, n_trg_vocab: 원본 텍스트와 출력 텍스트의 사전 크기
            src_pad_idx, trg_pad_idx: 원본과 출력 텍스트 사전의 패딩 ID
            d_word_vec: 단어 임베딩 차원
            d_model: 모델의 주요 은닉층 차원
            d_inner: FFN 내부 은닉층 차원
            n_layers: 반복 블록 개수
            n_head: Multi-head Attention 헤드 개수
            d_k, d_v: key, value 차원
            n_position: 최대 시퀀스 길이
            scale_emb_or_prj: 임베딩을 스케일링 할지, 프로젝션을 스케일링 할지 (차피 공유할거라 둘 중 하나만 하면 됨)
            trg_emb_prj_weight_sharing : 임베딩과 선형 투영에 대한 가중치 공유 여부 (V, d)
            emb_src_trg_weight_sharing : 원본과 출력에 대한 임베딩 공유 여부 (V, d)
        '''

        super().__init__()

        # 변수 저장
        self.src_pad_idx, self.trg_pad_idx = src_pad_idx, trg_pad_idx

        # In section 3.4 of paper "Attention Is All You Need", there is such detail:
        # "In our model, we share the same weight matrix / lookup table [shape: (V, d)] between the two
        # embedding layers and the pre-softmax linear transformation...
        # In the embedding layers, we multiply those weights by \sqrt{d_model}".
        #
        # Options here:
        #   'emb': multiply \sqrt{d_model} to embedding output
        #   'prj': multiply (\sqrt{d_model} ^ -1) to linear projection output
        #   'none': no multiplication

        # assert: more powerful condition than if-else: when condition is false, the program returns an error and stops
        assert scale_emb_or_prj in ['emb', 'prj', 'none']

        # Whether we scale the embedding: used for encoder and decoder layers
        scale_emb = (scale_emb_or_prj == 'emb') if trg_emb_prj_weight_sharing else False

        # Whether we scale the projection
        self.scale_prj = (scale_emb_or_prj == 'prj') if trg_emb_prj_weight_sharing else False

        self.d_model = d_model
        
        # encoder layer
        self.encoder = Encoder(
            n_src_vocab = n_src_vocab, d_word_vec = d_word_vec, n_layers = n_layers,
            n_head = n_head, d_k = d_k, d_v = d_v, d_model = d_model, d_inner = d_inner,
            n_position = n_position, pad_idx = src_pad_idx, dropout = dropout, scale_emb = scale_emb
        )

        # decoder layer
        self.decoder = Decoder(
            n_trg_vocab = n_trg_vocab, d_word_vec = d_word_vec, n_layers = n_layers,
            n_head = n_head, d_k = d_k, d_v = d_v, d_model = d_model, d_inner = d_inner,
            n_position = n_position, pad_idx = trg_pad_idx, dropout = dropout, scale_emb = scale_emb
        )

        # 선형 투영, logit 값 얻기
        self.trg_word_prj = nn.Linear(in_features = d_model, out_features = n_trg_vocab, bias=False)


        # Xavier uniform 초기화를 적용하여 모든 레이어들의 초기 텐서값을 [-a, +a] 사이의 난수로 교체, 균등한 분포에서 뽑음
        # 분산을 일정 수준까지 유지하는 용도
        for p in self.parameters():
            # 1차원 파라미터 (bias, layernorm) 등을 바꾸지 않기 위해
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


        assert d_model == d_word_vec
        "I knew those would be equal, since it's necessary for the residual connection"
        "Given y = F(x) + x, the input value 'x' and the FFN output 'F(x)' should have the same shape"


        # Share weights between embedding and projection
        # Both are the same reference, therefore the embedding and projection parts become "branches" in the same computational graph
        # 즉, 역전파 (.backward()) 단계에서 두 함수/과정의 기울기가 합쳐짐 (gradient accumulation) -> 둘 다 최적화하는 방향으로 가중치가 업데이트됨
        '''
            디코더의 임베딩 행렬과 공유된 이유:
            => 디코더의 임베딩과 선형 투영은 둘 다 결과값 토큰 어휘 사전을 사용하고, 같은 어휘 공간을 다룸
        '''
        if trg_emb_prj_weight_sharing:
            self.trg_word_prj.weight = self.decoder.trg_word_emb.weight


        # 같은 원리로 인코더도 같은 어휘 공간/임베딩을 사용할 수 있음
        # 단, 입력과 출력 (소스와 타깃)이 같은 언어이거나 비슷한 어휘 사전을 사용했을 때, 즉 의미/형태 공간이 비슷할 때 가장 효과적임
        if emb_src_trg_weight_sharing:
            self.encoder.src_word_emb.weight = self.decoder.trg_word_emb.weight


    def forward(self, src_seq, trg_seq, return_attns=False, train=True):
        '''
            src_seq: (batch_size, src_len)
            trg_seq: (batch_size, trg_len)
            train: 훈련 때는 subsequent_mask가 필요 없으므로 적용 X
        '''

        src_mask = get_pad_mask(src_seq, self.src_pad_idx)
        # 중복되는 마스크 사용, 다음 출력값 막아버리기
        trg_mask = get_pad_mask(trg_seq, self.trg_pad_idx) & get_subsequent_mask(trg_seq)

        # 인코더와 디코더
        # 임시 코드
        '''
        try: 
            if (return_attns): 
                enc_output, *_ = self.encoder(src_seq, src_mask, return_attns = return_attns)
                print("decoder1")
                dec_output, *_ = self.decoder(trg_seq, trg_mask, enc_output, src_mask, return_attns = return_attns)
            else:
                enc_output = self.encoder(src_seq, src_mask, return_attns = return_attns)
                print("decoder2")
                dec_output = self.decoder(trg_seq, trg_mask, enc_output, src_mask, return_attns = return_attns)
        except Exception:
        '''
        enc_output = self.encoder(src_seq, src_mask)
        dec_output = self.decoder(trg_seq, trg_mask, enc_output, src_mask)

        # 선형 투영, 로짓 얻기
        seq_logit = self.trg_word_prj(dec_output)

        # 선형 투영 스케일링 (임베딩 스케일링은 인코더와 디코더 내부에서 사용됨)
        if self.scale_prj:
            seq_logit *= self.d_model ** -0.5

        # (batch_num, seq_len, vocabulary_size)
        return seq_logit


    def generate(self, src, idx, max_new_tokens):
        '''
            Function that generates next token based on current list of tokens
            -> idx = current tensor list of output tokens
            -> max_new_tokens = maximum length of created sequence
        '''
        for _ in range(max_new_tokens):
            with torch.no_grad():
                # (batch_num, seq_len, vocabulary_size)
                logits = self(src, idx)

                probs = F.softmax(logits)

                # selects one word based on probabilities (B, 1)
                idx_next = torch.multinomial(probs, num_samples=1)

                # (B, T+1)
                idx = torch.cat((idx, idx_next), dim=1)
        
        # TODO: test generate() function
        return idx








