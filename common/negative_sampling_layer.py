import sys
sys.path.append('..')
from common.np import *
from common.layers import Embedding, SigmoidWithLoss
from negative_sampling_layer import UnigramSampler
import collections

class EmbeddingDot:
    def __init__(self, W):
        self.embed = Embedding(W) # Embeddingの引数を重みにして変数に
        self.params = self.embed.params # 重みのパラメータ
        self.grads = self.embed.grads # 勾配のパラメータ
        self.cache = None # 順伝播のときに、抜き出した重みを一時保存する

    # idx=(0, 3, 1) 単語ID
    # target_W=(3, 3)  抜き出した重み
    # W = (7, 3)  入力層 → 中間層
    # h = (3, 3) 二つの単語ベクトルを2で割った数
    def forward(self, h, idx):
        target_W = self.embed.forward(idx) # ここのidxは重み行の位置情報
        out = np.sum(target_W * h, axis=1) # 行方向に重み×単語ベクトルして合計

        self.cache = (h, target_W) # 逆伝播用に保持
        return out

    def backward(self, dout):
        h, target_W = self.cache # 順伝播のときの情報

        # shape(形状把握)でoutが(5, 122, 86)の1次元配列をreshapeで（3, 1）に転置
        # dout = 勾配
        dout = dout.reshape(dout.shape[0], 1) 

        dtarget_W = dout * h # hは(3, 3)と転置した（3, 1）で掛けて勾配を求める
        self.embed.backward(dtarget_W) # 勾配を特定（idxの位置のembedの重み）の重みに加算
        dh = dout * target_W # 勾配×重みをして入力側のEmbeddingの両方へ分かれて伝播する

class NegativeSamplingLoss:
    def __init__(self, W, corpus, power=0.75, sample_size=5):
        self.sample_size = sample_size
        # 負例サンプリング手法
        self.sampler = UnigramSampler(corpus, power, sample_size)

        # 0～6の値を順番にSigmoidWithLoss/EmbeddingDotにリストで格納している。
        self.loss_layers = [SigmoidWithLoss() for _ in range(sample_size + 1)] 
        self.embed_dot_layers = [EmbeddingDot(W) for _ in range(sample_size + 1)]

        self.params, self.grads = [], []
        for layer in self.embed_dot_layers: # 0～6回繰り返す
            self.params += layer.params
            self.grads += layer.grads

    def forward(self, h, target):
        batch_size = target.shape[0]

        # 正例サンプリング
        negative_sample = self.sampler.get_negative_sample(target) # (3, 2)の配列
        # Embeddingレイヤにh(0.5)と正例ターゲットを引数にしてスコア算出
        score = self.embed_dot_layers[0].forward(h, target)
        # np.onesで[1, 1, 1]の3つの正解ラベル用意
        correct_label = np.ones(batch_size, dtype = np.int32)
        # Embeddingレイヤのスコアと正解ラベルを引数に損失を算出
        loss += self.loss_layers[0].forward(score, correct_label)


        # 負例サンプリング
        negative_label = np.zeros(batch_size, dtype=np.int32) # [0, 0, 0]
        for i in range(self.sample_size):
            # (3, 2)の全行のi列目（0～5列目）を抜き出す
            negative_target = negative_sample[:, i] 
            # Embeddingレイヤにh(0.5)と正例ターゲットを引数にして0から2まで繰り返しスコア算出
            score = self.embed_dot_layers[1 + i].forward(h, negative_target)
            # Embeddingレイヤのスコアと正解ラベルを引数に損失を算出してどんどん足していく
            loss += self.loss_layers[1 + i].forward(score, negative_label)

        return loss

    def backward(self, dout=1):
        dh = 0
        # loss_layers：（y - t）のSigmoidWithLoss
        # embed_dot_layers：Embeddingがl0のスコアを受け取る
        for l0, l1 in zip(self.loss_layers, self.embed_dot_layers):
            dscore = l0.backward(dout)
            dh +=l1.backward(dscore) # l0を受け取り該当行の勾配が更新される

        return dh
