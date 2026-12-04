import sys
sys.path.append('..')
import numpy as np
from layers import Embedding # 行ベクトル（重みW）を抜き出す関数
from negative_sampling_layer import NegativeSamplingLoss # 正例・負例サンプリング

# vocab_size：単語ID数（語彙数）
class CBOW:
    def __init__(self, vocab_size, hideen_size, window_size, corpus):
        V, H = vocab_size, hideen_size

        #　重み初期化
        W_in = 0.01 * np.random.randn(V, H).astype('f') # astype('f')→32bit
        W_out = 0.01 * np.random.randn(V, H).astype('f')

        # レイヤの生成
        self.in_layers = []
        for i in range(2 * window_size):
            layer = Embedding(W_in) # 単語IDからベクトル（重み）を取り出す層を出す
            self.in_layer.append(layer)
        # 5つの重みと単語IDをサンプリングして、0.75をかけて、極端に出現率が高いのを抑えて、低いのを上げる。
        self.ns_loss = NegativeSamplingLoss(W_out, corpus, power=0.75, sample_size=5)

        # すべての重みと勾配を配列にまとめる
        # self.ns_los：スコア計算・負例サンプリング・シグモイド交差エントロピー誤差
        layers = self.in_layers + [self.ns_loss]
        self.params, self.grads = [], []

        # まとめたレイヤを順に処理
        for layer in layer:
            # 各レイヤの重みと勾配を追加していく
            self.params += layer.params
            self.grads +=layer.grads

        self.word_vecs = W_in

    # 順伝播
    def forward (self, contexts, target):
        h = 0
        # in_layers：コンテキスト数
        for i, layer in enumerate(self.in_layers):
            # 6問（6, 1）の左側の列の単語（i=0）と右側の列の単語（i=1）を抜き出す
            h += layer.foward(contexts[:i]) 
        
        # 1/2（contexts2列）=0.5を左右の各単語ベクトルを平均する
        h *= 1/len(self.in_layers) 
        # h ＋ targetを引数にns_loss（サンプリング）に渡せば、正例1個＋負例5個の損失が返る
        loss = self.ns_loss.forward(h, target)

    def backward(self, dout=1):
        # ns_loss(6, H)の形状とdout(勾配)を受け取る
        dout = self.ns_loss.backward(dout)
        # 逆伝播でも同じく0.5を掛け算して平均して修正も半分ずつ行う。
        dout *= 1/len(self.in_layers)
        # 逆伝播の足し算は受け取ったdout(勾配)をそのまま流します。
        for layer in self.in_layers:
            layer.backward(dout)
        return None

