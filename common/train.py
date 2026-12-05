# GPUで処理
# picle：保存したデータ（辞書、リスト）をファイル作成、保存、読み込みができる
# 学習ループの処理と管理（問題をモデルに繰り返し渡す）
# Adamというパラメータ最適化（params optimizer）の更新手法
# CBOW：コンテキスト（周辺単語）をもとにターゲットを予測するモデル
# SkipGram：ターゲットからコンテキストを予測するモデル
# create_contexts_target：targetとcontextsを取得, 
# to_gpu：問題と正解をGPUへ移す関数, to_cpu：保存前にべ黒津をCPU側へ戻す関数
# 問題に使う文章のデータセット
import sys 
sys.path.append('..')
from common import config
config.GPU = True 
from common.np import *
import pickle
from common.trainer import Trainer
from common.optimizer import Adam
from cbow import CBOW
from skip_gram import SkipGram
from common.util import create_contexts_target, to_cpu, to_gpu
from dataset import ptb

# ハイパーパラメータの設定
window_size = 5 # 左右5語
hidden_size = 100 # 1隠れ層の次元数100のベクトル
batch_size = 100 # 100問解くごとに重みを1回Adamで更新
max_epoch = 10 # 1エポック（1000問を10回重みm更新）× 10周

# データの読み込み
# corpus：単語IDの列, word_to_id：ID-単語, id_to_word：単語-ID
# ptb.load_data('train')：データセットの中から学習データを取り出す
corpus, word_to_id, id_to_word = ptb.load_data('train')
vocab_size = len(word_to_id) # 要素数（単語の数）を把握

# コーパスとウィンドウサイズ=5を引数で渡して、ターゲット（予測単語）とコンテキスト（周辺単語を渡す）
# contex[0, 2], target[1]のように(1, 2)や(1)の形状で単語IDが格納される
contexts, target = create_contexts_target(corpus, window_size)
# GPUを使う設定（config.GPU = True）なら以下の処理
if config.GPU:
    # コンテキストとターゲットをGPUに処理を移す
    contexts, target = to_gpu(contexts), to_gpu(target)

# 引数を渡してCBOW（SkipGram）モデルを作成
model = CBOW(vocab_size, hidden_size, window_size, corpus)
# model = SkipGram(vocab_size, hidden_size, window_size, corpus)
optimizer = Adam()
# モデルとパラメータ最適化法を用いて学習に必要な情報を渡す
trainer = Trainer(model, optimizer)
# 学習条件（モデル, Adam, + コンテキスト, ターゲット, エポック数, バッチサイズ）を引数に学習ループ
trainer.fit(contexts, target, max_epoch, batch_size)
trainer.plot() # 学習中の損失グラフを表示

# 学習したデータを保存

# EMbeddingレイヤで単語IDを使って取り出した入力側の重み（ベクトル）をいれる
word_vecs = model.word_vecs
# GPUで処理した場合は重みをCPUに移動
if config.GPU:
    word_vecs = to_cpu(word_vecs)

# 1.特定の単語を調べる(word_to_id) 
# 2.「king」の行ベクトル(word_vecs) を取り出し、向き（ベクトル）が違いものをコサイン類似度で探す
# 3. 類似しているベクトルをID（id_to_word）で引っ張ってきて単語に戻す
params = {}
params['word_vecs'] = word_vecs.astype(np.float16) # 単語ベクトルの表
params['word_to_id'] = word_to_id # 単語-ID
params['id_to_ward'] = id_to_word # ID-単語

pkl_file = 'cbow_prams.pkl' # ファイル名
# ファイルを開き、そのファイル名を'f'と呼び、wbのw=書き込み, b=バイナリ形式に指定
with open(pkl_file, 'wb') as f: 
    # パラメータを最新（-1）のファイル'f'に書き込む(pickle.dump)
    pickle.dump(params.pkl, f, -1) 






