# quantum_policy_gradient — 量子ロボット経路探索

グリッド上のロボットが障害物・危険区域を避けながらゴールへ向かう経路探索タスクを題材に、**変分量子回路(VQC)による方策勾配法(Quantum REINFORCE)** と、**古典ニューラルネットワークによる方策勾配法(Classical REINFORCE)** を同一条件で学習・比較するデモです。

本ドキュメントでは、実装の背後にある量子強化学習(QRL: Quantum Reinforcement Learning)の理論、変分量子回路の構造、および古典機械学習との技術的な比較を詳細に解説します。

## 画面イメージ
<img width="1347" height="824" alt="image" src="https://github.com/user-attachments/assets/6e78db80-b1f9-42fd-81bc-0675c94316a9" />


---

## クイックスタート: Streamlitアプリの起動方法

前提: [uv](https://docs.astral.sh/uv/) がインストールされていること。

```bash
# 依存関係のインストール(初回のみ)
uv sync

# Streamlitアプリの起動
uv run streamlit run app.py --server.port 8502
```

起動後、ブラウザで `http://localhost:8502` を開きます。

### 操作方法

1. **サイドバー**で以下を設定します。
   - **グリッド設定**: グリッドサイズ(3〜10)・障害物率・危険区域率・乱数シード
   - **量子回路設定**: 量子ビット数(2〜8)・量子回路の深さ(1〜5)・有限ショットの有無とショット数・ノイズ有無とノイズ確率(脱分極チャネル)
   - **学習設定**: 学習率・割引率(γ)・エピソード数
   - **方策の種類**: `Quantum` / `Classical` / `両方(比較)` から選択
2. **「学習開始」**ボタンを押すと、選択した方策についてREINFORCEによる学習が実行されます(`qrobot.training.trainer.train` を呼び出し)。
3. 学習が終わると、以下6つのタブで結果を確認できます。
   - **グリッド構成**: 障害物・危険区域・スタート/ゴールのヒートマップ
   - **行動確率**: 各セルでの推奨行動(矢印)と確信度のヒートマップ
   - **移動アニメーション**: 学習後の方策でロボットが移動する様子(再生/停止・スライダー操作可)
   - **経路比較**: `両方(比較)` モード時、Quantum/Classicalそれぞれの経路を同一グリッド上に重ねて表示
   - **累積報酬**: エピソードごとの報酬推移(移動平均つき)と成功率
   - **量子期待値**: (Quantumを学習した場合)各量子ビットのPauliZ期待値のエピソード推移

同じグリッド設定(グリッドサイズ・障害物率・危険区域率・シード)を使う限り、Quantum/Classicalは常に同一レイアウトで学習されるため、公平な経路比較ができます。

単体テストは以下で実行できます。

```bash
uv run pytest -q
```

---

## 目次

1. [クイックスタート: Streamlitアプリの起動方法](#クイックスタート-streamlitアプリの起動方法)
2. [デモの全体像](#デモの全体像)
3. [強化学習の基礎(古典・量子共通の土台)](#強化学習の基礎古典量子共通の土台)
4. [量子機械学習の基礎](#量子機械学習の基礎)
5. [本実装の変分量子回路(VQC)アーキテクチャ](#本実装の変分量子回路vqcアーキテクチャ)
6. [Quantum REINFORCE — 量子方策勾配法](#quantum-reinforce--量子方策勾配法)
7. [勾配計算: パラメータシフト則と自動微分](#勾配計算-パラメータシフト則と自動微分)
8. [古典機械学習との技術比較](#古典機械学習との技術比較)
9. [ノイズ・NISQ制約と表現力の限界](#ノイズnisq制約と表現力の限界)
10. [実装マッピング(コードと理論の対応表)](#実装マッピングコードと理論の対応表)
11. [開発向けセットアップ](#開発向けセットアップ)
12. [参考文献](#参考文献)

---

## デモの全体像

```
ロボット状態(座標・バッテリー・周囲の障害物など)
        ↓
   状態正規化(11次元特徴量)
        ↓
   量子状態エンコーディング(角度エンコーディング)
        ↓
   変分量子回路(VQC)
        ↓
   PauliZ期待値 → 線形読み出し → softmax
        ↓
     行動確率(上・下・左・右)
```

同じ環境・同じ特徴量・同じ報酬設計のもとで、量子方策(`QuantumPolicy`)と古典方策(`ClassicalPolicy`)をREINFORCEで学習させ、経路・累積報酬・(量子側は)回路の期待値推移を可視化して比較します。

---

## 強化学習の基礎(古典・量子共通の土台)

### マルコフ決定過程(MDP)

環境は $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$ のマルコフ決定過程としてモデル化されます。

- $\mathcal{S}$: 状態空間(ロボットの位置・バッテリー・周囲の障害物などから作られる11次元特徴量、`qrobot.env.features.extract_features`)
- $\mathcal{A}$: 行動空間(上・下・左・右の4方向、`qrobot.env.actions.Action`)
- $P(s'|s,a)$: 状態遷移(`qrobot.env.grid_world.GridWorld.step`)
- $R(s,a,s')$: 報酬関数(`qrobot.env.reward.compute_reward`)
- $\gamma$: 割引率

### 方策勾配法(Policy Gradient)

方策 $\pi_\theta(a|s)$ をパラメータ $\theta$ で直接パラメータ化し、期待累積報酬

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \gamma^t r_t\right]
$$

を最大化する $\theta$ を勾配上昇で求めます。方策勾配定理より

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}\left[\sum_{t=0}^{T} \nabla_\theta \log \pi_\theta(a_t|s_t) \, G_t\right]
$$

ここで $G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k$ は時刻 $t$ からの割引累積報酬(リターン)です(`qrobot.training.returns.compute_returns`)。

このアルゴリズムが **REINFORCE**(Williams, 1992)です。分散低減のため、本実装ではエピソード内でリターンを平均0・分散1に正規化したベースライン付きREINFORCEを用いています(`qrobot.training.returns.normalize_returns`)。

方策 $\pi_\theta(a|s)$ をどう実装するかによって「古典強化学習」と「量子強化学習」が分かれます。古典手法ではニューラルネットワークで $\pi_\theta$ を表現し、量子強化学習では **変分量子回路** で $\pi_\theta$ を表現します。REINFORCEのアルゴリズム自体(リターン計算・勾配上昇則)は共通です。

---

## 量子機械学習の基礎

### パラメータ化量子回路(PQC / Variational Quantum Circuit)

$n$ 量子ビットの状態は $2^n$ 次元の複素ヒルベルト空間のベクトル $|\psi\rangle$ で表されます。パラメータ化量子回路は、入力データ $x$ とパラメータ(重み) $w$ に依存するユニタリ変換

$$
|\psi(x, w)\rangle = U(x, w)\,|0\rangle^{\otimes n}
$$

を初期状態 $|0\rangle^{\otimes n}$ に適用して量子状態を作ります。古典ニューラルネットワークの「層」に相当するのが、回転ゲート(データ/パラメータに依存する1量子ビットゲート)とエンタングルゲート(量子ビット間の相関を作る2量子ビットゲート)を交互に重ねた構造です。

VQCが機械学習モデルとして機能する仕組みは、大きく3段階に分かれます。

1. **エンコーディング (data encoding)**: 古典データ $x$ を量子状態に埋め込む
2. **変分層 (variational ansatz)**: 学習可能パラメータ $w$ によるユニタリ変換を複数層適用する
3. **測定 (measurement)**: 観測量の期待値を読み出し、古典的な後処理(線形変換・softmaxなど)を行う

### 角度エンコーディング (Angle Encoding)

本実装では最も基本的な埋め込み方式である **角度エンコーディング** を採用しています(`qrobot.quantum.encoding.angle_encode`)。正規化済みの特徴量 $x_i \in [-1, 1]$ を回転角に変換し、

$$
\theta_i = \pi \cdot x_i
$$

各量子ビットに対して回転ゲート $RX(\theta_i)$ を適用します。

$$
RX(\theta) = \exp\left(-i \frac{\theta}{2} X\right) =
\begin{pmatrix}
\cos\frac{\theta}{2} & -i\sin\frac{\theta}{2} \\
-i\sin\frac{\theta}{2} & \cos\frac{\theta}{2}
\end{pmatrix}
$$

本タスクの状態特徴量は11次元(`FEATURE_NAMES`: 座標・ゴールまでの方向と距離・上下左右の障害物有無・バッテリー残量・危険区域フラグ)ですが、量子ビット数 $n$ はUI上でユーザーが自由に設定できます。特徴量数と量子ビット数が一致しない場合、次のいずれかで次元を合わせています。

- $n \geq$ 特徴量数: 特徴量を周期的に繰り返して割り当てる(**data re-uploading** の簡易版)
- $n <$ 特徴量数: 特徴量を $n$ グループに折り畳んで平均する

### 変分層とエンタングルメント

エンコーディングの後、学習可能な変分層を $L$ 層(`depth`)重ねます。1層は以下から構成されます(`qrobot.quantum.circuit._variational_layer`)。

1. 各量子ビットへの回転ゲート $RY(w_{l,i,0})$, $RZ(w_{l,i,1})$
2. 隣接量子ビットをリング状に結合する $CNOT$ ゲート列(`_entangle_ring`)

$$
U_{\text{var}}^{(l)} = \left(\prod_{i=0}^{n-1} \text{CNOT}_{i, (i+1)\bmod n}\right) \cdot \bigotimes_{i=0}^{n-1} RZ(w_{l,i,1})\, RY(w_{l,i,0})
$$

CNOTによるリング結合が、量子ビット間に **エンタングルメント(量子もつれ)** を生成します。エンタングルメントがない回路(各量子ビットに独立に回転ゲートをかけるだけ)は、実質的に $n$ 個の独立な1量子ビット系の直積であり、古典的な特徴写像と表現力の面で大差がなくなります。エンタングルメントを持つ回路は、指数関数的に大きいヒルベルト空間の相関構造を利用でき、古典的に効率よくシミュレートできない(と予想される)関数族を表現しうる点が量子回路の理論的な魅力です。

### 測定と読み出し

各量子ビットについてパウリ $Z$ 演算子の期待値を測定します。

$$
z_i = \langle \psi(x, w) | Z_i | \psi(x, w) \rangle \in [-1, 1]
$$

(`qrobot.quantum.policy.QuantumPolicy.expectation_values`)。この $n$ 次元の実数ベクトル $z = (z_0, \dots, z_{n-1})$ が、量子回路から古典計算機へ受け渡される「特徴表現」です。ここから古典的な線形読み出し層で行動ロジットを作り、

$$
\text{logits} = W_{\text{out}} z + b_{\text{out}}, \qquad W_{\text{out}} \in \mathbb{R}^{4 \times n},\ b_{\text{out}} \in \mathbb{R}^{4}
$$

softmaxで行動確率に変換します(`QuantumPolicy.action_probs`)。

$$
\pi_\theta(a|s) = \frac{\exp(\text{logits}_a)}{\sum_{a'} \exp(\text{logits}_{a'})}
$$

このように「量子回路(特徴抽出器) + 古典線形層(読み出し)」という **ハイブリッド量子・古典モデル** の構成が、現在のNISQ(Noisy Intermediate-Scale Quantum)時代の量子機械学習における標準的なアーキテクチャです。

---

## 本実装の変分量子回路(VQC)アーキテクチャ

```
|0⟩ ─ RX(θ₀) ─┬─ RY(w₀) ─ RZ(w₀') ─●───────X ─┬─ ... (depth層繰り返し) ... ─┤ ⟨Z₀⟩
|0⟩ ─ RX(θ₁) ─┤─ RY(w₁) ─ RZ(w₁') ─X─●───────┤                              ├ ⟨Z₁⟩
|0⟩ ─ RX(θ₂) ─┤─ RY(w₂) ─ RZ(w₂') ───X─●─────┤                              ├ ⟨Z₂⟩
|0⟩ ─ RX(θ₃) ─┴─ RY(w₃) ─ RZ(w₃') ─────X─●───┘                              ┘ ⟨Z₃⟩
      ↑ 角度エンコーディング     ↑ 変分層(RY/RZ + CNOTリング)             ↑ 測定
```

- **量子ビット数 $n$**: UIから設定可能(既定4、`n_qubits`)
- **回路の深さ $L$**: UIから設定可能(既定2、`depth`)
- **パラメータ数**: $2nL$(変分回転)+ $4n$(読み出し重み)+ $4$(読み出しバイアス)。`QuantumPolicy.n_params` で計算。
- **デバイス**: ノイズなしなら `default.qubit`、ノイズありなら `default.mixed`(密度行列シミュレータ、`DepolarizingChannel` を各回転ゲートの後に挿入)。`qrobot.quantum.circuit.build_device`
- **ショット数**: `shots=None` なら解析的な期待値(無限ショット相当)。有限値を指定すると、実機同様の統計的サンプリングによる期待値推定になる。

---

## Quantum REINFORCE — 量子方策勾配法

REINFORCEの更新則そのものは古典・量子で変わりません。異なるのは方策 $\pi_\theta$ の内部が量子回路であるという点だけです。1エピソード分のロールアウト `qrobot.training.episode.run_episode` で状態・行動・報酬列を集め、

$$
G_t = \sum_{k=t}^{T} \gamma^{k-t} r_k, \qquad \hat{G}_t = \frac{G_t - \text{mean}(G)}{\text{std}(G)}
$$

を計算した後(`qrobot.training.returns`)、損失関数

$$
\mathcal{L}(\theta) = -\frac{1}{T} \sum_{t=0}^{T-1} \log \pi_\theta(a_t | s_t) \, \hat{G}_t
$$

を最小化する方向に $\theta$ を更新します(`qrobot.training.reinforce.episode_loss`, `reinforce_step`)。

$$
\theta \leftarrow \theta - \alpha \, \nabla_\theta \mathcal{L}(\theta)
$$

ここで $\theta$ には量子回路の変分パラメータ(回転角)と、古典読み出し層の重み・バイアスの両方が含まれます。つまり本実装は **量子回路パラメータと古典パラメータを同一の勾配降下ループで同時に最適化するハイブリッド最適化** です。

---

## 勾配計算: パラメータシフト則と自動微分

量子回路の出力(期待値)をパラメータで微分するには、古典ニューラルネットワークの誤差逆伝播とは異なる仕組みが必要になります。

### パラメータシフト則 (Parameter-Shift Rule)

回転ゲート $RY(w)$, $RZ(w)$, $RX(w)$ のように、生成子の固有値が $\pm 1$ の回転ゲートで書かれた回路については、観測量の期待値 $f(w) = \langle \psi(w) | \hat{O} | \psi(w) \rangle$ の厳密な勾配が、**同じ回路を2回、パラメータをシフトして評価するだけ** で計算できます。

$$
\frac{\partial f}{\partial w} = \frac{f\left(w + \frac{\pi}{2}\right) - f\left(w - \frac{\pi}{2}\right)}{2}
$$

これは有限差分近似ではなく **厳密解** であり、実量子デバイス上でも(勾配用に回路をもう一度実行するだけで)適用できる点が量子機械学習特有の重要な性質です。古典の誤差逆伝播のように回路の中間状態を保存・逆伝播する必要がありません。

### 本実装での勾配計算

本実装では PennyLane の `diff_method="best"` を使用しています(`qrobot.quantum.circuit.build_qnode`)。これは実行条件に応じて自動的に最適な微分方法を選択します。

- `shots=None` かつ `default.qubit`(状態ベクトルシミュレータ)の場合 → 解析的な**バックプロパゲーション**(自動微分)を使用。シミュレータ内部の複素振幅に直接誤差逆伝播できるため、パラメータシフト則より高速。
- `shots` を有限値に設定した場合、または実量子デバイスを使う場合 → **パラメータシフト則**にフォールバック。有限ショットのサンプリングノイズを含むため、勾配自体にも統計的なゆらぎが乗る。

学習ループでは `qml.grad` を通じて、量子回路パラメータと古典読み出し層パラメータをまとめた1本のベクトル $\theta$ に対する勾配を一括で取得しています(`qrobot.training.reinforce.reinforce_step`)。エピソード内の各時刻で量子回路を1回ずつ評価し、python のループを通じて自動微分グラフを構築するため、計算コストはエピソード長・回路深さ・量子ビット数にほぼ比例します。

---

## 古典機械学習との技術比較

同じ11次元特徴量・4行動・softmax読み出しという条件のもとで、量子方策(`QuantumPolicy`)と古典方策(`ClassicalPolicy`、2層MLP)を並列に学習させ、直接比較できるようにしているのが本デモの核心です。

| 観点 | 古典方策(2層MLP) | 量子方策(VQC) |
|---|---|---|
| モデル | `tanh` 隠れ層 → 線形 → softmax | 角度エンコーディング → 変分量子回路 → 線形読み出し → softmax |
| パラメータ数(既定設定) | $8 \times 11 + 8 + 4 \times 8 + 4 = 132$(`hidden_dim=8`) | $2 \times 4 \times 2 + 4 \times 4 + 4 = 36$(`n_qubits=4, depth=2`) |
| 表現力の源泉 | 隠れ層の非線形変換(万能近似定理) | 量子重ね合わせとエンタングルメントによる高次元特徴写像(量子カーネル) |
| 勾配計算 | 誤差逆伝播(解析的・厳密) | バックプロパゲーション(シミュレータ限定)またはパラメータシフト則(実機対応) |
| ノイズ | 基本的に決定的(浮動小数点誤差のみ) | ショットノイズ・デコヒーレンス・ゲート誤差(実機/ノイズシミュレータ) |
| スケーラビリティ | パラメータ数は隠れ層幅に線形 | 状態空間は $2^n$ で指数的だが、パラメータ数は $n$ に線形(**指数的な表現力を線形パラメータ数で実現する**という主張の核心) |
| 学習の落とし穴 | 勾配消失・局所最適 | 上記に加え **Barren Plateau**(後述)というQML特有の勾配消失問題 |

### パラメータ効率という主張とその留保

量子機械学習の理論的な期待は、「$n$ 量子ビットの回路は $2^n$ 次元の状態空間を $O(nL)$ 個のパラメータで操作できるため、古典モデルよりパラメータ効率よく複雑な関数を表現できるのではないか」という点にあります。しかし、これは無条件に成立する主張ではありません。

- 表現力が高いことと、その表現力の中から**勾配降下で望ましい解に到達できること**は別問題です(後述のBarren Plateau)。
- 「量子優位性」が実証されているのは特定の構造化された問題(周期性・数論的構造を持つ問題など)であり、グリッド経路探索のような一般的な強化学習タスクで量子側が優位という保証はありません。本デモは **理論の直感を体験するための教材** であり、量子側の性能優位を主張するものではない点に留意してください。
- 現実には `default.qubit` によるシミュレーションを使っており、量子ビット数を増やすとシミュレーションコストは指数的に増加します(古典コンピュータ上で量子回路を模倣しているため)。実際の量子優位性は実量子デバイス上で初めて意味を持ちます。

---

## ノイズ・NISQ制約と表現力の限界

### Barren Plateau(不毛の台地)問題

量子ビット数や回路の深さが増えると、ランダムに初期化された変分量子回路の損失関数の勾配は、量子ビット数に対して**指数関数的に小さくなる**ことが理論的に示されています(McClean et al., 2018)。これを Barren Plateau と呼びます。勾配がほぼゼロの「台地」に迷い込むと、REINFORCEのような勾配ベースの最適化はほとんど進まなくなります。

本実装ではこの問題を軽減するため、以下の設計を採用しています。

- パラメータ初期化を小さな標準偏差(`scale=0.1`)の正規分布にする(`QuantumPolicy.init_params`)。恒等に近い回路から学習を始めることで、初期の勾配消失を避けやすくする。
- UIで量子ビット数・回路深さを小さく保てるようにし、Barren Plateauが顕在化しにくい規模で学習できるようにしている。

### ノイズモデル(NISQデバイスの模擬)

`noise_prob > 0` を指定すると、各変分回転ゲートの直後に **脱分極チャネル(Depolarizing Channel)** を挿入し、`default.mixed`(密度行列シミュレータ)で実行します(`qrobot.quantum.circuit.build_device`, `_variational_layer`)。

$$
\mathcal{E}(\rho) = (1-p)\,\rho + \frac{p}{3}\left(X\rho X + Y\rho Y + Z\rho Z\right)
$$

これは実際の量子デバイス(NISQ: Noisy Intermediate-Scale Quantum)で避けられないゲート誤差・デコヒーレンスを簡易的に模したものです。ノイズを有効にすると、期待値 $z_i$ が0に近づく方向にバイアスがかかり、方策の表現力や学習の安定性が低下する様子を観察できます。「理想的な量子コンピュータ」と「現実のノイズあり量子デバイス」の違いを体感できるパラメータです。

### ショット数と統計誤差

`shots` を有限値に設定すると、期待値は無限回測定の理論値ではなく、有限回のベルヌーイ試行から推定された標本平均になります。ショット数 $S$ に対して推定誤差は $O(1/\sqrt{S})$ で減少するため、ショット数が少ないほど方策確率にゆらぎが生じ、学習が不安定になります。これは実量子デバイスでの学習コストとトレードオフの関係にある現実的な制約です。

---

## 実装マッピング(コードと理論の対応表)

| 理論要素 | 実装 |
|---|---|
| MDPの状態表現 | `qrobot/env/features.py::extract_features`(11次元特徴量) |
| 状態遷移・報酬 | `qrobot/env/grid_world.py`, `qrobot/env/reward.py` |
| 角度エンコーディング | `qrobot/quantum/encoding.py::angle_encode` |
| 変分量子回路(VQC) | `qrobot/quantum/circuit.py::build_qnode` |
| ノイズモデル(脱分極チャネル) | `qrobot/quantum/circuit.py::build_device`, `_variational_layer` |
| 量子方策(測定+読み出し+softmax) | `qrobot/quantum/policy.py::QuantumPolicy` |
| 古典方策(2層MLP) | `qrobot/classical/policy.py::ClassicalPolicy` |
| リターン計算・正規化 | `qrobot/training/returns.py` |
| REINFORCE損失・勾配更新 | `qrobot/training/reinforce.py` |
| 学習ループ | `qrobot/training/trainer.py::train` |
| 可視化(経路・報酬・期待値推移など) | `qrobot/viz/` |

---

## 開発向けセットアップ

本プロジェクトは [uv](https://docs.astral.sh/uv/) でパッケージ管理しています。Streamlitアプリの起動方法は冒頭の[クイックスタート](#クイックスタート-streamlitアプリの起動方法)を参照してください。

```bash
# 依存関係のインストール
uv sync

# 単体テスト(pytest)の実行
uv run pytest -q
```

主なモジュール構成は以下の通りです。

```
src/qrobot/
├── env/       # グリッド環境・状態遷移・報酬・特徴量抽出
├── quantum/   # 角度エンコーディング・変分量子回路・量子方策
├── classical/ # 古典MLP方策(比較対象)
├── training/  # REINFORCE学習ループ
└── viz/       # Plotlyによる可視化
app.py         # Streamlitアプリのエントリポイント
```

---

## 参考文献

- R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," *Machine Learning*, 1992.(REINFORCEアルゴリズムの原論文)
- M. Schuld, F. Petruccione, *Machine Learning with Quantum Computers*, Springer, 2021.(量子機械学習の教科書)
- K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii, "Quantum Circuit Learning," *Phys. Rev. A* 98, 032309, 2018.(パラメータシフト則を用いたVQC学習)
- M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, N. Killoran, "Evaluating analytic gradients on quantum hardware," *Phys. Rev. A* 99, 032331, 2019.(パラメータシフト則の一般化)
- J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven, "Barren plateaus in quantum neural network training landscapes," *Nature Communications*, 2018.
- S. Jerbi, C. Gyurik, S. Marshall, H. J. Briegel, V. Dunjko, "Parametrized Quantum Policies for Reinforcement Learning," *NeurIPS*, 2021.(量子方策勾配法/量子REINFORCEの代表的研究)
- V. Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations," arXiv:1811.04968.(本実装が使用する量子計算フレームワーク)
