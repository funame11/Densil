#pragma once
#include "common.hpp"
#include "host.hpp"
#include "matmul.hpp"

#include <functional>
#include <memory>
#include <vector>

namespace densil {

// CPU と GPU の両方から見える固定メモリ。
template <class T>
struct Shared {
  T* host = nullptr;
  T* dev = nullptr;
};

// 同じ形の層をまとめた KV。位置 p の値は、系列ごとの表の p / 256 番目が指すブロックにある。
// 1 ステップの間の値は scratch に置き、採用が決まってからブロックへ写す。
struct KvPool {
  int layers = 0, heads = 0, blocks = 0;
  int open = 0;    // VRAM を割り当ててあるブロックの数。0 なら全部で、実行中に変えられない
  int stride = 0;  // 1 層の番地が占めるブロックの数。0 なら blocks と同じ
  bool q8 = false;     // INT8 と 1 位置ごとの係数。偽なら f16
  int dim = HEAD_DIM;  // ヘッドの次元。128、256、512
  // [層][ブロック][KV ヘッド][256][dim]。scratch は [層][KV ヘッド][MAX_BATCH][dim]
  uint8_t *k = nullptr, *v = nullptr, *tk = nullptr, *tv = nullptr;
  float *ks = nullptr, *vs = nullptr, *tks = nullptr, *tvs = nullptr;
  size_t parts = 0;       // 番地だけを取った配列の、最初の番号
  uint8_t* flat = nullptr;  // 番地だけを取ったとき、1 つのブロックの全層を続けて並べる場所

  size_t row() const { return size_t(dim) * (q8 ? 1 : 2); }
  size_t block_rows() const { return size_t(heads) * KV_BLOCK; }
  size_t layer_rows() const { return block_rows() * (stride ? stride : blocks); }
  size_t block_bytes() const { return 2 * layers * block_rows() * (row() + (q8 ? 4 : 0)); }  // 全層の 1 ブロック
};

// 線形 Attention の状態。1 つの枠が、1 つの系列の全層の状態を持つ。枠の中は、層ごとに次の順に続く。
//   行列 [ヘッド][V の要素][K の要素] の単精度、畳み込みの直前の入力 [チャンネル][kernel - 1] の f16(古い順)
// ステップの間は枠を変えず、トークンごとの更新量を scratch に置き、採用が決まってから枠へ反映する。
struct StatePool {
  int layers = 0, heads = 0, keys = 0, kernel = 0;
  int extra = 0;  // 枠の最後に置く、単精度の値の数。MTP が、最後のトークンの特徴を置く
  uint8_t* slots = nullptr;
  // scratch [層][MAX_BATCH]: 畳み込みの入力 [チャンネル]、K [keys][128]、更新量 [heads][128] は f16。減衰 [heads] は単精度
  uint8_t *tc = nullptr, *tk = nullptr, *td = nullptr;
  float *tg = nullptr, *q = nullptr, *v = nullptr;  // q と v は、層をまたいで使い回す

  int channels() const { return (2 * keys + heads) * HEAD_DIM; }
  size_t matrix() const { return size_t(heads) * HEAD_DIM * HEAD_DIM * 4; }
  size_t layer_bytes() const { return matrix() + (size_t(channels()) * (kernel - 1) * 2 + 255) / 256 * 256; }
  size_t slot_bytes() const { return pages(layer_bytes() * layers + size_t(extra) * 4); }
  float* extras(int slot) const { return reinterpret_cast<float*>(slots + slot_bytes() * slot + layer_bytes() * layers); }
};

// 1 トークンが KV のどこを見るか。GPU から読む。
struct TokenRef {
  int seq, pos;
  int length;   // 確定した長さ。これより前はブロックから読む
  int visible;  // scratch のうち見える数。その番号は Batch::path に順に並ぶ
};
struct Batch {
  TokenRef token[MAX_BATCH];
  uint8_t path[MAX_BATCH][MAX_BATCH];
  int state[MAX_BATCH];  // 系列ごとの、線形 Attention の状態の枠
};
// Batch と、系列ごとのブロックの表。表は [系列][stride]。
struct Refs {
  const Batch* batch = nullptr;
  const uint32_t *global = nullptr, *local = nullptr;
  int stride = 0;
};

// 1 つの出力の選び方。GPU からも読む。
struct Draw {
  densil_sampling sampling;
  uint32_t mask;      // マスクの番号。DENSIL_NONE ならなし
  uint32_t position;  // 選ぶトークンの位置
};

struct Device {
  std::string name;
  size_t total;
};

// NVIDIA GPU のメモリと計算。計算の関数は命令を投入してすぐ戻り、投入した順に実行される。
class Gpu {
 public:
  Gpu();
  ~Gpu();
  Gpu(const Gpu&) = delete;
  Gpu& operator=(const Gpu&) = delete;
  const Device& device() const;
  size_t free_bytes() const;

  // --- メモリ ---
  // 必要な領域をすべて予約してから、まとめて 1 度だけ確保する。
  template <class T>
  void reserve(T** p, size_t bytes) {
    wants_.push_back({reinterpret_cast<uint8_t**>(p), bytes});
  }
  size_t commit(size_t budget);
  uint8_t* pinned(size_t bytes, size_t budget);
  size_t pinned_used() const { return pinned_used_; }
  void* dev(void* host) const;
  template <class T>
  Shared<T> share(size_t n) {
    void* p = share_bytes(n * sizeof(T));
    return {static_cast<T*>(p), static_cast<T*>(dev(p))};
  }
  void upload(void* dst, const void* src, size_t n);    // 完了まで待つ
  void download(void* dst, const void* src, size_t n);  // 完了まで待つ
  // ファイルか RAM の並びの行列を、GPU 用の並びへ変えながら送る。at は書き始める行で、32 の倍数。
  void upload_matrix(const Mat& src, const Mat& dst, int at, Pool& pool);
  // 常駐する層を 1 つずつ確保し、実行中に返せるようにする。
  uint8_t* alloc(size_t bytes);
  void free(uint8_t* p);
  double measure_pcie(void* scratch, size_t n);

  // --- 計算。T はまとめて計算するトークン数。float の配列は [要素][T] ---
  void copy_words(const void* src, void* dst, size_t words);
  void matmul(const Mat& m, const Act& x, const Span& t, float* out);
  // n 行の行列積を step 行ずつに分けたときの手間。ブロックは、GPU が同時に動かす数ずつ順に進む。端数が少ないほど速い
  int matmul_cost(int n, int step, int count) const;
  int tensor_from = 17;  // このトークン数から Tensor Core を使う。結果は変わらない
  void matmul(const Mat& m, const Act& x, int T, float* out) { matmul(m, x, {0, T, T, T}, out); }
  struct Vec {
    const float* add = nullptr;   // 正規化して h に足すもの
    const float* post = nullptr;  // その重み。なければ、正規化せずに足す
    float post_eps = 0, scale = 1;  // scale は、足す前に掛ける値
    float after = 1;                // 足した後の h に掛ける値
    float* h = nullptr;
    const float* norm = nullptr;  // INT8 にする前の正規化の重み。なければ正規化しない
    float eps = 0;
    int n = 0, T = 0;
    const uint32_t* map = nullptr;  // INT8 にするトークン。なければ全部
    int outputs = 0;
    int stride = 0;  // 結果の行の長さ(トークン数)。0 なら、INT8 にする数
  };
  void vec(const Vec& v, const Act& out);
  // gate の活性化関数と up の積。gelu なら GELU、でなければ SiLU
  void activate(const float* gate_up, float* p, int ff, int T, bool gelu);
  // in は Q、K、V を縦につないだもの(heads = 0 なら K、V だけ)。K と V は scratch に書く。
  // rope は [T][rope_dims / 2] の余弦と正弦。ヘッドの先頭の rope_dims 要素だけを回す。halves なら、その前半と後半の要素を組にする
  struct Attn {
    const KvPool* kv;
    int layer;
    int window;  // 0 は全体を見る
    int heads;
    float eps;
    const float *q_norm, *k_norm, *rope;  // なければ、その処理をしない
    bool halves = false;
    int rope_dims = HEAD_DIM;
    int first = 0;  // K と V を書く、scratch の最初の番号
    const float* bias = nullptr;   // Q、K、V に足す値を続けたもの
    int stride = 0;  // 入力とゲートの行の長さ(トークン数)。0 なら T
    const float* squares = nullptr;  // [Q と K][T]。全ヘッドの二乗平均。あれば、q_norm と k_norm は全ヘッドの幅を持つ
    const float* temp = nullptr;   // [T]。Q に掛ける値
    float scale = 0;               // 内積に掛ける値。0 なら 1 / √dim
    bool v_norm = false;           // V も、ヘッドごとに正規化する
    bool only_q = false;           // K と V を作らない。in には Q だけがある
  };
  void qkv(const Attn& a, const float* in, int T, float* q);
  // Attn::squares を求める。in の先頭の q 行と、続く k 行について
  void squares(const float* in, const float* bias, int q, int k, int T, int stride, float* out);
  // gate がなければ、結果をそのまま書く
  void attend(const Attn& a, const Refs& r, const float* q, const float* gate, int T, float* out, bool chain = false);
  // p.open が 0 でなければ、K と V には番地だけを取る。commit の後に kv_open で割り当てる
  void reserve_kv(KvPool& p);
  // open 個のブロックを使えるようにするために、新しく割り当てる大きさ
  size_t kv_more(const KvPool& p, int open) const;
  // 使えるブロックの数を変え、割り当てている大きさの増減を返す。減らすときは、[0, open) の中身だけが残る
  ptrdiff_t kv_open(KvPool& p, int open);
  // 層 [first, first + layers) の scratch の src[i] 番目を、token[i] が指す位置へ書く
  void kv_store(const KvPool& p, const Refs& r, const uint32_t* src, int n, int first, int layers);
  void kv_store(const KvPool& p, const Refs& r, const uint32_t* src, int n) { kv_store(p, r, src, n, 0, p.layers); }
  void kv_copy(const KvPool& p, uint32_t from, uint32_t to);
  // 1 つのブロックを、RAM の block_bytes() バイトへ移すか、そこから戻す。RAM は普通のメモリでよい
  void kv_save(const KvPool& p, uint32_t from, uint8_t* to);
  void kv_load(const KvPool& p, const uint8_t* from, uint32_t to);

  // --- 線形 Attention(Gated DeltaNet)---
  struct Linear {
    const float *conv, *decay, *bias, *norm;  // [チャンネル][kernel]、[heads]、[heads]、[128]
    float eps;
    int stride = 0, ctl_stride = 0;  // in と ctl の行の長さ(トークン数)。0 なら T
  };
  void reserve_states(StatePool& p, int slots);
  // in は Q、K、V、ゲートを縦につないだもの、ctl は β と α。out は [heads * 128][T]。系列は [0, seqs)
  void linear(const StatePool& p, int layer, const Linear& w, const Refs& r, int seqs, const float* in, const float* ctl, int T, float* out, bool keep = false);
  // 層 [first, first + layers) の scratch の src[0]、src[1]、… を順に、枠へ反映する
  void linear_commit(const StatePool& p, int slot, const uint32_t* src, int n, int first, int layers, bool matrix = true);
  void linear_commit(const StatePool& p, int slot, const uint32_t* src, int n) { linear_commit(p, slot, src, n, 0, p.layers); }
  // 投入した順に行う写しと消去。RAM は普通のメモリでよい
  void copy(void* dst, const void* src, size_t n);
  void clear(void* p, size_t n);

  // --- ドラフター。x と out は [要素][T] ---
  // out の o 列目に、from[o] が IN_SLOT 未満なら x の from[o] 列目、以上なら残りの番号の枠の extras を写す
  static constexpr uint32_t IN_SLOT = 1u << 31;
  void gather(const float* x, int T, const StatePool& p, const uint32_t* from, int O, float* out);
  // x の t 列目を、枠の extras に写す
  void keep(const float* x, int T, int t, const StatePool& p, int slot);
  void normalize(const float* x, const float* w, float eps, int n, const Span& t, float* out);
  void normalize(const float* x, const float* w, float eps, int n, int T, float* out) { normalize(x, w, eps, n, {0, T, T, T}, out); }
  void matmul_bf16(const uint8_t* m, int rows, int cols, const float* x, int T, float* out);
  // block トークンごとに独立な、過去方向の畳み込み。係数は base[tap][n] + dynamic[tap][n / group][T]
  void convolve(const float* x, const float* dynamic, const float* base, int kernel, int group, int block, int n, int T, float* out, bool add);
  // 大きい順に k 個。同じ値なら番号の小さい順
  void top_k(const float* logits, int V, int O, int k, uint8_t* work, uint32_t* ids, float* values);
  static size_t top_k_bytes(int O, int k);

  struct Head {
    int vocab, outputs;
    float scale, softcap;
    const uint32_t* masks;  // 選んでよいトークンのビット列を、マスクの番号順に並べたもの
    Shared<Draw> draws;     // 出力ごとの選び方
  };
  static size_t sampler_bytes(int vocab, int outputs);
  void logits(const float* raw, const Head& h, float* logits);
  void sample(const Head& h, const float* logits, uint8_t* work, densil_output* out);

  // --- 順序と時間 ---
  void begin_span();  // 計算時間の測定を始める
  void end_span();
  void signal();      // ここまでの計算が終わったことを CPU へ知らせる
  void wait();        // 直前の signal を待つ
  void hold();        // wait の後に呼ぶ。release まで GPU を動かし続け、省電力で遅くなるのを防ぐ
  void release();
  void sync();
  void flush();       // 投入した命令を、すぐ GPU へ送り出す
  void abort();       // 途中でやめる。投入済みの計算を待ち、測定中の時間を捨てる
  uint64_t take_busy_ns();  // 終わった分の計算時間

  // --- 重みの転送 ---
  struct Item {
    const uint8_t* p;
    size_t bytes;
  };
  // items の順に、2 段の slot へ繰り返し送る。もう一度呼ぶと、残りをやめて先頭から始め直す。
  void stream_start(std::vector<Item> items, uint8_t* const slot[2]);
  uint8_t* stream_acquire();  // 次の重みの転送を待つ命令を投入し、置き場所を返す
  void stream_release();      // 使い終わった段へ、次の重みを送る
  void take_copied(uint64_t& ns, uint64_t& bytes);  // 終わった分の転送

  // --- 重みを、使う順に 1 度ずつ送る(まとめて読むとき)---
  // 2 段の slot を交互に、前から詰めて使う。転送は計算より先へ進み、段を使う計算が終わってから次の重みで上書きする。
  void feed_start(uint8_t* const slot[2], size_t bytes);  // stream_start の転送を終わらせてから始める
  uint8_t* feed_room(size_t n);  // 次の n バイトの置き場所。前に得た場所を使う計算は、すべて投入してあること
  // src の行 [from, from + rows) を、dst の行 at から先へ送る。どちらも 32 の倍数。
  // pool があれば、src はファイルか RAM の並びで、GPU 用の並びへ変えながら送る。なければ、src は固定メモリにある GPU 用の並び
  void feed(const Mat& src, int from, int rows, const Mat& dst, int at, Pool* pool);
  void feed(void* dst, const void* pinned, size_t n);
  int feed_mark();
  void feed_wait(int mark);
  void feed_ready() { feed_wait(feed_mark()); }  // この後の計算を、ここまでに送った重みが届くまで待たせる

  // --- 計算を止めずに、VRAM の値を普通のメモリに残す ---
  void save(void* to, const void* from, size_t n);  // n は、いつも同じ大きさ以下にする
  void save_end();                                  // すべて書き終えるまで待つ

 private:
  struct Impl;
  struct Want {
    uint8_t** p;
    size_t n;
  };
  void* share_bytes(size_t n);
  std::unique_ptr<Impl> d;
  std::vector<Want> wants_;
  size_t pinned_used_ = 0;
};

}  // namespace densil
