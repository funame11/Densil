#pragma once
#include "common.hpp"
#include "cpu.hpp"
#include "gpu.hpp"
#include "host.hpp"
#include "igpu.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <vector>

namespace densil {

// densil_core::TensorKind と同じ番号。
enum Kind : uint32_t {
  TokenEmbd, OutputNorm, Output, AttnNorm, AttnQ, AttnK, AttnV, AttnGate, AttnOutput, AttnQNorm, AttnKNorm, AttnPostNorm,
  FfnNorm, FfnGate, FfnUp, FfnDown, FfnPostNorm, KindCount,
  // ドラフターだけにあるもの
  FeatureProj = KindCount, FeatureNorm, SelectorHidden, SelectorPrev, SelectorNext, AttnConvBase, AttnConvProj, FfnConvBase, FfnConvProj, DraftKindCount,
  // 線形 Attention の層だけにあるもの
  LinearIn = DENSIL_KIND_LINEAR_IN, LinearCtl, LinearConv, LinearDecay, LinearBias, LinearNorm, LinearOut,
  // あるモデルだけが持つもの
  AttnQBias = DENSIL_KIND_ATTN_Q_BIAS, AttnKBias, AttnVBias, AllKinds,
  // MTP だけにあるもの
  MtpIn = DENSIL_KIND_MTP_IN, MtpEmbedNorm, MtpHiddenNorm, MtpOut
};

// 同じ入力を使う行列を、縦につないだもの。GPU 用の並びで置く。形式が同じ隣どうしは、1 つの行列にまとめて計算する。
struct Stack {
  struct Part {
    Enc enc;
    int row, rows;
    size_t at;  // 先頭からの位置
    float factor;
  };
  std::vector<Part> parts;
  int rows = 0, cols = 0;
  size_t bytes = 0;    // 置くのに要る大きさ
  size_t weights = 0;  // そのうち重み

  void add(Enc e, int n, float factor);
  // p に置いたときの、part の行 [from, from + n)。from は 32 の倍数
  Mat mat(uint8_t* p, const Part& s, int from, int n) const;
  bool uses(bool (*f)(Enc)) const;
};
// 入力側と、その結果を入力とする出力側。続けて置く。FFN では gate と up、down。Attention では Q、K、V とゲート、出力
struct Block {
  Stack in, out;
  size_t bytes() const { return in.bytes + out.bytes; }
  size_t weights() const { return in.weights + out.weights; }
};

class Engine {
 public:
  explicit Engine(const densil_config& c);
  ~Engine();

  void* tensor_begin(const densil_tensor& t);
  void tensor_commit(void* dst);
  void ready();

  uint64_t submit(const densil_step& s);
  uint64_t submit_read(const densil_read& r);
  void mask(uint64_t ticket, const uint32_t* bits, uint32_t words);
  void cancel(uint64_t ticket);
  void wait(uint64_t ticket, densil_output* out, float* logits);
  void commit(uint64_t ticket, const densil_commit* commits, uint32_t n);
  void draft(const densil_draft* d, uint32_t n, uint32_t* ids, float* scores, uint32_t* depth);
  void kv_copy(const uint32_t* global_pairs, uint32_t n_global, const uint32_t* local_pairs, uint32_t n_local);
  void state_copy(const uint32_t* pairs, uint32_t n);
  void saved_data(uint32_t part, uint32_t id, void** data, uint64_t* bytes);

  void set_places(const uint32_t* places, uint32_t n);
  void set_kv_blocks(uint32_t n);
  void set_igpu_share(float gate_up, float down);
  densil_info info() const;
  densil_stats stats();
  std::vector<densil_layer_time> timeline();

 private:
  struct Layer {
    uint32_t place = 0, copies = 0, attn_place = 0;
    int rope = -1;  // 余弦と正弦の表の番号。-1 は RoPE なし
    float* qkv_bias = nullptr;  // Q、K、V に足す値を続けたもの
    int window = 0;
    int hd = 0, qd = 0, kd = 0;  // ヘッドの次元と、Q、K の幅
    float out_scale = 1;
    bool linear = false;
    int kv = 0;     // 同じ種類の層の中での番号。線形なら states_、window があれば local_、なければ global_
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *attn_post = nullptr, *ffn_norm = nullptr, *ffn_post = nullptr;
    Block attn, ffn;
    // GPU 用の並び。常駐なら VRAM、転送なら固定メモリ
    uint8_t *attn_at = nullptr;
    uint8_t *vram = nullptr, *pinned = nullptr;  // FFN
    HostMem ram;                                 // FFN。RAM 用の並び
    int ram_id = -1;
    Mat gate{}, up{}, down{};  // ram の中の行列
    bool igpu[2]{};            // 内蔵 GPU で計算できるか。gate と up、down
    bool same = true;          // RAM 用の並びから、GPU 用の並びを作れる
    HostMem away;              // VRAM から外している間の写し。ほかから戻せないときだけ使う
    // 線形 Attention
    Stack ctl;
    uint8_t* ctl_at = nullptr;
    float *conv = nullptr, *decay = nullptr, *bias = nullptr, *norm = nullptr;
  };
  struct DraftLayer {
    Block attn, ffn;
    uint8_t *attn_at = nullptr, *ffn_at = nullptr, *attn_conv = nullptr, *ffn_conv = nullptr;
    float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *ffn_norm = nullptr, *attn_base = nullptr, *ffn_base = nullptr;
    // 本体の KV を読むドラフターだけにあるもの
    float *attn_post = nullptr, *ffn_post = nullptr, out_scale = 1;
    double theta = 0;
    int hd = 0;
    size_t stride = 0;  // draft_rope_ の 1 トークン分
    bool local = false;
  };
  using Id = std::array<uint32_t, 3>;  // {draft, layer, kind}
  // まとめて読むときに、Attention を続けて計算する範囲。1 つの系列の続き
  struct Span64 {
    int first, count;
    uint32_t state, block;        // 状態の番号と、最後のトークンが入るグローバル層のブロック
    uint32_t save = DENSIL_NONE;  // ここまで進めた状態の写し先
  };
  struct Job {
    std::vector<uint32_t> tokens, seqs, parents, positions, picks;
    uint32_t flags = 0, masks = 0;
    std::vector<Span64> spans;  // まとめて読むときだけ
  };
  // CPU で書いた Batch と表を、GPU へ写して使うための領域
  struct RefBuf {
    Shared<uint32_t> host;
    uint32_t* dev = nullptr;
    Batch& batch() const { return *reinterpret_cast<Batch*>(host.host); }
  };

  void loop();
  void step(const Job& j);
  void read(const Job& j);
  void embed(const Job& j);  // 入力の埋め込みと、位置で決まる値を、CPU で求める
  void matmul(const Stack& m, uint8_t* p, int T, float* out) { matmul(m, p, T, out, 0, m.rows); }
  void matmul(const Stack& m, uint8_t* p, int T, float* out, int from, int rows) { matmul(m, p, x_, {0, T, T, T}, out, from, rows); }  // 行 [from, from + rows) だけ
  void matmul(const Stack& m, uint8_t* p, const Act& x, const Span& t, float* out, int from, int rows);
  // x のうち t の範囲のトークンについて、Attention の結果を [D][t.out] の out に書く。y は途中の入力の置き場所
  void send_turns(int T);
  void attention(const Layer& l, uint8_t* p, const Refs& r, int seqs, int T);
  void mix(const Layer& l, const Refs& r, int seqs, const Span& t, const float* in, const float* ctl, const Act& y, bool chain);
  void gpu_ffn_step(const Block& f, uint8_t* p, int ff, int T);
  void ram_ffn_step(Layer& l, uint32_t index, int T, Clock::time_point start);
  struct Tiles {
    Mat gate, up;
    bool one = false;  // gate と up を 1 つの行列として計算できる
    int step = 0;
    size_t bytes(int n) const { return Mat::bytes(n, gate.cols, gate.enc) + Mat::bytes(n, up.cols, up.enc); }
  };
  struct Fed {
    Mat gate, up;
    int mark = 0;
  };
  std::vector<Fed> fed_;  // 先に送った、最初の FFN の先頭
  Tiles tiles(const Layer& l, int T);
  Fed feed_tile(const Layer& l, const Tiles& v, int a, int n);
  void feed_first(int T);
  void read_ffn(Layer& l, int T, densil_stats& s);
  void finish(const Job& j, const Gpu::Vec& last);
  void choose(const Job& j);  // x_ から、次のトークンを選ぶ
  void read_draft(const Job& j, const std::vector<Refs>& refs);
  size_t carve(size_t T, size_t O, size_t widest, size_t attn, bool sub);
  bool can_read(const densil_config& c) const;
  void record(const densil_stats& s, int T, Clock::time_point start);
  void check_alive() const;
  void check_idle() const;
  void check_seq(const densil_seq& s, uint32_t length) const;
  // 系列の表を buf に書く
  void put_seq(const RefBuf& buf, uint32_t i, const densil_seq& s, uint32_t length) const;
  Refs send(const RefBuf& buf, uint32_t n_seqs);
  // dims 要素を回す表の、t 番目のトークンの分。factors があれば、周波数をその値で割る。余弦と正弦には scale を掛ける
  static void fill_rope(float* out, int t, uint32_t position, double theta, int dims, const float* factors = nullptr, double scale = 1);
  uint8_t* state_at(uint32_t i);  // 番号は、VRAM の枠、RAM の領域の順
  void move_state(uint32_t from, uint32_t to);
  void check_save(const densil_commit& c) const;
  // 選ぶ位置を j と map_、draws_ に入れる。token は、選ぶ位置の番号を、tokens の添字に変える
  void take_picks(Job& j, const densil_pick* picks, uint32_t n, uint32_t masks, const std::vector<uint32_t>& token);
  void check_picks(uint32_t n, const densil_pick* picks, uint32_t masks) const;
  uint64_t launch(Job&& j);
  bool has(uint32_t feature) const { return c_.features & feature; }
  bool has_kind(uint32_t kind, bool linear) const;
  std::pair<int, int> shape(const Id& id) const;
  void plan_tensors(const densil_config& c);
  Mat* ram_matrix(const densil_tensor& t);
  Stack stack(uint32_t draft, uint32_t layer, std::initializer_list<uint32_t> kinds) const;
  // x の範囲 t にある中間特徴から、ドラフターの KV を作る。at は commit_rope_ の空いている場所
  void commit_draft(const Refs& r, const Act& x, const Span& t, const uint32_t* positions, int at);
  void draft_some(const densil_draft* d, int n, uint32_t* ids, float* scores);
  bool mtp() const { return !draft_.empty() && dc_.kind == DENSIL_DRAFT_MTP; }
  bool assistant() const { return !draft_.empty() && dc_.kind == DENSIL_DRAFT_ASSISTANT; }
  // ドラフターの Q、K と V の幅。本体の KV を読むなら、K と V はない
  int draft_q() const { return int(dc_.n_head) * (assistant() ? std::max(HD_, global_.dim) : mtp() ? HD_ : HEAD_DIM); }
  int draft_kv() const { return assistant() ? 0 : int(dc_.n_kv_head) * (mtp() ? HD_ : HEAD_DIM); }
  void reserve_mtp(const densil_config& c);
  void gather_mtp(const densil_commit* commits, uint32_t n);
  void commit_mtp(const Refs& r, int n, const uint32_t* positions, int at);
  // [n] 個の系列を進め、求めた位置の数を返す
  int mtp_some(const densil_draft* d, int n, uint32_t* ids, float* scores);
  // draft_h0_ の埋め込みと tmp_ の特徴から 1 つ進め、出力ヘッドの入力を x_ に、次の特徴を tmp_ に置く
  void mtp_step(const Refs& r, int n, int depth);
  void assist_step(const Refs& r, int n);
  void reserve_assistant(const densil_config& c);
  // cat_ から、埋め込みと特徴をまとめた T 個を h_ に作り、Attention の入力を x_ に置く
  void enter_mtp(int T);
  void start_stream();
  bool streaming_ = false;  // 次のステップのために、重みを送り始めているか

  densil_config c_;
  int D_, FF_, HD_, QD_, KD_, V_, rope_dims_;
  int LC_, LV_;  // 線形 Attention の、畳み込みのチャンネルと、V の幅
  int read_ = 0;  // まとめて読めるトークン数。0 なら使えない
  bool vnni_;
  Lanes lanes_;  // RAM 側の層の、計算中の行列に渡す活性値
  Pool pool_;
  Gpu gpu_;
  std::vector<Layer> layers_;
  // ドラフター。層がなければ使わない
  densil_draft_config dc_{};
  std::vector<uint32_t> targets_;
  std::vector<DraftLayer> draft_;

  // --- 読み込み ---
  std::map<Id, std::vector<densil_tensor>> tensors_;  // これから渡されるもの。行の順
  std::set<std::array<uint32_t, 4>> loaded_;          // {draft, layer, kind, first_row}
  size_t n_tensors_ = 0;
  // 書き込み中のテンソル。仮に置く領域は使い回す
  struct Open {
    densil_tensor t;
    HostMem staging;
  };
  std::map<void*, Open> open_;
  std::vector<HostMem> spare_;
  bool ready_ = false;

  // --- VRAM ---
  size_t vram_used_ = 0, ram_used_ = 0;
  uint32_t kv_blocks_ = 0;  // VRAM を割り当ててある、グローバル層のブロックの数
  Act x_{};
  float *ctl_ = nullptr, *h_, *tmp_, *qkvg_, *q_, *att_, *f_, *gu_, *p_, *raw_, *logits_, *out_norm_;
  uint8_t *head_at_, *sampler_, *ring_[2]{};
  size_t ring_bytes_ = 0;
  size_t ffn_floats_ = 0;  // p_ に置ける値の数。gu_ はその 2 倍
  // 通常のステップの x_、h_、tmp_、f_、raw_、logits_ と、まとめて読むときの値は、同じ領域を使い分ける
  uint8_t* work_ = nullptr;
  struct Wide {
    float *h, *f, *emb;  // [D][T]
    Act in, mid;               // D 個と、FFN の幅の入力
    Act feat;                  // ドラフターに渡す中間特徴。feat_ に置く
  } wide_{};
  Mat embed_mat_{};
  std::vector<float> rope_factors_;
  Stack head_, feat_in_;  // feat_in_ は、中間特徴をまとめる行列
  Stack draft_head_, feat_out_;
  uint8_t *draft_head_at_ = nullptr, *feat_out_at_ = nullptr;
  StatePool feats_;  // 本体の最後の特徴。グローバル層の KV のブロックごとに、最後に書いたトークンの分を持つ
  KvPool global_, local_, draft_kv_;
  StatePool states_;
  std::vector<HostMem> saved_;  // RAM に置く状態。使い始めるまで空
  size_t saved_block_bytes(int part) const;
  HostMem& saved_block(int part, uint32_t i);
  std::vector<HostMem> saved_kv_[2];  // RAM に置く、グローバル層とローカル層の KV のブロック。使い始めるまで空
  // 中間特徴 [層 * D][T]、畳み込みの係数、特徴をまとめる行列、候補を絞る行列
  float *feat_ = nullptr, *dyn_ = nullptr, *feat_norm_ = nullptr, *draft_norm_ = nullptr;
  uint8_t *feat_at_ = nullptr, *selector_ = nullptr;
  // MTP。直前のステップの、入力の埋め込みと最後の特徴 [D][T]、まとめる前の入力 [2D][T]。feat_in_ と feat_norm_ も使う
  float *emb_ = nullptr, *hid_ = nullptr, *cat_ = nullptr, *emb_norm_ = nullptr;

  // --- CPU とやり取りする領域 ---
  HostMem embed_;
  Shared<float> h0_, y_, sum1_, scale1_, temp_;
  Shared<int8_t> q1_;
  Shared<int> sub1_;
  // 余弦と正弦の表の種類
  struct Turn {
    double theta;
    bool scaled;  // rope_factors と rope_scale を使うか
    int dims;     // 回す要素の数
    bool operator==(const Turn&) const = default;
  };
  std::vector<Turn> turns_;
  std::vector<Shared<float>> rope_;
  std::vector<float*> rope_at_;  // その写し
  float *temp_at_ = nullptr, *commit_rope_at_ = nullptr;
  Shared<uint32_t> map_, mask_;
  Shared<Draw> draws_;
  Shared<densil_output> out_;
  RefBuf step_refs_, commit_refs_, draft_refs_;
  RefBuf read_refs_;  // Batch と、1 系列分の表 2 つを、範囲ごとに続けて置く
  size_t read_spans_ = 0;
  size_t read_words() const { return sizeof(Batch) / 4 + 2 * size_t(stride_); }
  int stride_ = 0;  // 表の 1 系列分の長さ
  int local_window_ = 0;  // 最後のローカル層の範囲
  Shared<uint32_t> commit_src_, commit_order_, commit_from_, draft_from_, cand_ids_;
  Shared<float> commit_rope_, draft_rope_, draft_h0_, cand_values_, gate_;
  HostMem selector_prev_, selector_next_;
  HostMem g_, u_, act_, q2_, sum2_, scale2_, sub2_;
  std::vector<float> host_logits_;

  // --- 内蔵 GPU ---
  std::unique_ptr<Igpu> igpu_;
  std::string igpu_note_;
  std::future<void> igpu_open_;  // 準備は、重みの読み込みと並行に進める。ready が待つ
  std::unique_ptr<Igpu> unused_igpu_;  // 準備に失敗したもの
  std::atomic<uint32_t> shared_{0};    // 内蔵 GPU と共有し終えた層の数
  void open_kv(uint32_t n);
  void open_igpu();
  void wait_shared(uint32_t layer);
  void place(const densil_tensor& t, void* dst);
  struct Ids {
    int q1, sum1, sub1, scale1, g, u, q2, sum2, sub2, scale2, y;
  } ids_{};
  // 内蔵 GPU が受け持つ行の割合。トークン数の桁ごとに、gate と up、down
  // [T の区間][形式][gate と up、down]。CPU と内蔵 GPU の速さの比は、形式で大きく違う。0 はまだ決めていない。
  // recent_ は最後に使った割合で、初めての形式はここから始める
  float share_[7][32][2]{}, recent_[7][2];
  std::optional<std::array<float, 2>> fixed_share_;

  double pcie_peak_ = 0;

  // --- 投入と完了 ---
  std::mutex m_;
  std::condition_variable cv_;
  std::optional<Job> job_;
  bool running_ = false, stop_ = false, masked_ = false;
  std::atomic<bool> cancel_{false};
  uint64_t ticket_ = 0;
  uint32_t last_tokens_ = 1;
  Job last_;              // 直前に終わったステップ
  bool committable_ = false;
  bool plugged_ = true;  // このステップの間、電源につながっていると見なすか
  uint64_t step_wait_ns_ = 0, step_ram_ns_ = 0, step_igpu_bytes_ = 0;  // 実行中のステップの分
  std::optional<Error> error_, dead_;
  densil_stats stats_{};
  std::vector<densil_layer_time> times_, last_times_;
  std::thread thread_;
};

}  // namespace densil
