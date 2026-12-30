#pragma once
#include "common.hpp"

#include <memory>
#include <utility>
#include <vector>

namespace densil {

// 番地だけを先に取っておき、使う分だけに VRAM を割り当てる配列。[層][ブロック] の順に並び、各層の先頭から同じ数の
// ブロックを使えるようにする。増やしても減らしても、残る部分の番地と中身は変わらない。
// 割り当ての単位は GRAIN で、層の境目がそろっていなければ、隣の層と共有する。
//
// 参照した資料: https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html
class Stretch {
 public:
  static constexpr size_t GRAIN = 2 << 20;

  // 1 層は stride バイト、1 ブロックは block バイト
  Stretch(int layers, size_t stride, size_t block);
  ~Stretch();
  Stretch(const Stretch&) = delete;
  Stretch& operator=(const Stretch&) = delete;

  uint8_t* data() const { return base_; }
  // 割り当てている大きさ
  size_t bytes() const { return bytes_; }
  // 各層の blocks 個を使えるようにするために、新しく割り当てる大きさ
  size_t more(int blocks) const;
  // 足りない分だけを割り当てる。失敗したら元のまま
  void grow(int blocks);
  // 各層の blocks 個から先だけに使っていた分を返す。GPU の計算が終わってから呼ぶ
  void shrink(int blocks);

 private:
  using Run = std::pair<size_t, size_t>;  // 単位の番号 [先頭, 末尾)
  struct Piece {
    Run at;
    uint64_t handle;
  };
  std::vector<Run> used(int blocks) const;
  std::vector<Run> missing(int blocks) const;
  void drop(size_t i);

  uint8_t* base_ = nullptr;
  int layers_;
  size_t stride_, block_, size_, bytes_ = 0;
  std::vector<Piece> pieces_;
};

}  // namespace densil
