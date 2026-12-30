#include "vmem.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <string>

namespace densil {
namespace {

// ドライバの関数。CUDA の入っていない PC でも起動できるよう、直接はリンクしない。
struct Driver {
  decltype(&cuMemAddressReserve) reserve;
  decltype(&cuMemAddressFree) free;
  decltype(&cuMemCreate) create;
  decltype(&cuMemRelease) release;
  decltype(&cuMemMap) map;
  decltype(&cuMemUnmap) unmap;
  decltype(&cuMemSetAccess) access;

  Driver() {
    find(reserve, "cuMemAddressReserve"), find(free, "cuMemAddressFree"), find(create, "cuMemCreate"), find(release, "cuMemRelease");
    find(map, "cuMemMap"), find(unmap, "cuMemUnmap"), find(access, "cuMemSetAccess");
    decltype(&cuDeviceGetAttribute) attribute;
    find(attribute, "cuDeviceGetAttribute");
    int on = 0;
    if (attribute(&on, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0) != CUDA_SUCCESS || !on) missing();
  }

 private:
  [[noreturn]] static void missing() { fail(DENSIL_UNSUPPORTED, tr("this GPU driver cannot change the size of the KV cache", "この GPU のドライバでは、KV の大きさを変えられません")); }
  template <class F>
  static void find(F& f, const char* name) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult r;
    if (cudaGetDriverEntryPointByVersion(name, &p, CUDART_VERSION, cudaEnableDefault, &r) != cudaSuccess || !p) missing();
    f = reinterpret_cast<F>(p);
  }
};
const Driver& driver() {
  static const Driver d;
  return d;
}

constexpr CUmemLocation HERE{CU_MEM_LOCATION_TYPE_DEVICE, {0}};
CUdeviceptr address(uint8_t* p) { return reinterpret_cast<CUdeviceptr>(p); }

}  // namespace

Stretch::Stretch(int layers, size_t stride, size_t block) : layers_(layers), stride_(stride), block_(block), size_((layers * stride + GRAIN - 1) / GRAIN * GRAIN) {
  CUdeviceptr p = 0;
  if (const CUresult e = driver().reserve(&p, size_, GRAIN, 0, 0); e != CUDA_SUCCESS) fail(DENSIL_NO_MEMORY, tr("could not reserve addresses for the KV cache (", "KV の番地を取れません(") + std::to_string(e) + ")");
  base_ = reinterpret_cast<uint8_t*>(p);
}
Stretch::~Stretch() {
  while (!pieces_.empty()) drop(pieces_.size() - 1);
  driver().free(address(base_), size_);
}

std::vector<Stretch::Run> Stretch::used(int blocks) const {
  std::vector<Run> v;
  for (size_t l = 0; blocks && l < size_t(layers_); ++l) {
    const Run r{l * stride_ / GRAIN, (l * stride_ + size_t(blocks) * block_ + GRAIN - 1) / GRAIN};
    if (!v.empty() && r.first <= v.back().second) v.back().second = r.second;
    else v.push_back(r);
  }
  return v;
}
std::vector<Stretch::Run> Stretch::missing(int blocks) const {
  std::vector<bool> have(size_ / GRAIN);
  for (const Piece& p : pieces_) std::fill(have.begin() + ptrdiff_t(p.at.first), have.begin() + ptrdiff_t(p.at.second), true);
  std::vector<Run> v;
  for (const Run& r : used(blocks))
    for (size_t i = r.first; i < r.second; ++i) {
      if (have[i]) continue;
      if (!v.empty() && v.back().second == i) ++v.back().second;
      else v.push_back({i, i + 1});
    }
  return v;
}
size_t Stretch::more(int blocks) const {
  size_t n = 0;
  for (const Run& r : missing(blocks)) n += r.second - r.first;
  return n * GRAIN;
}

void Stretch::grow(int blocks) {
  const size_t before = pieces_.size();
  for (const Run& r : missing(blocks)) {
    const size_t n = (r.second - r.first) * GRAIN;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED, prop.location = HERE;
    CUmemGenericAllocationHandle h = 0;
    const CUdeviceptr at = address(base_) + r.first * GRAIN;
    CUresult e = driver().create(&h, n, &prop, 0);
    if (e == CUDA_SUCCESS) {
      e = driver().map(at, n, 0, h, 0);
      if (e != CUDA_SUCCESS) driver().release(h);
    }
    if (e == CUDA_SUCCESS) {
      pieces_.push_back({r, h}), bytes_ += n;
      const CUmemAccessDesc access{HERE, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
      e = driver().access(at, n, &access, 1);
    }
    if (e == CUDA_SUCCESS) continue;
    while (pieces_.size() > before) drop(pieces_.size() - 1);
    fail(DENSIL_NO_MEMORY, tr("could not allocate VRAM: ", "VRAM を ") + std::to_string(n >> 20) + tr(" MiB (", " MiB 確保できません(") + std::to_string(e) + ")");
  }
}
void Stretch::shrink(int blocks) {
  const auto keep = used(blocks);
  for (size_t i = pieces_.size(); i-- > 0;) {
    const Run at = pieces_[i].at;
    if (std::none_of(keep.begin(), keep.end(), [&](const Run& r) { return r.first < at.second && at.first < r.second; })) drop(i);
  }
}
void Stretch::drop(size_t i) {
  const Piece p = pieces_[i];
  const size_t n = (p.at.second - p.at.first) * GRAIN;
  driver().unmap(address(base_) + p.at.first * GRAIN, n);
  driver().release(p.handle);
  bytes_ -= n;
  pieces_.erase(pieces_.begin() + ptrdiff_t(i));
}

}  // namespace densil
