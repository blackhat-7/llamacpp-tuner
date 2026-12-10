// kmirror.cpp (HSA_TOOLS_LIB prototype): run kernels from a VRAM copy of their kernel arguments.
// Without a large BAR, HIP keeps graph kernargs in host memory, so every kernel's first loads cross PCIe. At each
// doorbell, a kernel packet whose host kernarg bytes equal what this address held the last time it was seen runs from a
// VRAM copy of those bytes instead. A copy is written once and never changed: other bytes at the address make a new one.
// KMIRROR_NOACQ=1: a packet that runs from a copy and whose kernel invalidates its own caches at entry (a code object built
// with the selfacq compiler pass exports __strata_selfacq) skips the command processor's agent-scope acquire. Its kernarg
// loads may then precede the kernel's invalidation, which is safe only because a copy never changes.
// With a large BAR (Resizable BAR), HIP puts graph kernargs in VRAM itself. The CPU reads VRAM through the BAR uncached
// (~1 us a read: comparing them at every doorbell halved decode), so those bytes are never read or copied. HIP writes a
// graph kernarg slot once (an update takes a new slot) and frees it only with its pool, so they too never change: the
// first packet from such an address keeps its acquire, later ones skip it, and freeing the pool forgets its addresses.
// HIP_FORCE_DEV_KERNARG=1 can put plain launches' kernargs in VRAM too, in slots HIP rewrites: then every VRAM packet
// keeps its acquire.
#include <hsa/hsa.h>
#include <hsa/hsa_api_trace.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {
CoreApiTable core;
AmdExtTable amdx;
struct Queue { hsa_queue_t* q; hsa_agent_t agent; uint64_t next; };
struct Copy { uint64_t kobj = 0; uint32_t size = 0; char* dev = nullptr; std::vector<uint8_t> bytes; };
struct Arena { char* base = nullptr; size_t used = 0, cap = 0; bool failed = false; };
std::mutex mu;
std::unordered_map<uint64_t, Queue>* queues;
std::unordered_map<uintptr_t, Copy>* copies;
std::unordered_map<uint64_t, uint32_t>* ksizes;
std::unordered_map<uint64_t, Arena>* arenas;
std::unordered_set<uint64_t>* selfacq;  // kernel objects that invalidate their own caches
std::unordered_map<uintptr_t, uint64_t>* vram_seen;  // VRAM kernarg address -> the kernel object that ran from it
std::vector<std::pair<uintptr_t, uintptr_t>>* vram_pools;  // the VRAM allocations those addresses lie in
hsa_ven_amd_loader_1_00_pfn_t loader;
int loader_state = 0;  // 0 unknown, 1 ok, -1 unavailable
char* staging = nullptr;
const size_t kStaging = 1 << 20, kArena = 64u << 20, kAlign = 64, kBatchAlign = 256;
int enabled = 1, noacq = 0, vram_noacq = 1;
uint64_t n_kernel = 0, n_mirrored = 0, n_uploads = 0, n_upload_bytes = 0, n_changed = 0, n_noacq = 0, n_vram = 0;

void drop_acquire(hsa_kernel_dispatch_packet_t* p) {
  const uint16_t hdr = p->header;
  if (!noacq || ((hdr >> HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) & 3) != HSA_FENCE_SCOPE_AGENT ||
      selfacq->count(p->kernel_object) == 0)
    return;
  p->header = (uint16_t) (hdr & ~(3u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE));
  n_noacq++;
}
double scan_us = 0;

uint32_t kernarg_size(uint64_t kobj) {
  auto it = ksizes->find(kobj);
  if (it != ksizes->end()) return it->second;
  uint32_t sz = 0;
  if (loader_state == 0) {
    loader_state = core.hsa_system_get_major_extension_table_fn(HSA_EXTENSION_AMD_LOADER, 1, sizeof loader, &loader) ==
                           HSA_STATUS_SUCCESS ? 1 : -1;
  }
  const void* host = nullptr;
  // the kernel descriptor's kernarg_size (bytes 8..11) covers the hidden arguments too
  if (loader_state == 1 && loader.hsa_ven_amd_loader_query_host_address((const void*) kobj, &host) == HSA_STATUS_SUCCESS &&
      host != nullptr)
    memcpy(&sz, (const char*) host + 8, 4);
  (*ksizes)[kobj] = sz;
  return sz;
}

bool in_vram(uintptr_t a) {
  for (const auto& [b, e] : *vram_pools)
    if (a >= b && a < e) return true;
  hsa_amd_pointer_info_t info{};
  info.size = sizeof info;
  hsa_device_type_t t;
  if (amdx.hsa_amd_pointer_info_fn((void*) a, &info, nullptr, nullptr, nullptr) != HSA_STATUS_SUCCESS ||
      info.type != HSA_EXT_POINTER_TYPE_HSA ||
      core.hsa_agent_get_info_fn(info.agentOwner, HSA_AGENT_INFO_DEVICE, &t) != HSA_STATUS_SUCCESS || t != HSA_DEVICE_TYPE_GPU)
    return false;
  const auto b = (uintptr_t) info.agentBaseAddress;
  vram_pools->push_back({b, b + info.sizeInBytes});
  return true;
}

hsa_status_t pick_pool(hsa_amd_memory_pool_t p, void* out) {
  hsa_amd_segment_t seg; uint32_t fl = 0; bool alloc = false;
  amdx.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  amdx.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  if (seg != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  amdx.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
  if (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) { *(hsa_amd_memory_pool_t*) out = p; return HSA_STATUS_INFO_BREAK; }
  return HSA_STATUS_SUCCESS;
}
hsa_status_t pick_sys_pool(hsa_amd_memory_pool_t p, void* out) {
  hsa_amd_segment_t seg; uint32_t fl = 0;
  amdx.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  amdx.hsa_amd_memory_pool_get_info_fn(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &fl);
  if (seg == HSA_AMD_SEGMENT_GLOBAL && (fl & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)) { *(hsa_amd_memory_pool_t*) out = p; return HSA_STATUS_INFO_BREAK; }
  return HSA_STATUS_SUCCESS;
}
hsa_status_t find_cpu(hsa_agent_t a, void* out) {
  hsa_device_type_t t; core.hsa_agent_get_info_fn(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_CPU) { *(hsa_agent_t*) out = a; return HSA_STATUS_INFO_BREAK; }
  return HSA_STATUS_SUCCESS;
}

Arena& arena_for(hsa_agent_t agent) {
  Arena& a = (*arenas)[agent.handle];
  if (a.base == nullptr && !a.failed) {
    hsa_amd_memory_pool_t pool{0};
    amdx.hsa_amd_agent_iterate_memory_pools_fn(agent, pick_pool, &pool);
    void* p = nullptr;
    if (pool.handle == 0 || amdx.hsa_amd_memory_pool_allocate_fn(pool, kArena, 0, &p) != HSA_STATUS_SUCCESS) a.failed = true;
    else { a.base = (char*) p; a.cap = kArena; }
    if (staging == nullptr && !a.failed) {
      hsa_agent_t cpu{0}; core.hsa_iterate_agents_fn(find_cpu, &cpu);
      hsa_amd_memory_pool_t sp{0}; amdx.hsa_amd_agent_iterate_memory_pools_fn(cpu, pick_sys_pool, &sp);
      void* s = nullptr;
      if (sp.handle == 0 || amdx.hsa_amd_memory_pool_allocate_fn(sp, kStaging, 0, &s) != HSA_STATUS_SUCCESS) a.failed = true;
      else { staging = (char*) s; amdx.hsa_amd_agents_allow_access_fn(1, &agent, nullptr, s); }
    }
    if (a.failed) fprintf(stderr, "kmirror: no VRAM arena; kernels keep host kernargs\n");
  }
  return a;
}

void scan(Queue& Q, uint64_t last) {
  if (last + 1 <= Q.next) return;
  const auto t0 = std::chrono::steady_clock::now();
  auto* ring = (hsa_kernel_dispatch_packet_t*) Q.q->base_address;
  const uint64_t mask = Q.q->size - 1;
  uint64_t first = Q.next;
  if (last - first >= Q.q->size) first = last - Q.q->size + 1;
  std::vector<std::pair<hsa_kernel_dispatch_packet_t*, Copy*>> fresh;
  for (uint64_t i = first; i <= last; ++i) {
    hsa_kernel_dispatch_packet_t* p = &ring[i & mask];
    const uint16_t hdr = __atomic_load_n(&p->header, __ATOMIC_ACQUIRE);
    if ((hdr & 0xff) != HSA_PACKET_TYPE_KERNEL_DISPATCH || p->kernarg_address == nullptr) continue;
    n_kernel++;
    const auto addr = (uintptr_t) p->kernarg_address;
    if (auto v = vram_seen->find(addr); v != vram_seen->end()) {
      n_vram++;
      if (v->second != p->kernel_object) v->second = p->kernel_object;  // another kernel: this run keeps its acquire
      else if (enabled && vram_noacq) drop_acquire(p);
      continue;
    }
    const uint32_t sz = kernarg_size(p->kernel_object);
    if (sz == 0 || sz > 4096) continue;
    auto it = copies->find(addr);
    if (it == copies->end()) {
      if (in_vram(addr)) { vram_seen->emplace(addr, p->kernel_object); n_vram++; continue; }  // first run keeps its acquire
      it = copies->emplace(addr, Copy{}).first;
    }
    const uint8_t* h = (const uint8_t*) p->kernarg_address;
    Copy& c = it->second;
    if (c.kobj != p->kernel_object || c.size != sz || memcmp(c.bytes.data(), h, sz) != 0) {
      if (c.size != 0) n_changed++;
      c.kobj = p->kernel_object; c.size = sz; c.dev = nullptr; c.bytes.assign(h, h + sz);
      continue;  // first time these bytes are seen here: they run from host memory once
    }
    if (!enabled) continue;
    if (c.dev == nullptr) { fresh.push_back({p, &c}); continue; }
    p->kernarg_address = c.dev;
    n_mirrored++;
    drop_acquire(p);
  }
  if (!fresh.empty()) {
    Arena& a = arena_for(Q.agent);
    size_t off = 0, n = 0;
    const size_t base = (a.used + kBatchAlign - 1) / kBatchAlign * kBatchAlign;
    for (auto& [p, c] : fresh) {
      const size_t sz = (c->size + kAlign - 1) / kAlign * kAlign;
      if (a.failed || base + off + sz > a.cap || off + sz > kStaging) break;
      memcpy(staging + off, c->bytes.data(), c->size);
      off += sz; n++;
    }
    if (n > 0 && core.hsa_memory_copy_fn(a.base + base, staging, off) == HSA_STATUS_SUCCESS) {
      off = 0;
      for (size_t k = 0; k < n; ++k) {
        auto& [p, c] = fresh[k];
        c->dev = a.base + base + off;
        off += (c->size + kAlign - 1) / kAlign * kAlign;
        p->kernarg_address = c->dev;
        n_mirrored++;
        if (k == 0) {
          // the copy engine wrote these bytes behind the GPU's caches: invalidate them before the first reader
          const uint16_t hdr = p->header;
          p->header = (uint16_t) ((hdr & ~(3u << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE)) |
                                  (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE));
        } else {
          drop_acquire(p);
        }
      }
      a.used = base + off; n_uploads++; n_upload_bytes += off;
    }
  }
  Q.next = last + 1;
  scan_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
}

void hook(hsa_signal_t s, hsa_signal_value_t v) {
  std::lock_guard<std::mutex> l(mu);
  auto it = queues->find(s.handle);
  if (it != queues->end()) scan(it->second, (uint64_t) v);
}
void my_screl(hsa_signal_t s, hsa_signal_value_t v) { hook(s, v); core.hsa_signal_store_screlease_fn(s, v); }
void my_rlx(hsa_signal_t s, hsa_signal_value_t v) { hook(s, v); core.hsa_signal_store_relaxed_fn(s, v); }
hsa_status_t my_qcreate(hsa_agent_t a, uint32_t size, hsa_queue_type32_t t, void (*cb)(hsa_status_t, hsa_queue_t*, void*),
                        void* d, uint32_t ps, uint32_t gs, hsa_queue_t** q) {
  const hsa_status_t st = core.hsa_queue_create_fn(a, size, t, cb, d, ps, gs, q);
  if (st == HSA_STATUS_SUCCESS) {
    std::lock_guard<std::mutex> l(mu);
    (*queues)[(*q)->doorbell_signal.handle] = Queue{*q, a, core.hsa_queue_load_write_index_relaxed_fn(*q)};
  }
  return st;
}
struct Symbols { bool marked = false; std::vector<uint64_t> kernels; };
hsa_status_t collect(hsa_executable_t, hsa_executable_symbol_t sym, void* data) {
  auto* out = (Symbols*) data;
  hsa_symbol_kind_t kind;
  core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_TYPE, &kind);
  if (kind == HSA_SYMBOL_KIND_KERNEL) {
    uint64_t kobj = 0;
    core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kobj);
    out->kernels.push_back(kobj);
  } else if (kind == HSA_SYMBOL_KIND_VARIABLE) {
    uint32_t len = 0;
    core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH, &len);
    std::string name(len, '\0');
    core.hsa_executable_symbol_get_info_fn(sym, HSA_EXECUTABLE_SYMBOL_INFO_NAME, name.data());
    if (name == "__strata_selfacq") out->marked = true;
  }
  return HSA_STATUS_SUCCESS;
}
hsa_status_t my_freeze(hsa_executable_t ex, const char* opts) {
  const hsa_status_t st = core.hsa_executable_freeze_fn(ex, opts);
  if (st != HSA_STATUS_SUCCESS || !noacq) return st;
  Symbols syms;
  core.hsa_executable_iterate_symbols_fn(ex, collect, &syms);
  if (syms.marked) {
    std::lock_guard<std::mutex> l(mu);
    selfacq->insert(syms.kernels.begin(), syms.kernels.end());
  }
  return st;
}
hsa_status_t my_pool_free(void* ptr) {
  {
    std::lock_guard<std::mutex> l(mu);
    const auto base = (uintptr_t) ptr;
    for (auto it = vram_pools->begin(); it != vram_pools->end(); ++it) {
      if (it->first != base) continue;
      const uintptr_t end = it->second;
      vram_pools->erase(it);
      for (auto s = vram_seen->begin(); s != vram_seen->end();) s = s->first >= base && s->first < end ? vram_seen->erase(s) : std::next(s);
      break;
    }
  }
  return amdx.hsa_amd_memory_pool_free_fn(ptr);
}
hsa_status_t my_qdestroy(hsa_queue_t* q) {
  { std::lock_guard<std::mutex> l(mu); queues->erase(q->doorbell_signal.handle); }
  return core.hsa_queue_destroy_fn(q);
}
void report() {
  fprintf(stderr, "kmirror: %s, %lu kernel packets, %lu from VRAM copies, %lu from HIP's VRAM kernargs (%zu addresses), "
          "%lu without acquire (%zu self-acquiring kernels), %lu changed, %lu uploads (%lu KiB), scan %.1f ms\n",
          enabled ? "on" : "off", (unsigned long) n_kernel, (unsigned long) n_mirrored, (unsigned long) n_vram,
          vram_seen->size(), (unsigned long) n_noacq, selfacq->size(), (unsigned long) n_changed, (unsigned long) n_uploads,
          (unsigned long) (n_upload_bytes >> 10), scan_us / 1000);
}
}  // namespace

extern "C" bool OnLoad(HsaApiTable* t, uint64_t, uint64_t, const char* const*) {
  if (const char* e = getenv("KMIRROR")) enabled = atoi(e);
  if (const char* e = getenv("KMIRROR_NOACQ")) noacq = atoi(e);
  if (const char* e = getenv("HIP_FORCE_DEV_KERNARG")) vram_noacq = atoi(e) == 0;
  fprintf(stderr, "kmirror: loaded, KMIRROR=%d KMIRROR_NOACQ=%d\n", enabled, noacq);
  queues = new std::unordered_map<uint64_t, Queue>();
  copies = new std::unordered_map<uintptr_t, Copy>();
  ksizes = new std::unordered_map<uint64_t, uint32_t>();
  arenas = new std::unordered_map<uint64_t, Arena>();
  selfacq = new std::unordered_set<uint64_t>();
  vram_seen = new std::unordered_map<uintptr_t, uint64_t>();
  vram_pools = new std::vector<std::pair<uintptr_t, uintptr_t>>();
  core = *t->core_;
  amdx = *t->amd_ext_;
  t->core_->hsa_signal_store_screlease_fn = my_screl;
  t->core_->hsa_signal_store_relaxed_fn = my_rlx;
  t->core_->hsa_queue_create_fn = my_qcreate;
  t->core_->hsa_queue_destroy_fn = my_qdestroy;
  t->core_->hsa_executable_freeze_fn = my_freeze;
  t->amd_ext_->hsa_amd_memory_pool_free_fn = my_pool_free;
  atexit(report);
  return true;
}
