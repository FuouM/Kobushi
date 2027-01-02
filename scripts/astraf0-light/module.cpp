// AstraF0_Light (https://github.com/KdaiP/AstraF0_light, MIT) as a WebAssembly
// module: the package's own single-recording path on one thread, with the
// kernels it uses on SSE2 processors. build.py compiles this file together
// with the package's sources, which are not changed.

#include "inference.h"
#include <cstdlib>

namespace astra {
// The package's thread pool, which a team of one never calls.
ThreadBudget::ThreadBudget(int, int, int, bool) {}
ThreadBudget::~ThreadBudget() {}
Team::~Team() {}
void Team::launch(int, Entry) {}
void Team::worker(int) {}
void Team::finish() {}
void Team::submit(const void *, Task) {}
}

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

EXPORT(alloc) void *alloc(int bytes) {
    return std::malloc(bytes);
}
EXPORT(release) void release(void *p) {
    std::free(p);
}
/** Writes n / 160 + 1 frames; 0, or the package's status: -1 not finite, -2 out of memory. */
EXPORT(predict) int predict(const float *audio, int n, float threshold, float *hz, float *confidence) {
    return astra::baseline::predict({audio, size_t(n), astra::Audio::F32}, threshold, hz, confidence, nullptr);
}

// Nothing here can be caught: an exception or a failed check ends in a
// WebAssembly trap, without the library's message and the file access it needs.
namespace std {
inline namespace __1 {
[[noreturn]] void __libcpp_verbose_abort(const char *, ...) noexcept {
    __builtin_trap();
}
}
}
extern "C" void *__cxa_allocate_exception(size_t) {
    __builtin_trap();
}
extern "C" void __cxa_throw(void *, void *, void (*)(void *)) {
    __builtin_trap();
}
