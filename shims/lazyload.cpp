// lazyload.cpp - LD_PRELOAD shim for llama-server / llama-cli, no llama.cpp source change.
// Built and loaded by the llm script (RAM_DEFER_PRELOAD) from $BASE_DIR/shims.
//
// 1. mmap()/madvise(): no MAP_POPULATE and no MADV_WILLNEED, so --load-mode mmap reads
//    the model pages when they are first used instead of all of them at load time.
//    The server listens in seconds; the first prompt is slower.
// 2. common_context_can_seq_rm(): the server decodes 2 tokens at startup to test partial
//    sequence removal. Models with a recurrent part can only answer FULL, so the decode
//    (which reads the MoE weights of the test tokens) is skipped for them.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <sys/mman.h>

struct llama_context;
struct llama_model;

// enum common_context_seq_rm_type in common/common.h
static const int SEQ_RM_FULL = 2;

extern "C" {

typedef void *(*mmap_fn)(void *, size_t, int, int, int, off_t);
typedef int   (*madvise_fn)(void *, size_t, int);
typedef int   (*pmadvise_fn)(void *, size_t, int);

void *mmap(void * addr, size_t len, int prot, int flags, int fd, off_t off) {
    static mmap_fn real = nullptr;
    if (!real) real = (mmap_fn) dlsym(RTLD_NEXT, "mmap");
    if (fd >= 0) {
        flags &= ~MAP_POPULATE;
    }
    return real(addr, len, prot, flags, fd, off);
}

void *mmap64(void * addr, size_t len, int prot, int flags, int fd, off64_t off) {
    static void *(*real)(void *, size_t, int, int, int, off64_t) = nullptr;
    if (!real) real = (void *(*)(void *, size_t, int, int, int, off64_t)) dlsym(RTLD_NEXT, "mmap64");
    if (fd >= 0) {
        flags &= ~MAP_POPULATE;
    }
    return real(addr, len, prot, flags, fd, off);
}

int madvise(void * addr, size_t len, int advice) {
    static madvise_fn real = nullptr;
    if (!real) real = (madvise_fn) dlsym(RTLD_NEXT, "madvise");
    if (advice == MADV_WILLNEED) {
        return 0;
    }
    return real(addr, len, advice);
}

int posix_madvise(void * addr, size_t len, int advice) {
    static pmadvise_fn real = nullptr;
    if (!real) real = (pmadvise_fn) dlsym(RTLD_NEXT, "posix_madvise");
    if (advice == POSIX_MADV_WILLNEED) {
        return 0;
    }
    return real(addr, len, advice);
}

} // extern "C"

// int common_context_can_seq_rm(llama_context *) in libllama-common.so, mangled as
// _Z25common_context_can_seq_rmP13llama_context. If upstream changes the signature the
// interposer is never called and the stock behaviour stays.
int common_context_can_seq_rm(llama_context * ctx) {
    static int (*real)(llama_context *) = nullptr;
    if (!real) real = (int (*)(llama_context *)) dlsym(RTLD_NEXT, "_Z25common_context_can_seq_rmP13llama_context");

    static const llama_model * (*get_model)(const llama_context *) = nullptr;
    static bool (*is_recurrent)(const llama_model *) = nullptr;
    static bool (*is_hybrid)(const llama_model *) = nullptr;
    static uint32_t (*n_rs_seq)(const llama_context *) = nullptr;

    if (!get_model)    get_model    = (const llama_model * (*)(const llama_context *)) dlsym(RTLD_DEFAULT, "llama_get_model");
    if (!is_recurrent) is_recurrent = (bool (*)(const llama_model *)) dlsym(RTLD_DEFAULT, "llama_model_is_recurrent");
    if (!is_hybrid)    is_hybrid    = (bool (*)(const llama_model *)) dlsym(RTLD_DEFAULT, "llama_model_is_hybrid");
    if (!n_rs_seq)     n_rs_seq     = (uint32_t (*)(const llama_context *)) dlsym(RTLD_DEFAULT, "llama_n_rs_seq");

    if (real && get_model && is_recurrent && is_hybrid && n_rs_seq) {
        const llama_model * model = get_model(ctx);
        if (model && n_rs_seq(ctx) == 0 && (is_recurrent(model) || is_hybrid(model))) {
            fprintf(stderr, "[lazyload] startup seq_rm decode skipped (recurrent/hybrid model)\n");
            return SEQ_RM_FULL;
        }
    }
    return real ? real(ctx) : 0;
}
