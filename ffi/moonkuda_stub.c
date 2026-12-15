/* MoonKUDA C stub: thin ABI adapter for nvcuda.dll (CUDA Driver API).
 *
 * THIRD-PARTY NOTICE: parts of this file are derived from ggml
 * (https://github.com/ggml-org/ggml, MIT License,
 * Copyright (c) 2023-2024 The ggml authors). Specifically: the IQ1_S lookup
 * table ku_iq1s_grid[2048*8] is taken from ggml/src/ggml-common.h, and the
 * block dequantization routines for Q4_0, Q8_0, Q4_K, Q6_K, BF16 and IQ1_S
 * follow the structure and block geometry of ggml/src/ggml-quants.c.
 * The upstream copyright notice and permission notice are reproduced below as
 * required by the MIT license, and the same text is kept in LICENSE.ggml in
 * the repository root.
 *
 * MIT License
 *
 * Copyright (c) 2023-2024 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * DESIGN RULE: this file contains NO management logic. No handle tables, no
 * lifetime tracking, no parameter packing, no launch validation. All of that
 * lives in MoonBit (moonkuda/*.mbt). This stub only:
 *   1. dynamically loads nvcuda.dll (LoadLibrary/GetProcAddress) so there is
 *      no link-time dependency and no-GPU machines can fall back to CPU sim;
 *   2. passes opaque handles as uint64_t values;
 *   3. accepts PTX source as a (ptr,len) byte pair;
 *   4. accepts a packed kernel-parameter window as an array of uint64_t;
 *   5. decodes cuGetErrorString into a caller-provided byte buffer.
 */
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* ---- function pointer typedefs (CUDA Driver API v2) ---- */
typedef int (*fn_cuInit)(unsigned int);
typedef int (*fn_cuDeviceGetCount)(int *);
typedef int (*fn_cuDeviceGet)(int *, int);
typedef int (*fn_cuDeviceComputeCapability)(int *, int *, int);
typedef int (*fn_cuCtxCreate_v2)(void **, unsigned int, int);
typedef int (*fn_cuCtxDestroy_v2)(void *);
typedef int (*fn_cuCtxSetCurrent)(void *);
typedef int (*fn_cuCtxSynchronize)(void);
typedef int (*fn_cuModuleLoadDataEx)(void **, const void *, unsigned int,
                                      void *, void *);
typedef int (*fn_cuModuleUnload)(void *);
typedef int (*fn_cuModuleGetFunction)(void **, void *, const char *);
typedef int (*fn_cuMemAlloc_v2)(void **, size_t);
typedef int (*fn_cuMemFree_v2)(void *);
typedef int (*fn_cuMemcpyHtoD_v2)(void *, const void *, size_t);
typedef int (*fn_cuMemcpyDtoH_v2)(void *, const void *, size_t);
typedef int (*fn_cuMemcpyHtoDAsync_v2)(void *, const void *, size_t, void *);
typedef int (*fn_cuMemcpyDtoHAsync_v2)(void *, const void *, size_t, void *);
typedef int (*fn_cuMemcpyDtoDAsync_v2)(void *, const void *, size_t, void *);
typedef int (*fn_cuMemHostAlloc)(void **, size_t, unsigned int);
typedef int (*fn_cuMemFreeHost)(void *);
typedef int (*fn_cuMemsetD8_v2)(void *, size_t, unsigned char);
typedef int (*fn_cuLaunchKernel)(void *, unsigned int, unsigned int,
                                  unsigned int, unsigned int, unsigned int,
                                  unsigned int, unsigned int, void *,
                                  void **, void **);
typedef int (*fn_cuStreamCreate)(void **, unsigned int);
typedef int (*fn_cuStreamDestroy_v2)(void *);
typedef int (*fn_cuStreamSynchronize)(void *);
typedef int (*fn_cuEventCreate)(void **, unsigned int);
typedef int (*fn_cuEventDestroy_v2)(void *);
typedef int (*fn_cuEventRecord)(void *, void *);
typedef int (*fn_cuEventSynchronize)(void *);
typedef int (*fn_cuEventElapsedTime)(float *, void *, void *);
typedef int (*fn_cuGetErrorString)(int, const char **);
typedef int (*fn_cuGetErrorName)(int, const char **);

static HMODULE g_cu = NULL;
static fn_cuInit p_cuInit;
static fn_cuDeviceGetCount p_cuDeviceGetCount;
static fn_cuDeviceGet p_cuDeviceGet;
static fn_cuDeviceComputeCapability p_cuDeviceComputeCapability;
static fn_cuCtxCreate_v2 p_cuCtxCreate_v2;
static fn_cuCtxDestroy_v2 p_cuCtxDestroy_v2;
static fn_cuCtxSetCurrent p_cuCtxSetCurrent;
static fn_cuCtxSynchronize p_cuCtxSynchronize;
static fn_cuModuleLoadDataEx p_cuModuleLoadDataEx;
static fn_cuModuleUnload p_cuModuleUnload;
static fn_cuModuleGetFunction p_cuModuleGetFunction;
static fn_cuMemAlloc_v2 p_cuMemAlloc_v2;
static fn_cuMemFree_v2 p_cuMemFree_v2;
static fn_cuMemcpyHtoD_v2 p_cuMemcpyHtoD_v2;
static fn_cuMemcpyHtoDAsync_v2 p_cuMemcpyHtoDAsync_v2;
static fn_cuMemcpyDtoHAsync_v2 p_cuMemcpyDtoHAsync_v2;
static fn_cuMemcpyDtoDAsync_v2 p_cuMemcpyDtoDAsync_v2;
static fn_cuMemHostAlloc p_cuMemHostAlloc;
static fn_cuMemFreeHost p_cuMemFreeHost;
static fn_cuMemcpyDtoH_v2 p_cuMemcpyDtoH_v2;
static fn_cuMemsetD8_v2 p_cuMemsetD8_v2;
static fn_cuLaunchKernel p_cuLaunchKernel;
static fn_cuStreamCreate p_cuStreamCreate;
static fn_cuStreamDestroy_v2 p_cuStreamDestroy_v2;
static fn_cuStreamSynchronize p_cuStreamSynchronize;
static fn_cuEventCreate p_cuEventCreate;
static fn_cuEventDestroy_v2 p_cuEventDestroy_v2;
static fn_cuEventRecord p_cuEventRecord;
static fn_cuEventSynchronize p_cuEventSynchronize;
static fn_cuEventElapsedTime p_cuEventElapsedTime;
static fn_cuGetErrorString p_cuGetErrorString;
static fn_cuGetErrorName p_cuGetErrorName;

#define LOAD(sym) (*(void **)&p_##sym) = (void *)GetProcAddress(g_cu, #sym)

/* CUjit_option enum values (from cuda.h) — avoidance of a CUDA SDK dependency. */
#define CU_JIT_ERROR_LOG_BUFFER 5
#define CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES 6

/* Returns 0 on success, -1 if nvcuda.dll is absent. */
int moonku_init_driver(void) {
    if (g_cu) return 0;
    /* MOONKUDA_FORCE_SIM=1 forces the CPU backend (no-GPU testing). */
    const char *force = getenv("MOONKUDA_FORCE_SIM");
    if (force && force[0] == '1') return -1;
    g_cu = LoadLibraryA("nvcuda.dll");
    if (!g_cu) return -1;
    LOAD(cuInit);
    LOAD(cuDeviceGetCount);
    LOAD(cuDeviceGet);
    LOAD(cuDeviceComputeCapability);
    LOAD(cuCtxCreate_v2);
    LOAD(cuCtxDestroy_v2);
    LOAD(cuCtxSetCurrent);
    LOAD(cuCtxSynchronize);
    LOAD(cuModuleLoadDataEx);
    LOAD(cuModuleUnload);
    LOAD(cuModuleGetFunction);
    LOAD(cuMemAlloc_v2);
    LOAD(cuMemFree_v2);
    LOAD(cuMemcpyHtoD_v2);
    LOAD(cuMemcpyDtoH_v2);
    LOAD(cuMemcpyHtoDAsync_v2);
    LOAD(cuMemcpyDtoHAsync_v2);
    LOAD(cuMemcpyDtoDAsync_v2);
    LOAD(cuMemHostAlloc);
    LOAD(cuMemFreeHost);
    LOAD(cuMemsetD8_v2);
    LOAD(cuLaunchKernel);
    LOAD(cuStreamCreate);
    LOAD(cuStreamDestroy_v2);
    LOAD(cuStreamSynchronize);
    LOAD(cuEventCreate);
    LOAD(cuEventDestroy_v2);
    LOAD(cuEventRecord);
    LOAD(cuEventSynchronize);
    LOAD(cuEventElapsedTime);
    LOAD(cuGetErrorString);
    LOAD(cuGetErrorName);
    return 0;
}

int moonku_driver_available(void) { return g_cu != NULL; }

/* ---- atomic ABI adapters: opaque handles are uint64_t ---- */

int moonku_cu_init(unsigned int flags) { return p_cuInit(flags); }

int moonku_cu_device_get_count(int *out) { return p_cuDeviceGetCount(out); }

int moonku_cu_device_get(int *out, int ordinal) {
    return p_cuDeviceGet(out, ordinal);
}

int moonku_cu_device_compute_capability(int *major, int *minor, int dev) {
    return p_cuDeviceComputeCapability(major, minor, dev);
}

int moonku_cu_ctx_create(uint64_t *out_ctx, unsigned int flags, int dev) {
    void *ctx = NULL;
    int rc = p_cuCtxCreate_v2(&ctx, flags, dev);
    *out_ctx = (uint64_t)(uintptr_t)ctx;
    return rc;
}

int moonku_cu_ctx_destroy(uint64_t ctx) {
    return p_cuCtxDestroy_v2((void *)(uintptr_t)ctx);
}

int moonku_cu_ctx_set_current(uint64_t ctx) {
    return p_cuCtxSetCurrent((void *)(uintptr_t)ctx);
}

int moonku_cu_ctx_sync(void) { return p_cuCtxSynchronize(); }

/* MoonBit String is UTF-16 (uint16_t*). Convert to UTF-8 char* for APIs that
 * take C strings. Returns a malloc'd buffer (caller frees), or NULL on error. */
static char *mb_str_utf8(const uint16_t *s, int cch, int *out_bytes) {
    /* cch = number of UTF-16 code units; -1 means NUL-terminated. */
    int need = WideCharToMultiByte(CP_UTF8, 0, (const wchar_t *)s, cch,
                                    NULL, 0, NULL, NULL);
    if (need <= 0) return NULL;
    char *buf = (char *)malloc((size_t)need + 1);
    if (!buf) return NULL;
    WideCharToMultiByte(CP_UTF8, 0, (const wchar_t *)s, cch,
                         buf, need, NULL, NULL);
    buf[need] = '\0';
    if (out_bytes) *out_bytes = need;
    return buf;
}

/* Load PTX source directly via JIT. ptx_src is a MoonBit UTF-16 String;
 * ptx_len is its code-unit length. Convert to UTF-8 before handing to driver. */
int moonku_cu_module_load_ptx(uint64_t *out_mod, const uint16_t *ptx_src,
                               int ptx_len) {
    *out_mod = 0;
    if (ptx_len <= 0 || ptx_len >= (1 << 20)) return -999; /* bad len */
    int bytes = 0;
    char *buf = mb_str_utf8(ptx_src, ptx_len, &bytes);
    if (!buf) return -998; /* OOM / conversion failure */
    void *mod = NULL;
    /* Capture ptxas JIT log on failure (atomic error decoding, no policy). */
    char jitlog[8192];
    memset(jitlog, 0, sizeof(jitlog));
    unsigned int opts[2];
    void *optvals[2];
    opts[0] = CU_JIT_ERROR_LOG_BUFFER;      /* enum value 5 */
    optvals[0] = jitlog;
    opts[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES; /* enum value 6 */
    optvals[1] = (void *)(size_t)sizeof(jitlog);
    int rc = p_cuModuleLoadDataEx(&mod, buf, 2, opts, optvals);
    if (rc != 0 && jitlog[0]) {
        fprintf(stderr, "[moonkuda JIT] %s\n", jitlog);
    }
    free(buf);
    *out_mod = (uint64_t)(uintptr_t)mod;
    return rc;
}

int moonku_cu_module_unload(uint64_t mod) {
    return p_cuModuleUnload((void *)(uintptr_t)mod);
}

int moonku_cu_module_get_function(uint64_t *out_fn, uint64_t mod,
                                   const uint16_t *name) {
    *out_fn = 0;
    char *name_utf8 = mb_str_utf8(name, -1, NULL);
    if (!name_utf8) return -998;
    void *fn = NULL;
    int rc = p_cuModuleGetFunction(&fn, (void *)(uintptr_t)mod, name_utf8);
    free(name_utf8);
    *out_fn = (uint64_t)(uintptr_t)fn;
    return rc;
}

int moonku_cu_mem_alloc(uint64_t *out_ptr, size_t bytes) {
    void *p = NULL;
    int rc = p_cuMemAlloc_v2(&p, bytes);
    *out_ptr = (uint64_t)(uintptr_t)p;
    return rc;
}

int moonku_cu_mem_free(uint64_t ptr) {
    return p_cuMemFree_v2((void *)(uintptr_t)ptr);
}

int moonku_cu_memcpy_h2d(uint64_t dst, const void *src, size_t bytes) {
    return p_cuMemcpyHtoD_v2((void *)(uintptr_t)dst, src, bytes);
}

int moonku_cu_memcpy_d2h(void *dst, uint64_t src, size_t bytes) {
    return p_cuMemcpyDtoH_v2(dst, (void *)(uintptr_t)src, bytes);
}

/* Byte-level D2H: the staging payload is raw quantized weight bytes, so the
 * read-back must not reinterpret them as F32. */
int moonku_cu_memcpy_d2h_bytes(uint8_t *dst, uint64_t src, size_t bytes) {
    return p_cuMemcpyDtoH_v2(dst, (void *)(uintptr_t)src, bytes);
}

/* Stream-ordered copies: enqueued on stream, complete asynchronously.
 * Pair with event_record + event_synchronize on the same stream. */
int moonku_cu_memcpy_h2d_async(uint64_t dst, const void *src, size_t bytes,
                                uint64_t stream) {
    if (!p_cuMemcpyHtoDAsync_v2) return -996;
    return p_cuMemcpyHtoDAsync_v2((void *)(uintptr_t)dst, src, bytes,
                                  (void *)(uintptr_t)stream);
}

int moonku_cu_memcpy_d2h_async(void *dst, uint64_t src, size_t bytes,
                                uint64_t stream) {
    if (!p_cuMemcpyDtoHAsync_v2) return -996;
    return p_cuMemcpyDtoHAsync_v2(dst, (void *)(uintptr_t)src, bytes,
                                  (void *)(uintptr_t)stream);
}

/* Device-to-device copy. Two uses: measuring the device memory bus (the W
 * bandwidth the residency budget is sized against), and re-laying out
 * resident weights on device without a host round-trip. */
int moonku_cu_memcpy_d2d_async(uint64_t dst, uint64_t src, size_t bytes,
                                uint64_t stream) {
    if (!p_cuMemcpyDtoDAsync_v2) return -996;
    return p_cuMemcpyDtoDAsync_v2((void *)(uintptr_t)dst,
                                  (void *)(uintptr_t)src, bytes,
                                  (void *)(uintptr_t)stream);
}

/* Page-locked host memory. Flags: CU_MEMHOSTALLOC_PORTABLE = 0x01,
 * CU_MEMHOSTALLOC_DEVICEMAP = 0x02. Pinned memory lets the H2D copy DMA
 * at full PCIe rate instead of going through a pageable staging copy. */
int moonku_cu_host_alloc(uint64_t *out, size_t bytes, unsigned int flags) {
    if (!p_cuMemHostAlloc) return -996;
    void *hp = NULL;
    int rc = p_cuMemHostAlloc(&hp, bytes, flags);
    if (rc != 0) return rc;
    *out = (uint64_t)(uintptr_t)hp;
    return rc;
}

int moonku_cu_host_free(uint64_t ptr) {
    if (!p_cuMemFreeHost) return -996;
    return p_cuMemFreeHost((void *)(uintptr_t)ptr);
}

/* Byte-oriented pinned staging: the weight payload is raw quantized GGUF
 * bytes, not F32, so the staging buffer is addressed as bytes. */
int moonku_cu_host_write(uint64_t host_ptr, const uint8_t *src, size_t bytes) {
    if (!host_ptr || !src) return -1;
    memcpy((void *)(uintptr_t)host_ptr, src, bytes);
    return 0;
}

/* Async H2D of a byte range out of the pinned staging buffer. */
int moonku_cu_host_h2d_async(uint64_t host_ptr, uint64_t dst, size_t bytes,
                             uint64_t stream) {
    if (!p_cuMemcpyHtoDAsync_v2) return -996;
    return p_cuMemcpyHtoDAsync_v2((void *)(uintptr_t)dst,
                                  (const void *)(uintptr_t)host_ptr, bytes,
                                  (void *)(uintptr_t)stream);
}

int moonku_cu_memset(uint64_t ptr, size_t offset, unsigned char value,
                      size_t bytes) {
    void *p = (void *)((uintptr_t)ptr + offset);
    /* cuMemsetD8 signature is (dst, value, count). The previous call passed
     * (p, bytes, value): value landed in the COUNT slot, so with the usual
     * value=0 callers every memset wrote zero bytes and returned success —
     * a silent no-op (L22 audit). Order corrected. */
    return p_cuMemsetD8_v2(p, (unsigned char)value, bytes);
}

/* ---- L25-Y: background expert-slice reader (hub rule: bytes live on the
 * C side, MoonBit posts descriptors, the GPU gets the data). Two worker
 * threads fill pre-pinned slots from the GGUF file. No CUDA call happens
 * in these threads: slots are ordinary pinned host memory and the H2D is
 * enqueued by the main thread after the slot reaches filled state. ----- */
#define MKR_MAXSLOT 64
#define MKR_NJOBS 256
#define MKR_MAXREADERS 4

typedef struct { volatile LONG state; int64_t off; int len; } mkr_slot_t;
typedef struct { volatile LONG valid; int slot; int64_t off; int len; } mkr_job_t;
typedef struct {
    volatile LONG quit;
    HANDLE th[2];
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
    int64_t head, tail;
    mkr_job_t jobs[MKR_NJOBS];
    int nslots;
    int slot_bytes;
    char path[32768];
    void *buf[MKR_MAXSLOT];
    mkr_slot_t meta[MKR_MAXSLOT];
} mkr_reader_t;
static mkr_reader_t *g_mkr[MKR_MAXREADERS];

static DWORD WINAPI mkr_worker(LPVOID arg) {
    mkr_reader_t *r = (mkr_reader_t *)arg;
    HANDLE f = CreateFileA(r->path, GENERIC_READ, FILE_SHARE_READ, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    for (;;) {
        mkr_job_t job;
        int found = 0;
        EnterCriticalSection(&r->cs);
        for (;;) {
            if (r->quit) { LeaveCriticalSection(&r->cs); goto done; }
            while (r->head < r->tail) {
                mkr_job_t *j = &r->jobs[r->head % MKR_NJOBS];
                if (j->valid) { job = *j; j->valid = 0; r->head++; found = 1; break; }
                r->head++;
            }
            if (found) break;
            LeaveCriticalSection(&r->cs);
            SleepConditionVariableCS(&r->cv, &r->cs, 20);
            EnterCriticalSection(&r->cs);
        }
        LeaveCriticalSection(&r->cs);
        r->meta[job.slot].state = 1;
        if (f == INVALID_HANDLE_VALUE) {
            r->meta[job.slot].state = -1;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = job.off;
            DWORD got = 0;
            int ok = SetFilePointerEx(f, li, NULL, FILE_BEGIN)
                     && ReadFile(f, r->buf[job.slot], (DWORD)job.len, &got, NULL)
                     && (int)got == job.len;
            r->meta[job.slot].state = ok ? 2 : -1;
        }
    }
done:
    if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
    return 0;
}

int64_t moonku_reader_init(const uint8_t *path, int path_len, int nslots,
                           int slot_bytes, uint64_t *ptrs_out) {
    if (!path || path_len <= 0 || path_len >= 32768) return -1;
    if (nslots <= 0 || nslots > MKR_MAXSLOT || slot_bytes <= 0) return -1;
    if (!p_cuMemHostAlloc) return -996;
    int rid = -1;
    for (int i = 0; i < MKR_MAXREADERS; i++)
        if (!g_mkr[i]) { g_mkr[i] = (mkr_reader_t *)1; rid = i; break; }
    if (rid < 0) return -2;
    mkr_reader_t *r = (mkr_reader_t *)calloc(1, sizeof(*r));
    if (!r) { g_mkr[rid] = NULL; return -2; }
    memcpy(r->path, path, (size_t)path_len);
    r->path[path_len] = 0;
    r->nslots = nslots;
    r->slot_bytes = slot_bytes;
    InitializeCriticalSection(&r->cs);
    InitializeConditionVariable(&r->cv);
    for (int i = 0; i < nslots; i++) {
        void *hp = NULL;
        if (p_cuMemHostAlloc(&hp, (size_t)slot_bytes, 0x01) != 0 || !hp) {
            while (i > 0) { i--; p_cuMemFreeHost(r->buf[i]); }
            DeleteCriticalSection(&r->cs);
            free(r); g_mkr[rid] = NULL;
            return -3;
        }
        r->buf[i] = hp;
        ptrs_out[i] = (uint64_t)(uintptr_t)hp;
    }
    for (int t = 0; t < 2; t++) {
        r->th[t] = CreateThread(NULL, 0, mkr_worker, r, 0, NULL);
        if (!r->th[t]) {
            r->quit = 1;
            for (int s = 0; s < t; s++) WaitForSingleObject(r->th[s], 2000);
            for (int i = 0; i < nslots; i++) p_cuMemFreeHost(r->buf[i]);
            DeleteCriticalSection(&r->cs);
            free(r); g_mkr[rid] = NULL;
            return -4;
        }
    }
    g_mkr[rid] = r;
    return (int64_t)(rid + 1) * 1000;
}

/* claim a free slot (0 none) and queue a read job; off/len published under
 * the lock so a worker can never read a half-written descriptor */
int moonku_reader_post(int64_t h, int64_t off, int len) {
    mkr_reader_t *r = g_mkr[(int)(h / 1000) - 1];
    if (!r || r == (mkr_reader_t *)1 || len <= 0 || len > r->slot_bytes) return -1;
    int chosen = 0;
    EnterCriticalSection(&r->cs);
    for (int i = 0; i < r->nslots; i++) {
        if (r->meta[i].state == 0) {
            chosen = i + 1;
            r->meta[i].off = off;
            r->meta[i].len = len;
            r->meta[i].state = 1;
            mkr_job_t *j = &r->jobs[r->tail % MKR_NJOBS];
            j->slot = i;
            j->off = off;
            j->len = len;
            MemoryBarrier();
            j->valid = 1;
            r->tail++;
            break;
        }
    }
    LeaveCriticalSection(&r->cs);
    if (chosen) WakeConditionVariable(&r->cv);
    return chosen;
}

/* 0 free, 1 pending, 2 filled, -1 error */
int moonku_reader_state(int64_t h, int slot) {
    mkr_reader_t *r = g_mkr[(int)(h / 1000) - 1];
    if (!r || r == (mkr_reader_t *)1 || slot < 0 || slot >= r->nslots) return -1;
    LONG v = r->meta[slot].state;
    MemoryBarrier();
    return (int)v;
}

uint64_t moonku_reader_ptr(int64_t h, int slot) {
    mkr_reader_t *r = g_mkr[(int)(h / 1000) - 1];
    if (!r || r == (mkr_reader_t *)1 || slot < 0 || slot >= r->nslots) return 0;
    return (uint64_t)(uintptr_t)r->buf[slot];
}

/* consumer marks a filled slot as sent once its H2D is enqueued; reclaim
 * turns sent back into free at the next stream sync */
int moonku_reader_sent(int64_t h, int slot) {
    mkr_reader_t *r = g_mkr[(int)(h / 1000) - 1];
    if (!r || r == (mkr_reader_t *)1 || slot < 0 || slot >= r->nslots) return -1;
    if (r->meta[slot].state != 2) return -2;
    r->meta[slot].state = 3;
    return 0;
}

/* after a device sync, slots whose DMA completed become free */
int moonku_reader_reclaim(int64_t h) {
    mkr_reader_t *r = g_mkr[(int)(h / 1000) - 1];
    if (!r || r == (mkr_reader_t *)1) return -1;
    int n = 0;
    /* sent(3): DMA done at this sync. filled(2) but unconsumed this layer:
     * its bytes belong to a stale step and nothing references the slot
     * after the layer's fetches ended - both return to free(0). pending(1)
     * stays: its fread is in flight. */
    for (int i = 0; i < r->nslots; i++) {
        LONG s = r->meta[i].state;
        if (s == 3 || s == 2) { r->meta[i].state = 0; n++; }
    }
    return n;
}

int moonku_reader_free(int64_t h) {
    int idx = (int)(h / 1000) - 1;
    if (idx < 0 || idx >= MKR_MAXREADERS) return -1;
    mkr_reader_t *r = g_mkr[idx];
    if (!r || r == (mkr_reader_t *)1) return -1;
    EnterCriticalSection(&r->cs);
    r->quit = 1;
    WakeAllConditionVariable(&r->cv);
    LeaveCriticalSection(&r->cs);
    for (int t = 0; t < 2; t++) if (r->th[t]) WaitForSingleObject(r->th[t], 3000);
    if (p_cuMemFreeHost) for (int i = 0; i < r->nslots; i++) p_cuMemFreeHost(r->buf[i]);
    DeleteCriticalSection(&r->cs);
    g_mkr[idx] = NULL;
    free(r);
    return 0;
}

/* params points to an array of uint64_t VALUES; build void** of addresses
 * to each value as the CUDA ABI requires. count = number of parameters. */
int moonku_cu_launch(uint64_t fn, unsigned int gx, unsigned int gy,
                      unsigned int gz, unsigned int bx, unsigned int by,
                      unsigned int bz, unsigned int smem, uint64_t stream,
                      const uint64_t *params, int count) {
    void **ptrs = NULL;
    if (count > 0) {
        ptrs = (void **)malloc((size_t)count * sizeof(void *));
        if (!ptrs) return -998;
        for (int i = 0; i < count; i++) ptrs[i] = (void *)&params[i];
    }
    int rc = p_cuLaunchKernel((void *)(uintptr_t)fn, gx, gy, gz, bx, by, bz,
                               smem, (void *)(uintptr_t)stream, ptrs, NULL);
    free(ptrs);
    return rc;
}

int moonku_cu_stream_create(uint64_t *out, unsigned int flags) {
    void *s = NULL;
    int rc = p_cuStreamCreate(&s, flags);
    *out = (uint64_t)(uintptr_t)s;
    return rc;
}

int moonku_cu_stream_destroy(uint64_t s) {
    return p_cuStreamDestroy_v2((void *)(uintptr_t)s);
}

int moonku_cu_stream_sync(uint64_t s) {
    return p_cuStreamSynchronize((void *)(uintptr_t)s);
}

int moonku_cu_event_create(uint64_t *out, unsigned int flags) {
    void *e = NULL;
    int rc = p_cuEventCreate(&e, flags);
    *out = (uint64_t)(uintptr_t)e;
    return rc;
}

int moonku_cu_event_destroy(uint64_t e) {
    return p_cuEventDestroy_v2((void *)(uintptr_t)e);
}

int moonku_cu_event_record(uint64_t e, uint64_t stream) {
    return p_cuEventRecord((void *)(uintptr_t)e, (void *)(uintptr_t)stream);
}

int moonku_cu_event_sync(uint64_t e) {
    return p_cuEventSynchronize((void *)(uintptr_t)e);
}

int moonku_cu_event_elapsed(float *ms, uint64_t e1, uint64_t e2) {
    return p_cuEventElapsedTime(ms, (void *)(uintptr_t)e1,
                                 (void *)(uintptr_t)e2);
}

/* Copy driver's error string into caller buffer; returns length. */
int moonku_cu_error_string(int rc, char *out, int cap) {
    const char *s = NULL;
    if (!p_cuGetErrorString || p_cuGetErrorString(rc, &s) != 0 || !s) {
        if (cap > 0) out[0] = '\0';
        return 0;
    }
    int n = (int)strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(out, s, (size_t)n);
    out[n] = '\0';
    return n;
}

int moonku_cu_error_name(int rc, char *out, int cap) {
    const char *s = NULL;
    if (!p_cuGetErrorName || p_cuGetErrorName(rc, &s) != 0 || !s) {
        if (cap > 0) out[0] = '\0';
        return 0;
    }
    int n = (int)strlen(s);
    if (n >= cap) n = cap - 1;
    memcpy(out, s, (size_t)n);
    out[n] = '\0';
    return n;
}

/* ---- atomic file I/O for weight snapshots ----
 * This is a single read syscall adapter: open(path,'rb') -> fread(out).
 * No parsing, no validation, no policy — all snapshot decoding lives in
 * MoonBit (weights.mbt). Returns bytes read, or negative errno-like code:
 *   -1 = bad args, -2 = open failed, -3 = read short / error.
 * path is UTF-8 bytes (MoonBit String is UTF-16, caller converts). */
int moonku_read_file(const uint8_t *path, int path_len,
                     uint8_t *out, int cap) {
    if (!path || path_len <= 0 || path_len >= 32768 || !out || cap <= 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    size_t got = fread(out, 1, (size_t)cap, f);
    int err = ferror(f);
    fclose(f);
    if (err) return -3;
    return (int)got;
}

/* Atomic file-size query. Returns byte count, or negative errno-like code:
 *   -1 = bad args, -2 = open/seek failed. */
int64_t moonku_file_size(const uint8_t *path, int path_len) {
    if (!path || path_len <= 0 || path_len >= 32768) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    if (_fseeki64(f, 0, SEEK_END) != 0) { fclose(f); return -2; }
    int64_t n = _ftelli64(f);
    fclose(f);
    if (n < 0) return -2;
    return (int64_t)n;
}

/* Atomic file modification time (Unix epoch seconds).
 * Returns -1 on bad args, -2 when the file cannot be stat-ed. */
int64_t moonku_file_mtime(const uint8_t *path, int path_len) {
    if (!path || path_len <= 0 || path_len >= 32768) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    WIN32_FILE_ATTRIBUTE_DATA fd;
    BOOL ok = GetFileAttributesExA(p, GetFileExInfoStandard, &fd);
    free(p);
    if (!ok) return -2;
    ULARGE_INTEGER ull;
    ull.LowPart = fd.ftLastWriteTime.dwLowDateTime;
    ull.HighPart = fd.ftLastWriteTime.dwHighDateTime;
    /* FILETIME counts 100ns ticks since 1601-01-01. */
    return (int64_t)ull.QuadPart / 10000000LL - 11644473600LL;
}

/* Enumerate fixed and removable drive roots into out as "C:\;D:\".
 * Returns byte count written, or negative on failure. */
int moonku_list_drives(uint8_t *out, int cap) {
    if (!out || cap <= 0) return -1;
    char buf[1024];
    DWORD n = GetLogicalDriveStringsA(sizeof(buf) - 1, buf);
    if (n == 0 || n >= sizeof(buf)) return -2;
    int used = 0;
    char *p = buf;
    while (*p) {
        UINT type = GetDriveTypeA(p);
        if (type == DRIVE_FIXED || type == DRIVE_REMOVABLE) {
            int len = (int)strlen(p);
            if (used + len + 1 > cap) break;
            memcpy(out + used, p, (size_t)len);
            used += len;
            out[used++] = ';';
        }
        p += strlen(p) + 1;
    }
    if (used > 0) used -= 1;
    out[used] = '\0';
    return used;
}

/* ---- atomic directory enumeration ----
 * No filtering, no recursion, no policy — MoonBit decides what to keep.
 * Returns -1 on bad args, -2 when the directory cannot be opened. */
typedef struct {
    HANDLE h;
    WIN32_FIND_DATAA entry;
    int first;
} moonku_dir_t;

int moonku_dir_open(uint64_t *out, const uint8_t *path, int path_len) {
    if (!out || !path || path_len <= 0 || path_len >= 32768) return -1;
    char *pattern = (char *)malloc((size_t)path_len + 4);
    if (!pattern) return -1;
    memcpy(pattern, path, (size_t)path_len);
    memcpy(pattern + path_len, "\\*", 2);
    pattern[path_len + 2] = '\0';
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern, &fd);
    free(pattern);
    if (h == INVALID_HANDLE_VALUE) return -2;
    moonku_dir_t *d = (moonku_dir_t *)malloc(sizeof(moonku_dir_t));
    if (!d) { FindClose(h); return -2; }
    d->h = h;
    d->entry = fd;
    d->first = 1;
    *out = (uint64_t)(uintptr_t)d;
    return 0;
}

/* Returns name byte length (>0), 0 at end of directory, or negative error.
 * is_dir receives 1 for directories and 0 for files. */
int moonku_dir_next(uint64_t dir, uint8_t *name, int cap, int *is_dir) {
    moonku_dir_t *d = (moonku_dir_t *)(uintptr_t)dir;
    if (!d || !name || cap <= 0 || !is_dir) return -1;
    if (!d->first && !FindNextFileA(d->h, &d->entry)) return 0;
    d->first = 0;
    const char *n = d->entry.cFileName;
    int len = (int)strlen(n);
    if (len >= cap) len = cap - 1;
    memcpy(name, n, (size_t)len);
    name[len] = '\0';
    *is_dir = (d->entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ? 1 : 0;
    return len;
}

int moonku_dir_close(uint64_t dir) {
    moonku_dir_t *d = (moonku_dir_t *)(uintptr_t)dir;
    if (!d) return -1;
    FindClose(d->h);
    free(d);
    return 0;
}

/* ---- atomic loopback socket ABI ----
 * Binds 127.0.0.1 only. No HTTP parsing here: MoonBit owns all protocol logic.
 * Handles are SOCKET values cast to uint64, never dereferenced in MoonBit. */
#pragma comment(lib, "ws2_32.lib")

static int g_wsa_ready = 0;
static int wsa_init(void) {
    if (g_wsa_ready) return 0;
    WSADATA data;
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) return -1;
    g_wsa_ready = 1;
    return 0;
}

int moonku_sock_listen(uint64_t *out, int port, int backlog) {
    if (!out || port <= 0 || port > 65535) return -1;
    if (wsa_init() != 0) return -2;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return -3;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons((unsigned short)port);
    if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        closesocket(s); return -4;
    }
    if (listen(s, backlog > 0 ? backlog : 8) != 0) {
        closesocket(s); return -5;
    }
    *out = (uint64_t)s;
    return 0;
}

/* Bind to a caller-supplied IPv4 address. "*" or "0.0.0.0" binds all
   interfaces; "127.0.0.1" keeps the original loopback-only behaviour. */
int moonku_sock_listen_at(uint64_t *out, const uint8_t *host, int host_len,
                          int port, int backlog) {
    if (!out || !host || host_len < 0 || port <= 0 || port > 65535) return -1;
    if (wsa_init() != 0) return -2;
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return -3;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)port);
    if (host_len == 1 && host[0] == '*') {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else {
        char hbuf[64];
        int n = host_len < 63 ? host_len : 63;
        for (int i = 0; i < n; ++i) hbuf[i] = (char)host[i];
        hbuf[n] = '\0';
        addr.sin_addr.s_addr = inet_addr(hbuf);
        if (addr.sin_addr.s_addr == INADDR_NONE) {
            closesocket(s); return -6;
        }
    }
    if (bind(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        closesocket(s); return -4;
    }
    if (listen(s, backlog > 0 ? backlog : 8) != 0) {
        closesocket(s); return -5;
    }
    *out = (uint64_t)s;
    return 0;
}

/* Returns 0 on success, negative on error (timeout is treated as error). */
int moonku_sock_accept(uint64_t listener, uint64_t *out) {
    if (!out) return -1;
    SOCKET s = (SOCKET)(uintptr_t)listener;
    SOCKET client = accept(s, NULL, NULL);
    if (client == INVALID_SOCKET) return -2;
    *out = (uint64_t)client;
    return 0;
}

/* Accept with a bounded wait so the MoonBit loop can check idle state.
   Returns -3 on timeout, -2 on select error, -4 on accept error. */
int moonku_sock_accept_timeout(uint64_t listener, uint64_t *out, int timeout_ms) {
    if (!out || timeout_ms < 0) return -1;
    SOCKET s = (SOCKET)(uintptr_t)listener;
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    struct timeval tv;
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int r = select(0, &fds, NULL, NULL, &tv);
    if (r == 0) return -3;
    if (r < 0) return -2;
    SOCKET client = accept(s, NULL, NULL);
    if (client == INVALID_SOCKET) return -4;
    *out = (uint64_t)client;
    return 0;
}

/* Returns bytes received (>0), 0 on orderly close, negative on error. */
int moonku_sock_recv(uint64_t sock, uint8_t *buf, int cap) {
    if (!buf || cap <= 0) return -1;
    SOCKET s = (SOCKET)(uintptr_t)sock;
    int n = recv(s, (char *)buf, cap, 0);
    if (n == 0) return 0;
    if (n == SOCKET_ERROR) return -2;
    return n;
}

/* Returns bytes sent, negative on error. */
int moonku_sock_send(uint64_t sock, const uint8_t *buf, int len) {
    if (!buf || len < 0) return -1;
    SOCKET s = (SOCKET)(uintptr_t)sock;
    int n = send(s, (const char *)buf, len, 0);
    if (n == SOCKET_ERROR) return -2;
    return n;
}

int moonku_sock_close(uint64_t sock) {
    SOCKET s = (SOCKET)(uintptr_t)sock;
    if (s == 0 || s == INVALID_SOCKET) return -1;
    return closesocket(s) == 0 ? 0 : -2;
}

/* ---- atomic file write (truncate + full write) ----
 * Returns bytes written, or negative: -1 bad args, -2 open failed, -3 write short. */
int moonku_write_file(const uint8_t *path, int path_len,
                      const uint8_t *data, int len) {
    if (!path || path_len <= 0 || path_len >= 32768 || !data || len < 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "wb");
    free(p);
    if (!f) return -2;
    size_t wrote = fwrite(data, 1, (size_t)len, f);
    int err = ferror(f);
    fclose(f);
    if (err || wrote != (size_t)len) return -3;
    return (int)wrote;
}

/* ---- offset file read for >2GB snapshots ----
 * Reads `len` bytes at `offset` into out. Avoids int overflow in the legacy
 * moonku_read_file (which takes int cap). Returns bytes read or negative. */
int moonku_read_file_at(const uint8_t *path, int path_len, int64_t offset,
                        uint8_t *out, int len) {
    if (!path || path_len <= 0 || path_len >= 32768 || !out || len <= 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    if (_fseeki64(f, offset, SEEK_SET) != 0) { fclose(f); return -3; }
    size_t got = fread(out, 1, (size_t)len, f);
    int err = ferror(f);
    fclose(f);
    if (err) return -4;
    return (int)got;
}

/* ---- read f32 tensor payload at a 64-bit file offset ----
 * Reads n little-endian f32 values directly into a caller buffer.
 * Returns n on success, negative on error. */
int moonku_read_f32_at(const uint8_t *path, int path_len, int64_t offset,
                       float *out, int n) {
    if (!path || path_len <= 0 || path_len >= 32768 || !out || n <= 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    if (_fseeki64(f, offset, SEEK_SET) != 0) { fclose(f); return -3; }
    /* Read in 1M-float chunks: CRT fread with huge nmemb can misbehave. */
    const int step = 1 << 20;
    int done = 0;
    while (done < n) {
        int take = (n - done < step) ? (n - done) : step;
        size_t got = fread(out + done, sizeof(float), (size_t)take, f);
        if ((int)got != take) { fclose(f); return -4; }
        done += take;
    }
    fclose(f);
    return done;
}

/* ---- strided embedding access (avoids >1GB MoonBit arrays) ----
 * Embedding is [dim, vocab] f32 column-major: token t vector is
 * emb[i*vocab + t]. These atoms read one token or compute a dot product
 * without materializing the full table in MoonBit. */
int moonku_emb_token(const uint8_t *path, int path_len, int64_t data_off,
                     int vocab, int token, float *out, int dim) {
    if (!path || path_len <= 0 || !out || dim <= 0 || vocab <= 0 || token < 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    // GGML layout for [dim, vocab]: element(d, v) = w[d + v*dim]. The token
    // row is contiguous, so the row start is token*dim (not i*vocab+token).
    const int64_t row_off = (int64_t)token * (int64_t)dim;
    for (int i = 0; i < dim; i++) {
        int64_t idx = row_off + i;
        if (_fseeki64(f, data_off + idx * 4, SEEK_SET) != 0) { fclose(f); return -3; }
        float v = 0.0f;
        if (fread(&v, sizeof(float), 1, f) != 1) { fclose(f); return -4; }
        out[i] = v;
    }
    fclose(f);
    return dim;
}

int moonku_emb_dot(const uint8_t *path, int path_len, int64_t data_off,
                   int vocab, const float *hidden, int dim,
                   int v_start, int v_end, float *out) {
    if (!path || path_len <= 0 || !hidden || !out || dim <= 0 || v_end <= v_start) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    float *buf = (float *)malloc((size_t)dim * sizeof(float));
    if (!buf) { fclose(f); return -1; }
    for (int v = v_start; v < v_end; v++) {
        // GGML layout: vocab row v starts at element v*dim, contiguous.
        if (_fseeki64(f, data_off + (int64_t)v * (int64_t)dim * 4, SEEK_SET) != 0) { free(buf); fclose(f); return -3; }
        if (fread(buf, sizeof(float), (size_t)dim, f) != (size_t)dim) { free(buf); fclose(f); return -4; }
        double acc = 0.0;
        for (int i = 0; i < dim; i++) acc += (double)hidden[i] * buf[i];
        out[v - v_start] = (float)acc;
    }
    free(buf);
    fclose(f);
    return v_end - v_start;
}

/* ---- GGUF direct dequantization (on-demand, no FP32 snapshot needed) ---- */

static float ku_fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16;
    int e = (h >> 10) & 0x1F;
    uint32_t m = (uint32_t)(h & 0x03FF);
    if (e == 0) {
        if (m == 0) return s ? -0.0f : 0.0f;
        float f = m;
        f /= 1024.0f;
        f /= 16384.0f;
        return s ? -f : f;
    }
    if (e == 31) {
        uint32_t bits = s | 0x7F800000u | (m << 13);
        float out;
        memcpy(&out, &bits, sizeof(out));
        return out;
    }
    e -= 15;
    uint32_t bits = s | ((uint32_t)(e + 127) << 23) | (m << 13);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

/* GGML Q4_0: 32 values per 18 bytes, fp16 scale + signed nibbles. */
static int ku_dequant_q4_0(const uint8_t *raw, float *out, int n) {
    if (n % 32 != 0) return -1;
    const uint16_t *d16 = (const uint16_t *)raw;
    float d = ku_fp16_to_fp32(d16[0]);
    const uint8_t *qs = raw + 2;
    for (int j = 0; j < 32; j++) {
        uint8_t q = qs[j >> 1];
        int v = (j & 1) ? (q >> 4) : (q & 0x0F);
        out[j] = (float)(v - 8) * d;
    }
    return 32;
}

/* GGML Q6_K: 256 values per 210 bytes.
 * Layout: ql[128] (low 4 bits), qh[64] (high 2 bits), scales[16] int8,
 *         d fp16 super-block scale. Exact copy of ggml dequantize_row_q6_K. */
static int ku_dequant_q6_k(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    const uint8_t  *ql = raw;          /* 128 bytes */
    const uint8_t  *qh = raw + 128;    /* 64 bytes */
    const int8_t   *sc = (const int8_t *)(raw + 192); /* 16 bytes */
    float d = ku_fp16_to_fp32(((const uint16_t *)(raw + 208))[0]);
    /* one 256-block: two 128-sub-blocks */
    for (int sub = 0; sub < 2; sub++) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql[l +  0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql[l + 32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            int o = sub * 128;
            out[o + l +  0] = d * sc[is + 0] * q1;
            out[o + l + 32] = d * sc[is + 2] * q2;
            out[o + l + 64] = d * sc[is + 4] * q3;
            out[o + l + 96] = d * sc[is + 6] * q4;
        }
        ql += 64; qh += 32; sc += 8;
    }
    return 256;
}

/* GGML BF16: 2 bytes per value; upper 16 bits of IEEE-754 float32. */
static int ku_dequant_bf16(const uint8_t *raw, float *out, int n) {
    const uint16_t *b = (const uint16_t *)raw;
    for (int i = 0; i < n; i++) {
        uint32_t bits = (uint32_t)b[i] << 16;
        memcpy(&out[i], &bits, sizeof(float));
    }
    return n;
}

/* GGML Q8_0: 32 values per 34 bytes, fp16 scale + int8 quants. */
static int ku_dequant_q8_0(const uint8_t *raw, float *out, int n) {
    if (n % 32 != 0) return -1;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    const int8_t *qs = (const int8_t *)(raw + 2);
    for (int j = 0; j < 32; j++) out[j] = (float)qs[j] * d;
    return 32;
}

/* GGML Q4_K: 256 values per 144 bytes.
 * Layout: d(fp16) dmin(fp16) scales[12] qs[128]. Each 64-value group uses 2
 * 6-bit (scale,min) pairs from scales, per ggml get_scale_min_k4. */
static void ku_get_scale_min_k4(int j, const uint8_t *q, int *d, int *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4);
           *m = (q[j+4] >> 4) | ((q[j]   >> 6) << 4); }
}
static int ku_dequant_q4_k(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    float dm = ku_fp16_to_fp32(((const uint16_t *)(raw + 2))[0]);
    const uint8_t *sc = raw + 4;
    const uint8_t *q = raw + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        int s1,m1,s2,m2;
        ku_get_scale_min_k4(is + 0, sc, &s1, &m1);
        ku_get_scale_min_k4(is + 1, sc, &s2, &m2);
        float d1 = d * (float)s1, m1f = dm * (float)m1;
        float d2 = d * (float)s2, m2f = dm * (float)m2;
        for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (float)(q[l] & 0xF) - m1f;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (float)(q[l] >> 4)  - m2f;
        q += 32; is += 2;
    }
    return 256;
}

/* IQ1_S grid lookup table (2048 grids x 8 values, from ggml-common.h). */
static const int8_t ku_iq1s_grid[2048*8] = {
  -1,-1,-1,-1,-1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,-1,
  0,0,-1,-1,-1,-1,-1,-1,-1,1,-1,-1,-1,-1,-1,-1,
  1,1,-1,-1,-1,-1,-1,-1,0,-1,0,-1,-1,-1,-1,-1,
  0,0,0,-1,-1,-1,-1,-1,-1,-1,1,-1,-1,-1,-1,-1,
  1,-1,1,-1,-1,-1,-1,-1,-1,1,1,-1,-1,-1,-1,-1,
  1,1,1,-1,-1,-1,-1,-1,0,0,-1,0,-1,-1,-1,-1,
  0,-1,0,0,-1,-1,-1,-1,-1,0,0,0,-1,-1,-1,-1,
  1,0,0,0,-1,-1,-1,-1,0,0,1,0,-1,-1,-1,-1,
  -1,-1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,-1,-1,-1,
  -1,1,-1,1,-1,-1,-1,-1,1,1,-1,1,-1,-1,-1,-1,
  0,0,0,1,-1,-1,-1,-1,-1,-1,1,1,-1,-1,-1,-1,
  1,-1,1,1,-1,-1,-1,-1,-1,1,1,1,-1,-1,-1,-1,
  1,1,1,1,-1,-1,-1,-1,-1,0,-1,-1,0,-1,-1,-1,
  0,0,-1,-1,0,-1,-1,-1,0,-1,0,-1,0,-1,-1,-1,
  -1,0,0,-1,0,-1,-1,-1,1,0,0,-1,0,-1,-1,-1,
  0,1,0,-1,0,-1,-1,-1,1,1,0,-1,0,-1,-1,-1,
  0,0,1,-1,0,-1,-1,-1,0,-1,-1,0,0,-1,-1,-1,
  1,0,-1,0,0,-1,-1,-1,0,1,-1,0,0,-1,-1,-1,
  1,-1,0,0,0,-1,-1,-1,0,0,0,0,0,-1,-1,-1,
  1,1,0,0,0,-1,-1,-1,0,-1,1,0,0,-1,-1,-1,
  -1,0,1,0,0,-1,-1,-1,1,0,1,0,0,-1,-1,-1,
  -1,1,1,0,0,-1,-1,-1,0,0,-1,1,0,-1,-1,-1,
  0,-1,0,1,0,-1,-1,-1,-1,0,0,1,0,-1,-1,-1,
  1,0,0,1,0,-1,-1,-1,0,0,1,1,0,-1,-1,-1,
  -1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,
  -1,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,
  0,0,0,-1,1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,-1,
  1,-1,1,-1,1,-1,-1,-1,-1,1,1,-1,1,-1,-1,-1,
  1,1,1,-1,1,-1,-1,-1,0,0,-1,0,1,-1,-1,-1,
  0,-1,0,0,1,-1,-1,-1,0,1,0,0,1,-1,-1,-1,
  -1,0,1,0,1,-1,-1,-1,0,1,1,0,1,-1,-1,-1,
  -1,-1,-1,1,1,-1,-1,-1,1,-1,-1,1,1,-1,-1,-1,
  -1,1,-1,1,1,-1,-1,-1,1,1,-1,1,1,-1,-1,-1,
  0,-1,0,1,1,-1,-1,-1,0,0,0,1,1,-1,-1,-1,
  0,1,0,1,1,-1,-1,-1,-1,-1,1,1,1,-1,-1,-1,
  1,-1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,
  1,1,1,1,1,-1,-1,-1,0,-1,0,-1,-1,0,-1,-1,
  -1,0,0,-1,-1,0,-1,-1,1,0,0,-1,-1,0,-1,-1,
  0,0,1,-1,-1,0,-1,-1,0,-1,-1,0,-1,0,-1,-1,
  0,1,-1,0,-1,0,-1,-1,0,0,0,0,-1,0,-1,-1,
  1,1,0,0,-1,0,-1,-1,-1,0,1,0,-1,0,-1,-1,
  0,0,1,0,-1,0,-1,-1,0,-1,0,1,-1,0,-1,-1,
  0,1,0,1,-1,0,-1,-1,0,0,1,1,-1,0,-1,-1,
  0,-1,-1,-1,0,0,-1,-1,-1,0,-1,-1,0,0,-1,-1,
  0,0,-1,-1,0,0,-1,-1,1,0,-1,-1,0,0,-1,-1,
  0,0,0,-1,0,0,-1,-1,-1,1,0,-1,0,0,-1,-1,
  1,1,0,-1,0,0,-1,-1,0,1,1,-1,0,0,-1,-1,
  -1,-1,-1,0,0,0,-1,-1,0,0,-1,0,0,0,-1,-1,
  1,1,-1,0,0,0,-1,-1,-1,-1,0,0,0,0,-1,-1,
  0,-1,0,0,0,0,-1,-1,-1,0,0,0,0,0,-1,-1,
  0,0,0,0,0,0,-1,-1,1,0,0,0,0,0,-1,-1,
  0,1,0,0,0,0,-1,-1,-1,-1,1,0,0,0,-1,-1,
  1,-1,1,0,0,0,-1,-1,0,0,1,0,0,0,-1,-1,
  -1,1,1,0,0,0,-1,-1,1,1,1,0,0,0,-1,-1,
  0,-1,-1,1,0,0,-1,-1,0,-1,0,1,0,0,-1,-1,
  0,0,0,1,0,0,-1,-1,-1,1,0,1,0,0,-1,-1,
  1,1,0,1,0,0,-1,-1,0,-1,1,1,0,0,-1,-1,
  -1,0,1,1,0,0,-1,-1,0,0,1,1,0,0,-1,-1,
  1,0,1,1,0,0,-1,-1,0,1,1,1,0,0,-1,-1,
  -1,0,0,-1,1,0,-1,-1,0,1,0,-1,1,0,-1,-1,
  0,-1,-1,0,1,0,-1,-1,-1,0,-1,0,1,0,-1,-1,
  -1,-1,0,0,1,0,-1,-1,1,-1,0,0,1,0,-1,-1,
  0,0,0,0,1,0,-1,-1,-1,1,0,0,1,0,-1,-1,
  -1,-1,1,0,1,0,-1,-1,0,-1,1,0,1,0,-1,-1,
  1,0,1,0,1,0,-1,-1,0,1,1,0,1,0,-1,-1,
  0,0,-1,1,1,0,-1,-1,0,-1,0,1,1,0,-1,-1,
  -1,0,0,1,1,0,-1,-1,0,1,0,1,1,0,-1,-1,
  -1,-1,-1,-1,-1,1,-1,-1,1,-1,-1,-1,-1,1,-1,-1,
  -1,1,-1,-1,-1,1,-1,-1,1,1,-1,-1,-1,1,-1,-1,
  0,0,0,-1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,-1,
  1,-1,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,-1,-1,
  1,1,1,-1,-1,1,-1,-1,0,0,-1,0,-1,1,-1,-1,
  0,-1,0,0,-1,1,-1,-1,1,0,0,0,-1,1,-1,-1,
  0,0,1,0,-1,1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,
  1,-1,-1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,-1,-1,
  1,1,-1,1,-1,1,-1,-1,0,0,0,1,-1,1,-1,-1,
  -1,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,
  -1,1,1,1,-1,1,-1,-1,1,1,1,1,-1,1,-1,-1,
  0,0,-1,-1,0,1,-1,-1,0,-1,0,-1,0,1,-1,-1,
  -1,0,0,-1,0,1,-1,-1,0,1,0,-1,0,1,-1,-1,
  -1,0,1,-1,0,1,-1,-1,0,0,1,-1,0,1,-1,-1,
  0,-1,-1,0,0,1,-1,-1,-1,-1,0,0,0,1,-1,-1,
  0,-1,0,0,0,1,-1,-1,0,0,0,0,0,1,-1,-1,
  0,-1,1,0,0,1,-1,-1,-1,0,1,0,0,1,-1,-1,
  0,1,1,0,0,1,-1,-1,0,-1,0,1,0,1,-1,-1,
  -1,0,0,1,0,1,-1,-1,1,0,0,1,0,1,-1,-1,
  0,1,0,1,0,1,-1,-1,0,0,1,1,0,1,-1,-1,
  -1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,
  -1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,
  0,0,0,-1,1,1,-1,-1,-1,-1,1,-1,1,1,-1,-1,
  1,-1,1,-1,1,1,-1,-1,-1,1,1,-1,1,1,-1,-1,
  1,1,1,-1,1,1,-1,-1,0,0,-1,0,1,1,-1,-1,
  0,-1,0,0,1,1,-1,-1,0,1,0,0,1,1,-1,-1,
  0,-1,1,0,1,1,-1,-1,0,0,1,0,1,1,-1,-1,
  -1,-1,-1,1,1,1,-1,-1,1,-1,-1,1,1,1,-1,-1,
  0,0,-1,1,1,1,-1,-1,-1,1,-1,1,1,1,-1,-1,
  1,1,-1,1,1,1,-1,-1,0,0,0,1,1,1,-1,-1,
  -1,-1,1,1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,
  -1,1,1,1,1,1,-1,-1,1,1,1,1,1,1,-1,-1,
  -1,-1,0,-1,-1,-1,0,-1,0,-1,0,-1,-1,-1,0,-1,
  -1,0,0,-1,-1,-1,0,-1,0,1,0,-1,-1,-1,0,-1,
  -1,0,1,-1,-1,-1,0,-1,0,0,1,-1,-1,-1,0,-1,
  0,-1,-1,0,-1,-1,0,-1,-1,0,-1,0,-1,-1,0,-1,
  -1,-1,0,0,-1,-1,0,-1,0,0,0,0,-1,-1,0,-1,
  -1,1,0,0,-1,-1,0,-1,0,-1,1,0,-1,-1,0,-1,
  -1,0,1,0,-1,-1,0,-1,0,0,1,0,-1,-1,0,-1,
  0,1,1,0,-1,-1,0,-1,0,-1,0,1,-1,-1,0,-1,
  -1,0,0,1,-1,-1,0,-1,1,0,0,1,-1,-1,0,-1,
  0,-1,1,1,-1,-1,0,-1,0,0,1,1,-1,-1,0,-1,
  0,-1,-1,-1,0,-1,0,-1,-1,0,-1,-1,0,-1,0,-1,
  1,0,-1,-1,0,-1,0,-1,0,1,-1,-1,0,-1,0,-1,
  -1,-1,0,-1,0,-1,0,-1,1,-1,0,-1,0,-1,0,-1,
  0,0,0,-1,0,-1,0,-1,-1,1,0,-1,0,-1,0,-1,
  0,-1,1,-1,0,-1,0,-1,-1,0,1,-1,0,-1,0,-1,
  0,1,1,-1,0,-1,0,-1,0,0,-1,0,0,-1,0,-1,
  1,1,-1,0,0,-1,0,-1,-1,-1,0,0,0,-1,0,-1,
  0,-1,0,0,0,-1,0,-1,1,-1,0,0,0,-1,0,-1,
  -1,0,0,0,0,-1,0,-1,0,0,0,0,0,-1,0,-1,
  1,0,0,0,0,-1,0,-1,0,1,0,0,0,-1,0,-1,
  -1,-1,1,0,0,-1,0,-1,0,0,1,0,0,-1,0,-1,
  -1,0,-1,1,0,-1,0,-1,1,-1,0,1,0,-1,0,-1,
  0,0,0,1,0,-1,0,-1,0,-1,1,1,0,-1,0,-1,
  -1,0,1,1,0,-1,0,-1,0,-1,0,-1,1,-1,0,-1,
  -1,0,0,-1,1,-1,0,-1,1,0,0,-1,1,-1,0,-1,
  0,0,1,-1,1,-1,0,-1,-1,-1,-1,0,1,-1,0,-1,
  1,0,-1,0,1,-1,0,-1,0,1,-1,0,1,-1,0,-1,
  1,-1,0,0,1,-1,0,-1,0,0,0,0,1,-1,0,-1,
  -1,1,0,0,1,-1,0,-1,1,1,0,0,1,-1,0,-1,
  -1,0,1,0,1,-1,0,-1,1,0,1,0,1,-1,0,-1,
  0,0,-1,1,1,-1,0,-1,0,-1,0,1,1,-1,0,-1,
  -1,0,0,1,1,-1,0,-1,1,0,0,1,1,-1,0,-1,
  0,0,1,1,1,-1,0,-1,0,-1,-1,-1,-1,0,0,-1,
  1,0,-1,-1,-1,0,0,-1,0,1,-1,-1,-1,0,0,-1,
  -1,0,0,-1,-1,0,0,-1,0,0,0,-1,-1,0,0,-1,
  -1,1,0,-1,-1,0,0,-1,0,1,0,-1,-1,0,0,-1,
  0,-1,1,-1,-1,0,0,-1,1,0,1,-1,-1,0,0,-1,
  0,-1,-1,0,-1,0,0,-1,0,0,-1,0,-1,0,0,-1,
  1,0,-1,0,-1,0,0,-1,-1,1,-1,0,-1,0,0,-1,
  1,1,-1,0,-1,0,0,-1,0,-1,0,0,-1,0,0,-1,
  -1,0,0,0,-1,0,0,-1,0,0,0,0,-1,0,0,-1,
  1,0,0,0,-1,0,0,-1,0,1,0,0,-1,0,0,-1,
  1,-1,1,0,-1,0,0,-1,0,0,1,0,-1,0,0,-1,
  -1,1,1,0,-1,0,0,-1,-1,0,-1,1,-1,0,0,-1,
  0,1,-1,1,-1,0,0,-1,-1,-1,0,1,-1,0,0,-1,
  -1,0,0,1,-1,0,0,-1,0,0,0,1,-1,0,0,-1,
  -1,1,0,1,-1,0,0,-1,0,1,0,1,-1,0,0,-1,
  1,1,0,1,-1,0,0,-1,0,-1,1,1,-1,0,0,-1,
  -1,0,1,1,-1,0,0,-1,0,0,1,1,-1,0,0,-1,
  0,1,1,1,-1,0,0,-1,1,-1,-1,-1,0,0,0,-1,
  0,0,-1,-1,0,0,0,-1,1,1,-1,-1,0,0,0,-1,
  0,-1,0,-1,0,0,0,-1,-1,0,0,-1,0,0,0,-1,
  0,0,0,-1,0,0,0,-1,1,0,0,-1,0,0,0,-1,
  0,1,0,-1,0,0,0,-1,-1,-1,1,-1,0,0,0,-1,
  1,-1,1,-1,0,0,0,-1,0,0,1,-1,0,0,0,-1,
  -1,1,1,-1,0,0,0,-1,1,1,1,-1,0,0,0,-1,
  0,-1,-1,0,0,0,0,-1,-1,0,-1,0,0,0,0,-1,
  0,0,-1,0,0,0,0,-1,1,0,-1,0,0,0,0,-1,
  0,-1,0,0,0,0,0,-1,1,-1,0,0,0,0,0,-1,
  -1,0,0,0,0,0,0,-1,0,0,0,0,0,0,0,-1,
  1,0,0,0,0,0,0,-1,0,1,0,0,0,0,0,-1,
  1,1,0,0,0,0,0,-1,0,-1,1,0,0,0,0,-1,
  -1,0,1,0,0,0,0,-1,0,0,1,0,0,0,0,-1,
  1,0,1,0,0,0,0,-1,0,1,1,0,0,0,0,-1,
  -1,-1,-1,1,0,0,0,-1,1,-1,-1,1,0,0,0,-1,
  -1,0,-1,1,0,0,0,-1,0,0,-1,1,0,0,0,-1,
  -1,1,-1,1,0,0,0,-1,1,1,-1,1,0,0,0,-1,
  -1,-1,0,1,0,0,0,-1,0,-1,0,1,0,0,0,-1,
  -1,0,0,1,0,0,0,-1,0,0,0,1,0,0,0,-1,
  1,0,0,1,0,0,0,-1,0,1,0,1,0,0,0,-1,
  1,1,0,1,0,0,0,-1,-1,-1,1,1,0,0,0,-1,
  1,-1,1,1,0,0,0,-1,0,0,1,1,0,0,0,-1,
  0,-1,-1,-1,1,0,0,-1,-1,0,-1,-1,1,0,0,-1,
  0,0,-1,-1,1,0,0,-1,1,0,-1,-1,1,0,0,-1,
  0,0,0,-1,1,0,0,-1,1,0,0,-1,1,0,0,-1,
  -1,1,0,-1,1,0,0,-1,1,1,0,-1,1,0,0,-1,
  0,-1,1,-1,1,0,0,-1,1,0,1,-1,1,0,0,-1,
  -1,-1,-1,0,1,0,0,-1,1,-1,-1,0,1,0,0,-1,
  -1,0,-1,0,1,0,0,-1,0,0,-1,0,1,0,0,-1,
  -1,1,-1,0,1,0,0,-1,1,1,-1,0,1,0,0,-1,
  0,-1,0,0,1,0,0,-1,0,0,0,0,1,0,0,-1,
  1,0,0,0,1,0,0,-1,-1,1,0,0,1,0,0,-1,
  0,1,0,0,1,0,0,-1,0,-1,1,0,1,0,0,-1,
  -1,0,1,0,1,0,0,-1,0,0,1,0,1,0,0,-1,
  -1,1,1,0,1,0,0,-1,0,1,1,0,1,0,0,-1,
  1,1,1,0,1,0,0,-1,1,0,-1,1,1,0,0,-1,
  1,1,-1,1,1,0,0,-1,1,-1,0,1,1,0,0,-1,
  0,0,0,1,1,0,0,-1,-1,0,1,1,1,0,0,-1,
  0,1,1,1,1,0,0,-1,0,-1,0,-1,-1,1,0,-1,
  1,0,0,-1,-1,1,0,-1,0,0,1,-1,-1,1,0,-1,
  0,-1,-1,0,-1,1,0,-1,-1,0,-1,0,-1,1,0,-1,
  1,0,-1,0,-1,1,0,-1,0,1,-1,0,-1,1,0,-1,
  -1,-1,0,0,-1,1,0,-1,0,0,0,0,-1,1,0,-1,
  -1,1,0,0,-1,1,0,-1,1,1,0,0,-1,1,0,-1,
  -1,-1,1,0,-1,1,0,-1,0,-1,1,0,-1,1,0,-1,
  -1,0,1,0,-1,1,0,-1,1,0,1,0,-1,1,0,-1,
  0,1,1,0,-1,1,0,-1,0,0,-1,1,-1,1,0,-1,
  0,-1,0,1,-1,1,0,-1,-1,0,0,1,-1,1,0,-1,
  0,0,1,1,-1,1,0,-1,-1,-1,0,-1,0,1,0,-1,
  1,-1,0,-1,0,1,0,-1,0,0,0,-1,0,1,0,-1,
  1,1,0,-1,0,1,0,-1,0,-1,1,-1,0,1,0,-1,
  0,0,1,-1,0,1,0,-1,1,-1,-1,0,0,1,0,-1,
  -1,0,-1,0,0,1,0,-1,0,0,-1,0,0,1,0,-1,
  -1,1,-1,0,0,1,0,-1,0,-1,0,0,0,1,0,-1,
  -1,0,0,0,0,1,0,-1,0,0,0,0,0,1,0,-1,
  1,0,0,0,0,1,0,-1,0,1,0,0,0,1,0,-1,
  1,1,0,0,0,1,0,-1,-1,-1,1,0,0,1,0,-1,
  0,0,1,0,0,1,0,-1,1,1,1,0,0,1,0,-1,
  0,1,-1,1,0,1,0,-1,0,-1,0,1,0,1,0,-1,
  1,-1,0,1,0,1,0,-1,0,0,0,1,0,1,0,-1,
  -1,1,0,1,0,1,0,-1,0,-1,1,1,0,1,0,-1,
  1,0,1,1,0,1,0,-1,0,1,1,1,0,1,0,-1,
  0,1,-1,-1,1,1,0,-1,1,0,0,-1,1,1,0,-1,
  -1,0,1,-1,1,1,0,-1,1,0,1,-1,1,1,0,-1,
  -1,0,-1,0,1,1,0,-1,1,0,-1,0,1,1,0,-1,
  0,1,-1,0,1,1,0,-1,-1,-1,0,0,1,1,0,-1,
  1,-1,0,0,1,1,0,-1,0,0,0,0,1,1,0,-1,
  -1,1,0,0,1,1,0,-1,0,-1,1,0,1,1,0,-1,
  1,0,1,0,1,1,0,-1,0,1,1,0,1,1,0,-1,
  0,0,-1,1,1,1,0,-1,0,-1,0,1,1,1,0,-1,
  1,0,0,1,1,1,0,-1,1,1,0,1,1,1,0,-1,
  -1,-1,-1,-1,-1,-1,1,-1,1,-1,-1,-1,-1,-1,1,-1,
  -1,1,-1,-1,-1,-1,1,-1,1,1,-1,-1,-1,-1,1,-1,
  0,0,0,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,-1,
  1,-1,1,-1,-1,-1,1,-1,0,0,1,-1,-1,-1,1,-1,
  -1,1,1,-1,-1,-1,1,-1,1,1,1,-1,-1,-1,1,-1,
  0,0,-1,0,-1,-1,1,-1,0,-1,0,0,-1,-1,1,-1,
  0,1,0,0,-1,-1,1,-1,0,-1,1,0,-1,-1,1,-1,
  0,0,1,0,-1,-1,1,-1,-1,-1,-1,1,-1,-1,1,-1,
  1,-1,-1,1,-1,-1,1,-1,-1,1,-1,1,-1,-1,1,-1,
  1,1,-1,1,-1,-1,1,-1,0,0,0,1,-1,-1,1,-1,
  -1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,
  0,0,1,1,-1,-1,1,-1,-1,1,1,1,-1,-1,1,-1,
  1,1,1,1,-1,-1,1,-1,0,0,-1,-1,0,-1,1,-1,
  0,-1,0,-1,0,-1,1,-1,-1,0,0,-1,0,-1,1,-1,
  0,1,0,-1,0,-1,1,-1,0,0,1,-1,0,-1,1,-1,
  1,-1,-1,0,0,-1,1,-1,-1,0,-1,0,0,-1,1,-1,
  0,1,-1,0,0,-1,1,-1,0,0,0,0,0,-1,1,-1,
  -1,1,0,0,0,-1,1,-1,1,1,0,0,0,-1,1,-1,
  0,-1,1,0,0,-1,1,-1,-1,0,1,0,0,-1,1,-1,
  0,0,1,0,0,-1,1,-1,1,0,1,0,0,-1,1,-1,
  0,0,-1,1,0,-1,1,-1,-1,-1,0,1,0,-1,1,-1,
  1,0,0,1,0,-1,1,-1,0,1,0,1,0,-1,1,-1,
  0,0,1,1,0,-1,1,-1,0,-1,-1,-1,1,-1,1,-1,
  -1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,-1,1,-1,
  0,-1,0,-1,1,-1,1,-1,0,0,0,-1,1,-1,1,-1,
  -1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,
  -1,1,1,-1,1,-1,1,-1,1,1,1,-1,1,-1,1,-1,
  0,0,-1,0,1,-1,1,-1,0,-1,0,0,1,-1,1,-1,
  1,0,0,0,1,-1,1,-1,0,1,0,0,1,-1,1,-1,
  0,0,1,0,1,-1,1,-1,0,-1,-1,1,1,-1,1,-1,
  -1,1,-1,1,1,-1,1,-1,1,1,-1,1,1,-1,1,-1,
  0,-1,0,1,1,-1,1,-1,0,0,0,1,1,-1,1,-1,
  -1,-1,1,1,1,-1,1,-1,1,-1,1,1,1,-1,1,-1,
  -1,1,1,1,1,-1,1,-1,1,1,1,1,1,-1,1,-1,
  0,0,-1,-1,-1,0,1,-1,-1,0,0,-1,-1,0,1,-1,
  1,0,0,-1,-1,0,1,-1,0,1,0,-1,-1,0,1,-1,
  0,0,1,-1,-1,0,1,-1,-1,0,-1,0,-1,0,1,-1,
  0,0,-1,0,-1,0,1,-1,1,0,-1,0,-1,0,1,-1,
  0,1,-1,0,-1,0,1,-1,1,-1,0,0,-1,0,1,-1,
  0,0,0,0,-1,0,1,-1,-1,1,0,0,-1,0,1,-1,
  1,1,0,0,-1,0,1,-1,1,0,1,0,-1,0,1,-1,
  0,0,-1,1,-1,0,1,-1,0,-1,0,1,-1,0,1,-1,
  -1,0,0,1,-1,0,1,-1,0,1,0,1,-1,0,1,-1,
  0,-1,1,1,-1,0,1,-1,0,0,1,1,-1,0,1,-1,
  0,1,-1,-1,0,0,1,-1,0,0,0,-1,0,0,1,-1,
  0,-1,1,-1,0,0,1,-1,0,1,1,-1,0,0,1,-1,
  -1,-1,-1,0,0,0,1,-1,0,0,-1,0,0,0,1,-1,
  -1,1,-1,0,0,0,1,-1,0,-1,0,0,0,0,1,-1,
  -1,0,0,0,0,0,1,-1,0,0,0,0,0,0,1,-1,
  0,1,0,0,0,0,1,-1,1,-1,1,0,0,0,1,-1,
  0,0,1,0,0,0,1,-1,-1,1,1,0,0,0,1,-1,
  0,1,-1,1,0,0,1,-1,-1,-1,0,1,0,0,1,-1,
  -1,0,0,1,0,0,1,-1,0,0,0,1,0,0,1,-1,
  -1,1,0,1,0,0,1,-1,1,1,0,1,0,0,1,-1,
  0,-1,1,1,0,0,1,-1,-1,0,1,1,0,0,1,-1,
  1,0,1,1,0,0,1,-1,0,1,1,1,0,0,1,-1,
  0,0,-1,-1,1,0,1,-1,-1,-1,0,-1,1,0,1,-1,
  1,-1,0,-1,1,0,1,-1,0,1,0,-1,1,0,1,-1,
  0,0,1,-1,1,0,1,-1,0,-1,-1,0,1,0,1,-1,
  0,1,-1,0,1,0,1,-1,0,0,0,0,1,0,1,-1,
  -1,-1,1,0,1,0,1,-1,0,-1,1,0,1,0,1,-1,
  0,1,1,0,1,0,1,-1,-1,0,-1,1,1,0,1,-1,
  1,0,-1,1,1,0,1,-1,-1,-1,0,1,1,0,1,-1,
  1,1,0,1,1,0,1,-1,-1,-1,-1,-1,-1,1,1,-1,
  1,-1,-1,-1,-1,1,1,-1,-1,1,-1,-1,-1,1,1,-1,
  1,1,-1,-1,-1,1,1,-1,0,0,0,-1,-1,1,1,-1,
  -1,-1,1,-1,-1,1,1,-1,1,-1,1,-1,-1,1,1,-1,
  -1,1,1,-1,-1,1,1,-1,1,1,1,-1,-1,1,1,-1,
  0,0,-1,0,-1,1,1,-1,0,-1,0,0,-1,1,1,-1,
  -1,0,0,0,-1,1,1,-1,0,0,1,0,-1,1,1,-1,
  -1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,
  -1,1,-1,1,-1,1,1,-1,1,1,-1,1,-1,1,1,-1,
  -1,-1,1,1,-1,1,1,-1,1,-1,1,1,-1,1,1,-1,
  -1,1,1,1,-1,1,1,-1,1,1,1,1,-1,1,1,-1,
  0,1,-1,-1,0,1,1,-1,0,-1,0,-1,0,1,1,-1,
  -1,0,0,-1,0,1,1,-1,0,1,0,-1,0,1,1,-1,
  0,0,1,-1,0,1,1,-1,1,0,-1,0,0,1,1,-1,
  0,1,-1,0,0,1,1,-1,1,-1,0,0,0,1,1,-1,
  0,0,0,0,0,1,1,-1,0,-1,1,0,0,1,1,-1,
  -1,0,1,0,0,1,1,-1,1,0,1,0,0,1,1,-1,
  0,1,1,0,0,1,1,-1,0,0,-1,1,0,1,1,-1,
  -1,-1,0,1,0,1,1,-1,1,0,0,1,0,1,1,-1,
  0,1,0,1,0,1,1,-1,-1,0,1,1,0,1,1,-1,
  0,0,1,1,0,1,1,-1,-1,-1,-1,-1,1,1,1,-1,
  1,-1,-1,-1,1,1,1,-1,-1,1,-1,-1,1,1,1,-1,
  1,1,-1,-1,1,1,1,-1,-1,-1,1,-1,1,1,1,-1,
  1,-1,1,-1,1,1,1,-1,-1,1,1,-1,1,1,1,-1,
  1,1,1,-1,1,1,1,-1,0,0,-1,0,1,1,1,-1,
  0,-1,0,0,1,1,1,-1,1,0,0,0,1,1,1,-1,
  0,1,0,0,1,1,1,-1,0,0,1,0,1,1,1,-1,
  -1,-1,-1,1,1,1,1,-1,1,-1,-1,1,1,1,1,-1,
  -1,1,-1,1,1,1,1,-1,1,1,-1,1,1,1,1,-1,
  0,0,0,1,1,1,1,-1,-1,-1,1,1,1,1,1,-1,
  1,-1,1,1,1,1,1,-1,-1,1,1,1,1,1,1,-1,
  1,1,1,1,1,1,1,-1,0,0,-1,-1,-1,-1,-1,0,
  0,-1,0,-1,-1,-1,-1,0,1,0,0,-1,-1,-1,-1,0,
  0,0,1,-1,-1,-1,-1,0,0,1,-1,0,-1,-1,-1,0,
  1,-1,0,0,-1,-1,-1,0,0,0,0,0,-1,-1,-1,0,
  -1,1,0,0,-1,-1,-1,0,1,1,0,0,-1,-1,-1,0,
  0,-1,1,0,-1,-1,-1,0,-1,0,1,0,-1,-1,-1,0,
  1,0,1,0,-1,-1,-1,0,-1,0,0,1,-1,-1,-1,0,
  0,1,0,1,-1,-1,-1,0,0,-1,1,1,-1,-1,-1,0,
  1,0,1,1,-1,-1,-1,0,-1,-1,-1,-1,0,-1,-1,0,
  0,-1,-1,-1,0,-1,-1,0,-1,0,-1,-1,0,-1,-1,0,
  1,0,-1,-1,0,-1,-1,0,0,1,-1,-1,0,-1,-1,0,
  1,-1,0,-1,0,-1,-1,0,0,0,0,-1,0,-1,-1,0,
  1,0,0,-1,0,-1,-1,0,-1,1,0,-1,0,-1,-1,0,
  1,1,0,-1,0,-1,-1,0,0,-1,1,-1,0,-1,-1,0,
  1,0,1,-1,0,-1,-1,0,0,1,1,-1,0,-1,-1,0,
  0,0,-1,0,0,-1,-1,0,-1,1,-1,0,0,-1,-1,0,
  1,1,-1,0,0,-1,-1,0,0,-1,0,0,0,-1,-1,0,
  -1,0,0,0,0,-1,-1,0,0,0,0,0,0,-1,-1,0,
  1,0,0,0,0,-1,-1,0,0,1,0,0,0,-1,-1,0,
  1,1,0,0,0,-1,-1,0,0,0,1,0,0,-1,-1,0,
  -1,1,1,0,0,-1,-1,0,1,1,1,0,0,-1,-1,0,
  0,-1,-1,1,0,-1,-1,0,-1,0,-1,1,0,-1,-1,0,
  1,0,-1,1,0,-1,-1,0,-1,-1,0,1,0,-1,-1,0,
  1,-1,0,1,0,-1,-1,0,0,0,0,1,0,-1,-1,0,
  -1,-1,1,1,0,-1,-1,0,0,-1,1,1,0,-1,-1,0,
  1,-1,1,1,0,-1,-1,0,0,0,-1,-1,1,-1,-1,0,
  0,-1,0,-1,1,-1,-1,0,-1,0,0,-1,1,-1,-1,0,
  1,0,0,-1,1,-1,-1,0,0,0,1,-1,1,-1,-1,0,
  0,-1,-1,0,1,-1,-1,0,1,-1,0,0,1,-1,-1,0,
  0,0,0,0,1,-1,-1,0,1,1,0,0,1,-1,-1,0,
  -1,0,1,0,1,-1,-1,0,0,1,1,0,1,-1,-1,0,
  0,1,-1,1,1,-1,-1,0,-1,0,0,1,1,-1,-1,0,
  0,0,1,1,1,-1,-1,0,0,-1,-1,-1,-1,0,-1,0,
  0,0,0,-1,-1,0,-1,0,0,1,0,-1,-1,0,-1,0,
  0,1,1,-1,-1,0,-1,0,0,0,-1,0,-1,0,-1,0,
  -1,1,-1,0,-1,0,-1,0,1,1,-1,0,-1,0,-1,0,
  0,-1,0,0,-1,0,-1,0,-1,0,0,0,-1,0,-1,0,
  0,0,0,0,-1,0,-1,0,1,0,0,0,-1,0,-1,0,
  0,-1,1,0,-1,0,-1,0,1,-1,1,0,-1,0,-1,0,
  0,0,1,0,-1,0,-1,0,-1,1,1,0,-1,0,-1,0,
  1,1,1,0,-1,0,-1,0,0,-1,-1,1,-1,0,-1,0,
  1,0,-1,1,-1,0,-1,0,0,1,-1,1,-1,0,-1,0,
  -1,-1,0,1,-1,0,-1,0,1,-1,0,1,-1,0,-1,0,
  0,0,0,1,-1,0,-1,0,-1,-1,1,1,-1,0,-1,0,
  0,-1,1,1,-1,0,-1,0,0,1,1,1,-1,0,-1,0,
  0,-1,-1,-1,0,0,-1,0,1,-1,-1,-1,0,0,-1,0,
  0,0,-1,-1,0,0,-1,0,1,1,-1,-1,0,0,-1,0,
  0,-1,0,-1,0,0,-1,0,-1,0,0,-1,0,0,-1,0,
  0,0,0,-1,0,0,-1,0,1,0,0,-1,0,0,-1,0,
  0,1,0,-1,0,0,-1,0,-1,-1,1,-1,0,0,-1,0,
  0,0,1,-1,0,0,-1,0,1,1,1,-1,0,0,-1,0,
  0,-1,-1,0,0,0,-1,0,-1,0,-1,0,0,0,-1,0,
  0,0,-1,0,0,0,-1,0,1,0,-1,0,0,0,-1,0,
  0,1,-1,0,0,0,-1,0,-1,-1,0,0,0,0,-1,0,
  0,-1,0,0,0,0,-1,0,-1,0,0,0,0,0,-1,0,
  0,0,0,0,0,0,-1,0,1,0,0,0,0,0,-1,0,
  -1,1,0,0,0,0,-1,0,0,1,0,0,0,0,-1,0,
  0,-1,1,0,0,0,-1,0,-1,0,1,0,0,0,-1,0,
  0,0,1,0,0,0,-1,0,1,0,1,0,0,0,-1,0,
  0,1,1,0,0,0,-1,0,1,-1,-1,1,0,0,-1,0,
  -1,0,-1,1,0,0,-1,0,0,0,-1,1,0,0,-1,0,
  -1,1,-1,1,0,0,-1,0,0,-1,0,1,0,0,-1,0,
  -1,0,0,1,0,0,-1,0,0,0,0,1,0,0,-1,0,
  1,0,0,1,0,0,-1,0,0,1,0,1,0,0,-1,0,
  1,1,0,1,0,0,-1,0,0,0,1,1,0,0,-1,0,
  -1,1,1,1,0,0,-1,0,1,1,1,1,0,0,-1,0,
  0,-1,-1,-1,1,0,-1,0,0,0,-1,-1,1,0,-1,0,
  0,1,-1,-1,1,0,-1,0,-1,0,0,-1,1,0,-1,0,
  0,0,0,-1,1,0,-1,0,-1,1,0,-1,1,0,-1,0,
  1,1,0,-1,1,0,-1,0,0,-1,1,-1,1,0,-1,0,
  -1,0,1,-1,1,0,-1,0,0,1,1,-1,1,0,-1,0,
  -1,-1,-1,0,1,0,-1,0,1,-1,-1,0,1,0,-1,0,
  0,0,-1,0,1,0,-1,0,-1,1,-1,0,1,0,-1,0,
  -1,-1,0,0,1,0,-1,0,0,-1,0,0,1,0,-1,0,
  1,-1,0,0,1,0,-1,0,0,0,0,0,1,0,-1,0,
  1,0,0,0,1,0,-1,0,0,1,0,0,1,0,-1,0,
  1,-1,1,0,1,0,-1,0,0,0,1,0,1,0,-1,0,
  -1,1,1,0,1,0,-1,0,0,-1,-1,1,1,0,-1,0,
  0,0,-1,1,1,0,-1,0,1,1,-1,1,1,0,-1,0,
  -1,0,0,1,1,0,-1,0,0,0,0,1,1,0,-1,0,
  0,-1,1,1,1,0,-1,0,-1,0,1,1,1,0,-1,0,
  1,0,1,1,1,0,-1,0,0,0,-1,-1,-1,1,-1,0,
  0,-1,0,-1,-1,1,-1,0,0,0,0,-1,-1,1,-1,0,
  1,1,0,-1,-1,1,-1,0,0,0,1,-1,-1,1,-1,0,
  1,-1,-1,0,-1,1,-1,0,0,1,-1,0,-1,1,-1,0,
  -1,-1,0,0,-1,1,-1,0,0,0,0,0,-1,1,-1,0,
  -1,1,0,0,-1,1,-1,0,0,-1,1,0,-1,1,-1,0,
  -1,0,1,0,-1,1,-1,0,1,0,1,0,-1,1,-1,0,
  0,1,1,0,-1,1,-1,0,0,0,-1,1,-1,1,-1,0,
  0,-1,0,1,-1,1,-1,0,-1,0,0,1,-1,1,-1,0,
  1,0,0,1,-1,1,-1,0,0,1,0,1,-1,1,-1,0,
  0,0,1,1,-1,1,-1,0,0,-1,-1,-1,0,1,-1,0,
  0,0,-1,-1,0,1,-1,0,1,0,-1,-1,0,1,-1,0,
  1,1,-1,-1,0,1,-1,0,-1,-1,0,-1,0,1,-1,0,
  -1,0,0,-1,0,1,-1,0,0,0,0,-1,0,1,-1,0,
  -1,1,0,-1,0,1,-1,0,0,-1,1,-1,0,1,-1,0,
  -1,0,1,-1,0,1,-1,0,1,0,1,-1,0,1,-1,0,
  -1,-1,-1,0,0,1,-1,0,0,0,-1,0,0,1,-1,0,
  1,1,-1,0,0,1,-1,0,0,-1,0,0,0,1,-1,0,
  1,-1,0,0,0,1,-1,0,-1,0,0,0,0,1,-1,0,
  0,0,0,0,0,1,-1,0,1,0,0,0,0,1,-1,0,
  0,1,0,0,0,1,-1,0,-1,-1,1,0,0,1,-1,0,
  1,-1,1,0,0,1,-1,0,0,0,1,0,0,1,-1,0,
  1,0,1,0,0,1,-1,0,1,1,1,0,0,1,-1,0,
  1,0,-1,1,0,1,-1,0,0,1,-1,1,0,1,-1,0,
  1,-1,0,1,0,1,-1,0,0,0,0,1,0,1,-1,0,
  1,0,0,1,0,1,-1,0,-1,1,0,1,0,1,-1,0,
  0,-1,1,1,0,1,-1,0,-1,0,1,1,0,1,-1,0,
  1,0,1,1,0,1,-1,0,0,1,1,1,0,1,-1,0,
  1,0,0,-1,1,1,-1,0,-1,0,-1,0,1,1,-1,0,
  1,0,-1,0,1,1,-1,0,0,1,-1,0,1,1,-1,0,
  0,0,0,0,1,1,-1,0,-1,1,0,0,1,1,-1,0,
  1,1,0,0,1,1,-1,0,-1,0,1,0,1,1,-1,0,
  0,1,1,0,1,1,-1,0,-1,0,0,1,1,1,-1,0,
  0,0,1,1,1,1,-1,0,0,-1,-1,-1,-1,-1,0,0,
  -1,0,-1,-1,-1,-1,0,0,0,0,-1,-1,-1,-1,0,0,
  1,0,-1,-1,-1,-1,0,0,0,1,-1,-1,-1,-1,0,0,
  1,-1,0,-1,-1,-1,0,0,0,0,0,-1,-1,-1,0,0,
  1,1,0,-1,-1,-1,0,0,0,-1,1,-1,-1,-1,0,0,
  -1,0,1,-1,-1,-1,0,0,0,1,1,-1,-1,-1,0,0,
  -1,-1,-1,0,-1,-1,0,0,0,0,-1,0,-1,-1,0,0,
  -1,1,-1,0,-1,-1,0,0,0,-1,0,0,-1,-1,0,0,
  -1,0,0,0,-1,-1,0,0,0,0,0,0,-1,-1,0,0,
  1,0,0,0,-1,-1,0,0,0,1,0,0,-1,-1,0,0,
  0,0,1,0,-1,-1,0,0,-1,1,1,0,-1,-1,0,0,
  1,0,-1,1,-1,-1,0,0,0,1,-1,1,-1,-1,0,0,
  0,0,0,1,-1,-1,0,0,-1,1,0,1,-1,-1,0,0,
  -1,-1,1,1,-1,-1,0,0,0,-1,1,1,-1,-1,0,0,
  1,0,1,1,-1,-1,0,0,0,1,1,1,-1,-1,0,0,
  0,0,-1,-1,0,-1,0,0,-1,1,-1,-1,0,-1,0,0,
  0,1,-1,-1,0,-1,0,0,1,1,-1,-1,0,-1,0,0,
  0,-1,0,-1,0,-1,0,0,-1,0,0,-1,0,-1,0,0,
  0,0,0,-1,0,-1,0,0,1,0,0,-1,0,-1,0,0,
  -1,1,0,-1,0,-1,0,0,0,1,0,-1,0,-1,0,0,
  -1,-1,1,-1,0,-1,0,0,0,0,1,-1,0,-1,0,0,
  1,0,1,-1,0,-1,0,0,-1,1,1,-1,0,-1,0,0,
  1,1,1,-1,0,-1,0,0,0,-1,-1,0,0,-1,0,0,
  -1,0,-1,0,0,-1,0,0,0,0,-1,0,0,-1,0,0,
  1,0,-1,0,0,-1,0,0,0,1,-1,0,0,-1,0,0,
  -1,-1,0,0,0,-1,0,0,0,-1,0,0,0,-1,0,0,
  1,-1,0,0,0,-1,0,0,-1,0,0,0,0,-1,0,0,
  0,0,0,0,0,-1,0,0,1,0,0,0,0,-1,0,0,
  -1,1,0,0,0,-1,0,0,0,1,0,0,0,-1,0,0,
  1,1,0,0,0,-1,0,0,0,-1,1,0,0,-1,0,0,
  -1,0,1,0,0,-1,0,0,0,0,1,0,0,-1,0,0,
  1,0,1,0,0,-1,0,0,0,1,1,0,0,-1,0,0,
  1,-1,-1,1,0,-1,0,0,0,0,-1,1,0,-1,0,0,
  0,-1,0,1,0,-1,0,0,-1,0,0,1,0,-1,0,0,
  0,0,0,1,0,-1,0,0,1,0,0,1,0,-1,0,0,
  0,1,0,1,0,-1,0,0,-1,-1,1,1,0,-1,0,0,
  0,0,1,1,0,-1,0,0,1,1,1,1,0,-1,0,0,
  0,-1,-1,-1,1,-1,0,0,1,0,-1,-1,1,-1,0,0,
  1,-1,0,-1,1,-1,0,0,0,0,0,-1,1,-1,0,0,
  1,1,0,-1,1,-1,0,0,0,-1,1,-1,1,-1,0,0,
  -1,0,1,-1,1,-1,0,0,1,-1,-1,0,1,-1,0,0,
  0,0,-1,0,1,-1,0,0,1,1,-1,0,1,-1,0,0,
  0,-1,0,0,1,-1,0,0,-1,0,0,0,1,-1,0,0,
  0,0,0,0,1,-1,0,0,1,0,0,0,1,-1,0,0,
  0,1,0,0,1,-1,0,0,1,-1,1,0,1,-1,0,0,
  0,0,1,0,1,-1,0,0,0,0,-1,1,1,-1,0,0,
  -1,-1,0,1,1,-1,0,0,1,-1,0,1,1,-1,0,0,
  0,0,0,1,1,-1,0,0,0,1,0,1,1,-1,0,0,
  1,1,0,1,1,-1,0,0,-1,0,1,1,1,-1,0,0,
  -1,0,-1,-1,-1,0,0,0,0,0,-1,-1,-1,0,0,0,
  0,-1,0,-1,-1,0,0,0,-1,0,0,-1,-1,0,0,0,
  0,0,0,-1,-1,0,0,0,1,0,0,-1,-1,0,0,0,
  -1,1,0,-1,-1,0,0,0,0,1,0,-1,-1,0,0,0,
  0,-1,1,-1,-1,0,0,0,0,0,1,-1,-1,0,0,0,
  -1,1,1,-1,-1,0,0,0,1,1,1,-1,-1,0,0,0,
  0,-1,-1,0,-1,0,0,0,-1,0,-1,0,-1,0,0,0,
  0,0,-1,0,-1,0,0,0,1,0,-1,0,-1,0,0,0,
  0,1,-1,0,-1,0,0,0,1,1,-1,0,-1,0,0,0,
  -1,-1,0,0,-1,0,0,0,0,-1,0,0,-1,0,0,0,
  -1,0,0,0,-1,0,0,0,0,0,0,0,-1,0,0,0,
  1,0,0,0,-1,0,0,0,-1,1,0,0,-1,0,0,0,
  0,1,0,0,-1,0,0,0,1,1,0,0,-1,0,0,0,
  0,-1,1,0,-1,0,0,0,1,-1,1,0,-1,0,0,0,
  -1,0,1,0,-1,0,0,0,0,0,1,0,-1,0,0,0,
  1,0,1,0,-1,0,0,0,0,1,1,0,-1,0,0,0,
  -1,-1,-1,1,-1,0,0,0,-1,1,-1,1,-1,0,0,0,
  1,1,-1,1,-1,0,0,0,0,-1,0,1,-1,0,0,0,
  -1,0,0,1,-1,0,0,0,0,0,0,1,-1,0,0,0,
  1,0,0,1,-1,0,0,0,0,1,0,1,-1,0,0,0,
  0,-1,1,1,-1,0,0,0,-1,0,1,1,-1,0,0,0,
  0,0,1,1,-1,0,0,0,1,1,1,1,-1,0,0,0,
  0,-1,-1,-1,0,0,0,0,1,-1,-1,-1,0,0,0,0,
  -1,0,-1,-1,0,0,0,0,0,0,-1,-1,0,0,0,0,
  1,0,-1,-1,0,0,0,0,0,1,-1,-1,0,0,0,0,
  -1,-1,0,-1,0,0,0,0,0,-1,0,-1,0,0,0,0,
  1,-1,0,-1,0,0,0,0,-1,0,0,-1,0,0,0,0,
  0,0,0,-1,0,0,0,0,1,0,0,-1,0,0,0,0,
  0,1,0,-1,0,0,0,0,1,1,0,-1,0,0,0,0,
  0,-1,1,-1,0,0,0,0,-1,0,1,-1,0,0,0,0,
  0,0,1,-1,0,0,0,0,1,0,1,-1,0,0,0,0,
  0,1,1,-1,0,0,0,0,-1,-1,-1,0,0,0,0,0,
  0,-1,-1,0,0,0,0,0,1,-1,-1,0,0,0,0,0,
  -1,0,-1,0,0,0,0,0,0,0,-1,0,0,0,0,0,
  1,0,-1,0,0,0,0,0,-1,1,-1,0,0,0,0,0,
  0,1,-1,0,0,0,0,0,-1,-1,0,0,0,0,0,0,
  0,-1,0,0,0,0,0,0,1,-1,0,0,0,0,0,0,
  -1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
  1,0,0,0,0,0,0,0,-1,1,0,0,0,0,0,0,
  0,1,0,0,0,0,0,0,1,1,0,0,0,0,0,0,
  -1,-1,1,0,0,0,0,0,0,-1,1,0,0,0,0,0,
  -1,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,
  1,0,1,0,0,0,0,0,-1,1,1,0,0,0,0,0,
  0,1,1,0,0,0,0,0,1,1,1,0,0,0,0,0,
  0,-1,-1,1,0,0,0,0,-1,0,-1,1,0,0,0,0,
  0,0,-1,1,0,0,0,0,0,1,-1,1,0,0,0,0,
  1,1,-1,1,0,0,0,0,-1,-1,0,1,0,0,0,0,
  0,-1,0,1,0,0,0,0,-1,0,0,1,0,0,0,0,
  0,0,0,1,0,0,0,0,1,0,0,1,0,0,0,0,
  -1,1,0,1,0,0,0,0,0,1,0,1,0,0,0,0,
  0,-1,1,1,0,0,0,0,-1,0,1,1,0,0,0,0,
  0,0,1,1,0,0,0,0,1,0,1,1,0,0,0,0,
  0,1,1,1,0,0,0,0,-1,-1,-1,-1,1,0,0,0,
  0,-1,-1,-1,1,0,0,0,1,-1,-1,-1,1,0,0,0,
  -1,0,-1,-1,1,0,0,0,1,0,-1,-1,1,0,0,0,
  -1,1,-1,-1,1,0,0,0,0,1,-1,-1,1,0,0,0,
  0,-1,0,-1,1,0,0,0,-1,0,0,-1,1,0,0,0,
  0,0,0,-1,1,0,0,0,-1,1,0,-1,1,0,0,0,
  0,1,0,-1,1,0,0,0,-1,-1,1,-1,1,0,0,0,
  0,-1,1,-1,1,0,0,0,1,-1,1,-1,1,0,0,0,
  -1,0,1,-1,1,0,0,0,0,0,1,-1,1,0,0,0,
  1,0,1,-1,1,0,0,0,-1,1,1,-1,1,0,0,0,
  0,1,1,-1,1,0,0,0,0,-1,-1,0,1,0,0,0,
  0,0,-1,0,1,0,0,0,1,0,-1,0,1,0,0,0,
  -1,1,-1,0,1,0,0,0,0,1,-1,0,1,0,0,0,
  1,1,-1,0,1,0,0,0,-1,-1,0,0,1,0,0,0,
  0,-1,0,0,1,0,0,0,1,-1,0,0,1,0,0,0,
  -1,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,
  1,0,0,0,1,0,0,0,-1,1,0,0,1,0,0,0,
  0,1,0,0,1,0,0,0,1,1,0,0,1,0,0,0,
  0,-1,1,0,1,0,0,0,-1,0,1,0,1,0,0,0,
  0,0,1,0,1,0,0,0,0,1,1,0,1,0,0,0,
  1,-1,-1,1,1,0,0,0,0,0,-1,1,1,0,0,0,
  1,0,-1,1,1,0,0,0,-1,1,-1,1,1,0,0,0,
  0,1,-1,1,1,0,0,0,1,1,-1,1,1,0,0,0,
  0,-1,0,1,1,0,0,0,0,0,0,1,1,0,0,0,
  1,1,0,1,1,0,0,0,1,-1,1,1,1,0,0,0,
  0,0,1,1,1,0,0,0,1,0,1,1,1,0,0,0,
  -1,1,1,1,1,0,0,0,0,1,1,1,1,0,0,0,
  -1,0,-1,-1,-1,1,0,0,0,0,-1,-1,-1,1,0,0,
  1,0,-1,-1,-1,1,0,0,0,1,-1,-1,-1,1,0,0,
  -1,-1,0,-1,-1,1,0,0,0,0,0,-1,-1,1,0,0,
  -1,1,0,-1,-1,1,0,0,0,-1,1,-1,-1,1,0,0,
  1,1,1,-1,-1,1,0,0,0,0,-1,0,-1,1,0,0,
  -1,1,-1,0,-1,1,0,0,1,1,-1,0,-1,1,0,0,
  0,-1,0,0,-1,1,0,0,-1,0,0,0,-1,1,0,0,
  0,0,0,0,-1,1,0,0,1,0,0,0,-1,1,0,0,
  -1,1,0,0,-1,1,0,0,0,1,0,0,-1,1,0,0,
  -1,-1,1,0,-1,1,0,0,1,-1,1,0,-1,1,0,0,
  -1,0,1,0,-1,1,0,0,0,0,1,0,-1,1,0,0,
  1,-1,-1,1,-1,1,0,0,0,1,-1,1,-1,1,0,0,
  -1,-1,0,1,-1,1,0,0,1,-1,0,1,-1,1,0,0,
  0,0,0,1,-1,1,0,0,-1,1,0,1,-1,1,0,0,
  0,-1,1,1,-1,1,0,0,0,1,1,1,-1,1,0,0,
  0,-1,-1,-1,0,1,0,0,1,-1,-1,-1,0,1,0,0,
  0,0,-1,-1,0,1,0,0,1,1,-1,-1,0,1,0,0,
  0,-1,0,-1,0,1,0,0,-1,0,0,-1,0,1,0,0,
  0,0,0,-1,0,1,0,0,1,0,0,-1,0,1,0,0,
  0,1,0,-1,0,1,0,0,0,0,1,-1,0,1,0,0,
  0,-1,-1,0,0,1,0,0,-1,0,-1,0,0,1,0,0,
  0,0,-1,0,0,1,0,0,1,0,-1,0,0,1,0,0,
  0,1,-1,0,0,1,0,0,-1,-1,0,0,0,1,0,0,
  0,-1,0,0,0,1,0,0,1,-1,0,0,0,1,0,0,
  -1,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,
  1,0,0,0,0,1,0,0,-1,1,0,0,0,1,0,0,
  0,1,0,0,0,1,0,0,1,1,0,0,0,1,0,0,
  0,-1,1,0,0,1,0,0,-1,0,1,0,0,1,0,0,
  0,0,1,0,0,1,0,0,1,0,1,0,0,1,0,0,
  0,1,1,0,0,1,0,0,0,-1,-1,1,0,1,0,0,
  0,0,-1,1,0,1,0,0,0,1,-1,1,0,1,0,0,
  0,-1,0,1,0,1,0,0,-1,0,0,1,0,1,0,0,
  0,0,0,1,0,1,0,0,1,0,0,1,0,1,0,0,
  -1,1,0,1,0,1,0,0,0,1,0,1,0,1,0,0,
  0,0,1,1,0,1,0,0,-1,0,-1,-1,1,1,0,0,
  -1,1,-1,-1,1,1,0,0,0,0,0,-1,1,1,0,0,
  1,1,0,-1,1,1,0,0,-1,-1,1,-1,1,1,0,0,
  0,0,1,-1,1,1,0,0,1,0,1,-1,1,1,0,0,
  0,1,1,-1,1,1,0,0,0,0,-1,0,1,1,0,0,
  -1,1,-1,0,1,1,0,0,0,1,-1,0,1,1,0,0,
  0,-1,0,0,1,1,0,0,0,0,0,0,1,1,0,0,
  1,0,0,0,1,1,0,0,-1,1,0,0,1,1,0,0,
  0,1,0,0,1,1,0,0,1,-1,1,0,1,1,0,0,
  0,0,1,0,1,1,0,0,-1,1,1,0,1,1,0,0,
  1,1,1,0,1,1,0,0,0,-1,-1,1,1,1,0,0,
  1,1,-1,1,1,1,0,0,1,-1,0,1,1,1,0,0,
  0,0,0,1,1,1,0,0,1,0,0,1,1,1,0,0,
  -1,1,0,1,1,1,0,0,1,1,0,1,1,1,0,0,
  0,-1,1,1,1,1,0,0,0,0,-1,-1,-1,-1,1,0,
  -1,0,0,-1,-1,-1,1,0,1,0,0,-1,-1,-1,1,0,
  0,1,0,-1,-1,-1,1,0,0,0,1,-1,-1,-1,1,0,
  -1,0,-1,0,-1,-1,1,0,-1,-1,0,0,-1,-1,1,0,
  0,0,0,0,-1,-1,1,0,1,0,0,0,-1,-1,1,0,
  -1,1,0,0,-1,-1,1,0,1,1,0,0,-1,-1,1,0,
  0,-1,1,0,-1,-1,1,0,-1,0,1,0,-1,-1,1,0,
  1,0,1,0,-1,-1,1,0,0,1,1,0,-1,-1,1,0,
  0,-1,-1,1,-1,-1,1,0,1,0,0,1,-1,-1,1,0,
  0,0,1,1,-1,-1,1,0,0,-1,-1,-1,0,-1,1,0,
  -1,0,-1,-1,0,-1,1,0,1,0,-1,-1,0,-1,1,0,
  0,1,-1,-1,0,-1,1,0,1,-1,0,-1,0,-1,1,0,
  0,0,0,-1,0,-1,1,0,0,-1,1,-1,0,-1,1,0,
  1,-1,1,-1,0,-1,1,0,1,0,1,-1,0,-1,1,0,
  0,1,1,-1,0,-1,1,0,0,0,-1,0,0,-1,1,0,
  0,1,-1,0,0,-1,1,0,0,-1,0,0,0,-1,1,0,
  0,0,0,0,0,-1,1,0,1,0,0,0,0,-1,1,0,
  0,1,0,0,0,-1,1,0,0,0,1,0,0,-1,1,0,
  1,0,1,0,0,-1,1,0,1,1,1,0,0,-1,1,0,
  -1,0,-1,1,0,-1,1,0,1,1,-1,1,0,-1,1,0,
  1,-1,0,1,0,-1,1,0,0,0,0,1,0,-1,1,0,
  0,-1,1,1,0,-1,1,0,1,0,1,1,0,-1,1,0,
  0,1,1,1,0,-1,1,0,0,-1,0,-1,1,-1,1,0,
  1,0,0,-1,1,-1,1,0,0,1,0,-1,1,-1,1,0,
  -1,-1,-1,0,1,-1,1,0,0,-1,-1,0,1,-1,1,0,
  1,0,-1,0,1,-1,1,0,0,0,0,0,1,-1,1,0,
  1,0,0,0,1,-1,1,0,-1,1,0,0,1,-1,1,0,
  -1,-1,1,0,1,-1,1,0,0,0,-1,1,1,-1,1,0,
  0,-1,0,1,1,-1,1,0,1,0,0,1,1,-1,1,0,
  0,0,1,1,1,-1,1,0,0,-1,0,-1,-1,0,1,0,
  1,-1,0,-1,-1,0,1,0,0,0,0,-1,-1,0,1,0,
  1,0,0,-1,-1,0,1,0,1,1,0,-1,-1,0,1,0,
  0,-1,1,-1,-1,0,1,0,1,0,1,-1,-1,0,1,0,
  0,1,1,-1,-1,0,1,0,-1,-1,-1,0,-1,0,1,0,
  1,-1,-1,0,-1,0,1,0,0,0,-1,0,-1,0,1,0,
  -1,1,-1,0,-1,0,1,0,1,1,-1,0,-1,0,1,0,
  0,-1,0,0,-1,0,1,0,-1,0,0,0,-1,0,1,0,
  0,0,0,0,-1,0,1,0,1,0,0,0,-1,0,1,0,
  0,1,0,0,-1,0,1,0,1,1,0,0,-1,0,1,0,
  -1,-1,1,0,-1,0,1,0,1,-1,1,0,-1,0,1,0,
  0,0,1,0,-1,0,1,0,-1,0,-1,1,-1,0,1,0,
  0,0,-1,1,-1,0,1,0,0,1,-1,1,-1,0,1,0,
  -1,-1,0,1,-1,0,1,0,1,-1,0,1,-1,0,1,0,
  -1,0,0,1,-1,0,1,0,0,0,0,1,-1,0,1,0,
  1,0,0,1,-1,0,1,0,-1,1,0,1,-1,0,1,0,
  1,1,0,1,-1,0,1,0,0,-1,1,1,-1,0,1,0,
  -1,0,1,1,-1,0,1,0,0,1,1,1,-1,0,1,0,
  0,0,-1,-1,0,0,1,0,-1,1,-1,-1,0,0,1,0,
  1,1,-1,-1,0,0,1,0,0,-1,0,-1,0,0,1,0,
  0,0,0,-1,0,0,1,0,1,0,0,-1,0,0,1,0,
  0,1,0,-1,0,0,1,0,-1,0,-1,0,0,0,1,0,
  0,0,-1,0,0,0,1,0,1,0,-1,0,0,0,1,0,
  0,1,-1,0,0,0,1,0,-1,-1,0,0,0,0,1,0,
  0,-1,0,0,0,0,1,0,-1,0,0,0,0,0,1,0,
  0,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,
  0,1,0,0,0,0,1,0,0,-1,1,0,0,0,1,0,
  -1,0,1,0,0,0,1,0,0,0,1,0,0,0,1,0,
  1,0,1,0,0,0,1,0,0,1,1,0,0,0,1,0,
  1,0,-1,1,0,0,1,0,0,1,-1,1,0,0,1,0,
  1,1,-1,1,0,0,1,0,0,-1,0,1,0,0,1,0,
  0,0,0,1,0,0,1,0,1,0,0,1,0,0,1,0,
  0,1,0,1,0,0,1,0,1,1,0,1,0,0,1,0,
  1,-1,1,1,0,0,1,0,0,0,1,1,0,0,1,0,
  1,0,1,1,0,0,1,0,-1,1,1,1,0,0,1,0,
  1,-1,-1,-1,1,0,1,0,0,1,-1,-1,1,0,1,0,
  0,0,0,-1,1,0,1,0,-1,-1,1,-1,1,0,1,0,
  1,0,1,-1,1,0,1,0,-1,1,1,-1,1,0,1,0,
  0,1,1,-1,1,0,1,0,-1,-1,-1,0,1,0,1,0,
  0,0,-1,0,1,0,1,0,-1,1,-1,0,1,0,1,0,
  1,1,-1,0,1,0,1,0,0,-1,0,0,1,0,1,0,
  -1,0,0,0,1,0,1,0,0,0,0,0,1,0,1,0,
  1,0,0,0,1,0,1,0,-1,1,0,0,1,0,1,0,
  1,1,0,0,1,0,1,0,-1,-1,1,0,1,0,1,0,
  0,0,1,0,1,0,1,0,-1,1,1,0,1,0,1,0,
  -1,-1,-1,1,1,0,1,0,1,-1,-1,1,1,0,1,0,
  0,0,-1,1,1,0,1,0,1,1,-1,1,1,0,1,0,
  -1,0,0,1,1,0,1,0,1,0,0,1,1,0,1,0,
  -1,1,0,1,1,0,1,0,0,1,0,1,1,0,1,0,
  -1,-1,1,1,1,0,1,0,-1,0,1,1,1,0,1,0,
  1,0,1,1,1,0,1,0,1,1,1,1,1,0,1,0,
  1,0,0,-1,-1,1,1,0,0,1,0,-1,-1,1,1,0,
  0,0,1,-1,-1,1,1,0,0,-1,-1,0,-1,1,1,0,
  1,-1,0,0,-1,1,1,0,0,0,0,0,-1,1,1,0,
  1,1,0,0,-1,1,1,0,0,-1,1,0,-1,1,1,0,
  0,1,1,0,-1,1,1,0,0,0,-1,1,-1,1,1,0,
  0,-1,0,1,-1,1,1,0,-1,1,0,1,-1,1,1,0,
  1,0,1,1,-1,1,1,0,0,-1,-1,-1,0,1,1,0,
  -1,0,-1,-1,0,1,1,0,-1,-1,0,-1,0,1,1,0,
  0,0,0,-1,0,1,1,0,0,-1,1,-1,0,1,1,0,
  -1,0,1,-1,0,1,1,0,1,0,1,-1,0,1,1,0,
  0,1,1,-1,0,1,1,0,-1,-1,-1,0,0,1,1,0,
  0,-1,-1,0,0,1,1,0,0,0,-1,0,0,1,1,0,
  1,0,-1,0,0,1,1,0,-1,1,-1,0,0,1,1,0,
  0,-1,0,0,0,1,1,0,-1,0,0,0,0,1,1,0,
  0,0,0,0,0,1,1,0,1,0,0,0,0,1,1,0,
  0,1,0,0,0,1,1,0,-1,-1,1,0,0,1,1,0,
  0,0,1,0,0,1,1,0,1,1,1,0,0,1,1,0,
  1,-1,-1,1,0,1,1,0,-1,0,-1,1,0,1,1,0,
  1,1,-1,1,0,1,1,0,0,0,0,1,0,1,1,0,
  0,-1,1,1,0,1,1,0,-1,0,1,1,0,1,1,0,
  0,0,1,1,0,1,1,0,0,1,1,1,0,1,1,0,
  0,-1,0,-1,1,1,1,0,1,0,0,-1,1,1,1,0,
  -1,1,0,-1,1,1,1,0,0,-1,-1,0,1,1,1,0,
  -1,0,-1,0,1,1,1,0,0,1,-1,0,1,1,1,0,
  -1,-1,0,0,1,1,1,0,0,0,0,0,1,1,1,0,
  -1,1,0,0,1,1,1,0,1,1,0,0,1,1,1,0,
  -1,0,1,0,1,1,1,0,0,0,1,0,1,1,1,0,
  0,1,1,0,1,1,1,0,1,0,-1,1,1,1,1,0,
  -1,0,0,1,1,1,1,0,-1,1,0,1,1,1,1,0,
  1,1,0,1,1,1,1,0,1,0,1,1,1,1,1,0,
  -1,-1,-1,-1,-1,-1,-1,1,1,-1,-1,-1,-1,-1,-1,1,
  -1,1,-1,-1,-1,-1,-1,1,1,1,-1,-1,-1,-1,-1,1,
  -1,-1,1,-1,-1,-1,-1,1,1,-1,1,-1,-1,-1,-1,1,
  -1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1,1,
  0,0,-1,0,-1,-1,-1,1,-1,-1,0,0,-1,-1,-1,1,
  0,-1,0,0,-1,-1,-1,1,-1,0,0,0,-1,-1,-1,1,
  1,0,0,0,-1,-1,-1,1,0,1,0,0,-1,-1,-1,1,
  0,0,1,0,-1,-1,-1,1,-1,-1,-1,1,-1,-1,-1,1,
  1,-1,-1,1,-1,-1,-1,1,-1,1,-1,1,-1,-1,-1,1,
  1,1,-1,1,-1,-1,-1,1,0,0,0,1,-1,-1,-1,1,
  -1,-1,1,1,-1,-1,-1,1,1,-1,1,1,-1,-1,-1,1,
  -1,1,1,1,-1,-1,-1,1,1,1,1,1,-1,-1,-1,1,
  0,0,-1,-1,0,-1,-1,1,0,-1,0,-1,0,-1,-1,1,
  -1,0,0,-1,0,-1,-1,1,1,0,0,-1,0,-1,-1,1,
  0,1,0,-1,0,-1,-1,1,0,0,1,-1,0,-1,-1,1,
  0,-1,-1,0,0,-1,-1,1,-1,0,-1,0,0,-1,-1,1,
  0,1,-1,0,0,-1,-1,1,-1,-1,0,0,0,-1,-1,1,
  1,-1,0,0,0,-1,-1,1,0,0,0,0,0,-1,-1,1,
  1,0,0,0,0,-1,-1,1,-1,1,0,0,0,-1,-1,1,
  0,1,0,0,0,-1,-1,1,-1,0,1,0,0,-1,-1,1,
  1,0,1,0,0,-1,-1,1,0,1,1,0,0,-1,-1,1,
  0,0,-1,1,0,-1,-1,1,0,1,-1,1,0,-1,-1,1,
  -1,0,0,1,0,-1,-1,1,1,0,0,1,0,-1,-1,1,
  0,1,0,1,0,-1,-1,1,0,0,1,1,0,-1,-1,1,
  -1,-1,-1,-1,1,-1,-1,1,1,-1,-1,-1,1,-1,-1,1,
  -1,1,-1,-1,1,-1,-1,1,1,1,-1,-1,1,-1,-1,1,
  0,0,0,-1,1,-1,-1,1,-1,-1,1,-1,1,-1,-1,1,
  1,-1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,
  1,1,1,-1,1,-1,-1,1,0,-1,0,0,1,-1,-1,1,
  -1,0,0,0,1,-1,-1,1,0,1,0,0,1,-1,-1,1,
  0,0,1,0,1,-1,-1,1,-1,-1,-1,1,1,-1,-1,1,
  1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,-1,-1,1,
  1,1,-1,1,1,-1,-1,1,0,0,0,1,1,-1,-1,1,
  -1,-1,1,1,1,-1,-1,1,1,-1,1,1,1,-1,-1,1,
  -1,1,1,1,1,-1,-1,1,1,1,1,1,1,-1,-1,1,
  -1,0,0,-1,-1,0,-1,1,0,1,0,-1,-1,0,-1,1,
  0,-1,-1,0,-1,0,-1,1,-1,0,-1,0,-1,0,-1,1,
  0,-1,0,0,-1,0,-1,1,0,0,0,0,-1,0,-1,1,
  1,1,0,0,-1,0,-1,1,0,-1,1,0,-1,0,-1,1,
  -1,0,1,0,-1,0,-1,1,0,1,1,0,-1,0,-1,1,
  -1,0,0,1,-1,0,-1,1,0,1,0,1,-1,0,-1,1,
  0,-1,-1,-1,0,0,-1,1,0,1,-1,-1,0,0,-1,1,
  1,-1,0,-1,0,0,-1,1,0,0,0,-1,0,0,-1,1,
  1,1,0,-1,0,0,-1,1,1,0,1,-1,0,0,-1,1,
  0,1,1,-1,0,0,-1,1,-1,-1,-1,0,0,0,-1,1,
  0,-1,-1,0,0,0,-1,1,0,0,-1,0,0,0,-1,1,
  -1,1,-1,0,0,0,-1,1,0,-1,0,0,0,0,-1,1,
  -1,0,0,0,0,0,-1,1,0,0,0,0,0,0,-1,1,
  1,0,0,0,0,0,-1,1,0,1,0,0,0,0,-1,1,
  1,1,0,0,0,0,-1,1,0,0,1,0,0,0,-1,1,
  1,0,1,0,0,0,-1,1,-1,1,1,0,0,0,-1,1,
  1,1,1,0,0,0,-1,1,0,-1,-1,1,0,0,-1,1,
  -1,0,-1,1,0,0,-1,1,1,0,-1,1,0,0,-1,1,
  0,1,-1,1,0,0,-1,1,-1,-1,0,1,0,0,-1,1,
  1,-1,0,1,0,0,-1,1,0,0,0,1,0,0,-1,1,
  -1,1,0,1,0,0,-1,1,1,0,1,1,0,0,-1,1,
  0,-1,0,-1,1,0,-1,1,1,0,0,-1,1,0,-1,1,
  0,1,0,-1,1,0,-1,1,0,0,1,-1,1,0,-1,1,
  0,-1,-1,0,1,0,-1,1,-1,0,-1,0,1,0,-1,1,
  0,1,-1,0,1,0,-1,1,1,1,-1,0,1,0,-1,1,
  -1,-1,0,0,1,0,-1,1,0,0,0,0,1,0,-1,1,
  0,1,0,0,1,0,-1,1,1,1,0,0,1,0,-1,1,
  0,-1,1,0,1,0,-1,1,1,0,1,0,1,0,-1,1,
  1,1,1,0,1,0,-1,1,0,0,-1,1,1,0,-1,1,
  0,-1,0,1,1,0,-1,1,1,1,0,1,1,0,-1,1,
  -1,0,1,1,1,0,-1,1,-1,-1,-1,-1,-1,1,-1,1,
  1,-1,-1,-1,-1,1,-1,1,-1,1,-1,-1,-1,1,-1,1,
  1,1,-1,-1,-1,1,-1,1,0,0,0,-1,-1,1,-1,1,
  -1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,
  -1,1,1,-1,-1,1,-1,1,1,1,1,-1,-1,1,-1,1,
  0,-1,-1,0,-1,1,-1,1,0,0,-1,0,-1,1,-1,1,
  0,-1,0,0,-1,1,-1,1,-1,0,0,0,-1,1,-1,1,
  0,1,0,0,-1,1,-1,1,0,0,1,0,-1,1,-1,1,
  0,1,1,0,-1,1,-1,1,-1,-1,-1,1,-1,1,-1,1,
  1,-1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,
  1,1,-1,1,-1,1,-1,1,0,0,0,1,-1,1,-1,1,
  -1,-1,1,1,-1,1,-1,1,1,-1,1,1,-1,1,-1,1,
  -1,1,1,1,-1,1,-1,1,1,1,1,1,-1,1,-1,1,
  0,0,-1,-1,0,1,-1,1,1,0,-1,-1,0,1,-1,1,
  0,-1,0,-1,0,1,-1,1,-1,0,0,-1,0,1,-1,1,
  1,0,0,-1,0,1,-1,1,0,0,1,-1,0,1,-1,1,
  0,-1,-1,0,0,1,-1,1,-1,0,-1,0,0,1,-1,1,
  1,0,-1,0,0,1,-1,1,0,1,-1,0,0,1,-1,1,
  -1,-1,0,0,0,1,-1,1,1,-1,0,0,0,1,-1,1,
  0,0,0,0,0,1,-1,1,1,1,0,0,0,1,-1,1,
  0,-1,1,0,0,1,-1,1,-1,0,1,0,0,1,-1,1,
  0,0,-1,1,0,1,-1,1,1,0,0,1,0,1,-1,1,
  0,1,0,1,0,1,-1,1,0,0,1,1,0,1,-1,1,
  -1,-1,-1,-1,1,1,-1,1,1,-1,-1,-1,1,1,-1,1,
  -1,1,-1,-1,1,1,-1,1,1,1,-1,-1,1,1,-1,1,
  0,0,0,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,
  1,-1,1,-1,1,1,-1,1,-1,1,1,-1,1,1,-1,1,
  1,1,1,-1,1,1,-1,1,0,0,-1,0,1,1,-1,1,
  0,-1,0,0,1,1,-1,1,-1,0,0,0,1,1,-1,1,
  1,0,0,0,1,1,-1,1,-1,-1,-1,1,1,1,-1,1,
  1,-1,-1,1,1,1,-1,1,-1,1,-1,1,1,1,-1,1,
  1,1,-1,1,1,1,-1,1,0,0,0,1,1,1,-1,1,
  -1,-1,1,1,1,1,-1,1,1,-1,1,1,1,1,-1,1,
  -1,1,1,1,1,1,-1,1,1,1,1,1,1,1,-1,1,
  0,0,-1,-1,-1,-1,0,1,0,-1,0,-1,-1,-1,0,1,
  1,0,0,-1,-1,-1,0,1,-1,1,0,-1,-1,-1,0,1,
  0,1,0,-1,-1,-1,0,1,0,0,1,-1,-1,-1,0,1,
  0,-1,-1,0,-1,-1,0,1,1,0,-1,0,-1,-1,0,1,
  0,1,-1,0,-1,-1,0,1,0,0,0,0,-1,-1,0,1,
  -1,1,0,0,-1,-1,0,1,1,1,0,0,-1,-1,0,1,
  0,1,1,0,-1,-1,0,1,1,1,1,0,-1,-1,0,1,
  0,0,-1,1,-1,-1,0,1,0,-1,0,1,-1,-1,0,1,
  -1,0,0,1,-1,-1,0,1,1,0,0,1,-1,-1,0,1,
  0,1,0,1,-1,-1,0,1,0,0,1,1,-1,-1,0,1,
  0,-1,-1,-1,0,-1,0,1,-1,0,-1,-1,0,-1,0,1,
  1,0,-1,-1,0,-1,0,1,0,1,-1,-1,0,-1,0,1,
  -1,-1,0,-1,0,-1,0,1,0,0,0,-1,0,-1,0,1,
  -1,1,0,-1,0,-1,0,1,1,1,0,-1,0,-1,0,1,
  0,-1,1,-1,0,-1,0,1,-1,0,1,-1,0,-1,0,1,
  1,0,1,-1,0,-1,0,1,0,1,1,-1,0,-1,0,1,
  -1,-1,-1,0,0,-1,0,1,0,0,-1,0,0,-1,0,1,
  -1,-1,0,0,0,-1,0,1,0,-1,0,0,0,-1,0,1,
  -1,0,0,0,0,-1,0,1,0,0,0,0,0,-1,0,1,
  1,0,0,0,0,-1,0,1,0,1,0,0,0,-1,0,1,
  1,-1,1,0,0,-1,0,1,0,0,1,0,0,-1,0,1,
  -1,0,-1,1,0,-1,0,1,1,0,-1,1,0,-1,0,1,
  1,-1,0,1,0,-1,0,1,0,0,0,1,0,-1,0,1,
  -1,1,0,1,0,-1,0,1,0,-1,1,1,0,-1,0,1,
  -1,0,1,1,0,-1,0,1,1,0,1,1,0,-1,0,1,
  0,1,1,1,0,-1,0,1,0,0,-1,-1,1,-1,0,1,
  0,-1,0,-1,1,-1,0,1,-1,0,0,-1,1,-1,0,1,
  0,1,0,-1,1,-1,0,1,0,0,1,-1,1,-1,0,1,
  -1,0,-1,0,1,-1,0,1,1,0,-1,0,1,-1,0,1,
  0,1,-1,0,1,-1,0,1,-1,-1,0,0,1,-1,0,1,
  1,-1,0,0,1,-1,0,1,0,0,0,0,1,-1,0,1,
  -1,1,0,0,1,-1,0,1,1,0,1,0,1,-1,0,1,
  0,1,1,0,1,-1,0,1,0,0,-1,1,1,-1,0,1,
  -1,0,0,1,1,-1,0,1,1,0,0,1,1,-1,0,1,
  0,1,1,1,1,-1,0,1,0,-1,-1,-1,-1,0,0,1,
  -1,0,-1,-1,-1,0,0,1,1,0,-1,-1,-1,0,0,1,
  -1,-1,0,-1,-1,0,0,1,0,0,0,-1,-1,0,0,1,
  -1,1,0,-1,-1,0,0,1,1,0,1,-1,-1,0,0,1,
  -1,-1,-1,0,-1,0,0,1,1,1,-1,0,-1,0,0,1,
  0,-1,0,0,-1,0,0,1,-1,0,0,0,-1,0,0,1,
  0,0,0,0,-1,0,0,1,1,0,0,0,-1,0,0,1,
  -1,1,0,0,-1,0,0,1,0,1,0,0,-1,0,0,1,
  -1,-1,1,0,-1,0,0,1,0,-1,1,0,-1,0,0,1,
  1,-1,1,0,-1,0,0,1,0,0,1,0,-1,0,0,1,
  -1,0,-1,1,-1,0,0,1,1,0,-1,1,-1,0,0,1,
  1,-1,0,1,-1,0,0,1,-1,0,0,1,-1,0,0,1,
  0,0,0,1,-1,0,0,1,-1,1,0,1,-1,0,0,1,
  0,-1,1,1,-1,0,0,1,0,1,1,1,-1,0,0,1,
  -1,-1,-1,-1,0,0,0,1,0,0,-1,-1,0,0,0,1,
  -1,1,-1,-1,0,0,0,1,1,1,-1,-1,0,0,0,1,
  -1,-1,0,-1,0,0,0,1,0,-1,0,-1,0,0,0,1,
  -1,0,0,-1,0,0,0,1,0,0,0,-1,0,0,0,1,
  1,0,0,-1,0,0,0,1,0,1,0,-1,0,0,0,1,
  0,-1,1,-1,0,0,0,1,0,0,1,-1,0,0,0,1,
  0,1,1,-1,0,0,0,1,1,1,1,-1,0,0,0,1,
  0,-1,-1,0,0,0,0,1,-1,0,-1,0,0,0,0,1,
  0,0,-1,0,0,0,0,1,1,0,-1,0,0,0,0,1,
  0,1,-1,0,0,0,0,1,-1,-1,0,0,0,0,0,1,
  0,-1,0,0,0,0,0,1,1,-1,0,0,0,0,0,1,
  -1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,
  1,0,0,0,0,0,0,1,-1,1,0,0,0,0,0,1,
  0,1,0,0,0,0,0,1,1,1,0,0,0,0,0,1,
  0,-1,1,0,0,0,0,1,-1,0,1,0,0,0,0,1,
  0,0,1,0,0,0,0,1,1,0,1,0,0,0,0,1,
  0,1,1,0,0,0,0,1,0,-1,-1,1,0,0,0,1,
  0,0,-1,1,0,0,0,1,-1,1,-1,1,0,0,0,1,
  0,-1,0,1,0,0,0,1,1,-1,0,1,0,0,0,1,
  -1,0,0,1,0,0,0,1,0,0,0,1,0,0,0,1,
  1,0,0,1,0,0,0,1,0,1,0,1,0,0,0,1,
  1,1,0,1,0,0,0,1,-1,-1,1,1,0,0,0,1,
  1,-1,1,1,0,0,0,1,0,0,1,1,0,0,0,1,
  -1,1,1,1,0,0,0,1,1,1,1,1,0,0,0,1,
  0,-1,-1,-1,1,0,0,1,-1,0,-1,-1,1,0,0,1,
  -1,-1,0,-1,1,0,0,1,0,0,0,-1,1,0,0,1,
  0,1,0,-1,1,0,0,1,-1,-1,1,-1,1,0,0,1,
  1,0,1,-1,1,0,0,1,0,1,1,-1,1,0,0,1,
  0,0,-1,0,1,0,0,1,-1,1,-1,0,1,0,0,1,
  0,1,-1,0,1,0,0,1,0,-1,0,0,1,0,0,1,
  1,-1,0,0,1,0,0,1,0,0,0,0,1,0,0,1,
  1,0,0,0,1,0,0,1,0,1,0,0,1,0,0,1,
  0,0,1,0,1,0,0,1,-1,1,1,0,1,0,0,1,
  1,-1,-1,1,1,0,0,1,-1,0,-1,1,1,0,0,1,
  0,1,-1,1,1,0,0,1,1,1,-1,1,1,0,0,1,
  1,-1,0,1,1,0,0,1,-1,0,0,1,1,0,0,1,
  0,0,0,1,1,0,0,1,-1,0,1,1,1,0,0,1,
  1,0,1,1,1,0,0,1,0,1,1,1,1,0,0,1,
  0,0,-1,-1,-1,1,0,1,1,0,0,-1,-1,1,0,1,
  0,1,0,-1,-1,1,0,1,0,0,1,-1,-1,1,0,1,
  0,-1,-1,0,-1,1,0,1,1,0,-1,0,-1,1,0,1,
  -1,-1,0,0,-1,1,0,1,1,-1,0,0,-1,1,0,1,
  0,0,0,0,-1,1,0,1,1,0,0,0,-1,1,0,1,
  1,1,0,0,-1,1,0,1,-1,0,1,0,-1,1,0,1,
  0,0,1,0,-1,1,0,1,0,0,-1,1,-1,1,0,1,
  0,-1,0,1,-1,1,0,1,1,0,0,1,-1,1,0,1,
  0,1,0,1,-1,1,0,1,0,0,1,1,-1,1,0,1,
  -1,0,-1,-1,0,1,0,1,1,0,-1,-1,0,1,0,1,
  0,1,-1,-1,0,1,0,1,-1,-1,0,-1,0,1,0,1,
  1,-1,0,-1,0,1,0,1,0,0,0,-1,0,1,0,1,
  -1,1,0,-1,0,1,0,1,1,1,0,-1,0,1,0,1,
  -1,-1,1,-1,0,1,0,1,0,-1,1,-1,0,1,0,1,
  -1,0,1,-1,0,1,0,1,1,0,1,-1,0,1,0,1,
  -1,-1,-1,0,0,1,0,1,1,-1,-1,0,0,1,0,1,
  0,0,-1,0,0,1,0,1,-1,1,-1,0,0,1,0,1,
  1,1,-1,0,0,1,0,1,0,-1,0,0,0,1,0,1,
  -1,0,0,0,0,1,0,1,0,0,0,0,0,1,0,1,
  1,0,0,0,0,1,0,1,0,1,0,0,0,1,0,1,
  1,-1,1,0,0,1,0,1,0,0,1,0,0,1,0,1,
  1,0,1,0,0,1,0,1,1,1,1,0,0,1,0,1,
  0,-1,-1,1,0,1,0,1,-1,0,-1,1,0,1,0,1,
  -1,-1,0,1,0,1,0,1,1,-1,0,1,0,1,0,1,
  0,0,0,1,0,1,0,1,1,1,0,1,0,1,0,1,
  0,-1,1,1,0,1,0,1,1,0,1,1,0,1,0,1,
  0,0,-1,-1,1,1,0,1,0,0,0,-1,1,1,0,1,
  0,0,1,-1,1,1,0,1,-1,0,-1,0,1,1,0,1,
  1,0,-1,0,1,1,0,1,0,1,-1,0,1,1,0,1,
  -1,-1,0,0,1,1,0,1,0,0,0,0,1,1,0,1,
  -1,1,0,0,1,1,0,1,0,-1,1,0,1,1,0,1,
  0,0,-1,1,1,1,0,1,0,-1,0,1,1,1,0,1,
  -1,0,0,1,1,1,0,1,0,0,0,1,1,1,0,1,
  1,0,0,1,1,1,0,1,-1,-1,-1,-1,-1,-1,1,1,
  1,-1,-1,-1,-1,-1,1,1,-1,1,-1,-1,-1,-1,1,1,
  1,1,-1,-1,-1,-1,1,1,0,0,0,-1,-1,-1,1,1,
  -1,-1,1,-1,-1,-1,1,1,1,-1,1,-1,-1,-1,1,1,
  -1,1,1,-1,-1,-1,1,1,1,1,1,-1,-1,-1,1,1,
  0,0,-1,0,-1,-1,1,1,0,-1,0,0,-1,-1,1,1,
  -1,0,0,0,-1,-1,1,1,1,0,0,0,-1,-1,1,1,
  0,1,0,0,-1,-1,1,1,-1,-1,-1,1,-1,-1,1,1,
  1,-1,-1,1,-1,-1,1,1,-1,1,-1,1,-1,-1,1,1,
  1,1,-1,1,-1,-1,1,1,0,0,0,1,-1,-1,1,1,
  -1,-1,1,1,-1,-1,1,1,1,-1,1,1,-1,-1,1,1,
  -1,1,1,1,-1,-1,1,1,1,1,1,1,-1,-1,1,1,
  0,0,-1,-1,0,-1,1,1,0,1,-1,-1,0,-1,1,1,
  0,-1,0,-1,0,-1,1,1,-1,0,0,-1,0,-1,1,1,
  1,0,0,-1,0,-1,1,1,0,1,0,-1,0,-1,1,1,
  1,1,0,-1,0,-1,1,1,1,0,-1,0,0,-1,1,1,
  0,1,-1,0,0,-1,1,1,0,-1,0,0,0,-1,1,1,
  0,0,0,0,0,-1,1,1,-1,1,0,0,0,-1,1,1,
  1,1,0,0,0,-1,1,1,0,-1,1,0,0,-1,1,1,
  -1,0,1,0,0,-1,1,1,0,0,-1,1,0,-1,1,1,
  -1,-1,0,1,0,-1,1,1,1,-1,0,1,0,-1,1,1,
  1,0,0,1,0,-1,1,1,0,1,0,1,0,-1,1,1,
  1,-1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,1,
  1,1,-1,-1,1,-1,1,1,-1,-1,0,-1,1,-1,1,1,
  0,1,0,-1,1,-1,1,1,1,-1,1,-1,1,-1,1,1,
  -1,1,1,-1,1,-1,1,1,1,1,1,-1,1,-1,1,1,
  0,0,-1,0,1,-1,1,1,0,-1,0,0,1,-1,1,1,
  1,0,0,0,1,-1,1,1,0,1,0,0,1,-1,1,1,
  0,0,1,0,1,-1,1,1,-1,-1,-1,1,1,-1,1,1,
  1,-1,-1,1,1,-1,1,1,-1,1,-1,1,1,-1,1,1,
  1,1,-1,1,1,-1,1,1,0,0,0,1,1,-1,1,1,
  -1,-1,1,1,1,-1,1,1,1,-1,1,1,1,-1,1,1,
  -1,1,1,1,1,-1,1,1,1,1,1,1,1,-1,1,1,
  0,1,0,-1,-1,0,1,1,0,0,1,-1,-1,0,1,1,
  0,-1,-1,0,-1,0,1,1,-1,0,-1,0,-1,0,1,1,
  -1,-1,0,0,-1,0,1,1,-1,0,0,0,-1,0,1,1,
  0,0,0,0,-1,0,1,1,-1,1,0,0,-1,0,1,1,
  1,1,0,0,-1,0,1,1,0,-1,1,0,-1,0,1,1,
  0,0,1,0,-1,0,1,1,1,0,1,0,-1,0,1,1,
  -1,1,1,0,-1,0,1,1,0,1,1,0,-1,0,1,1,
  0,0,-1,1,-1,0,1,1,1,0,-1,-1,0,0,1,1,
  0,1,-1,-1,0,0,1,1,-1,-1,0,-1,0,0,1,1,
  1,-1,0,-1,0,0,1,1,0,0,0,-1,0,0,1,1,
  -1,1,0,-1,0,0,1,1,1,0,1,-1,0,0,1,1,
  0,1,1,-1,0,0,1,1,1,-1,-1,0,0,0,1,1,
  0,0,-1,0,0,0,1,1,0,-1,0,0,0,0,1,1,
  -1,0,0,0,0,0,1,1,0,0,0,0,0,0,1,1,
  1,0,0,0,0,0,1,1,0,1,0,0,0,0,1,1,
  0,0,1,0,0,0,1,1,1,1,1,0,0,0,1,1,
  0,-1,-1,1,0,0,1,1,-1,0,-1,1,0,0,1,1,
  0,0,-1,1,0,0,1,1,1,0,-1,1,0,0,1,1,
  0,1,-1,1,0,0,1,1,1,-1,0,1,0,0,1,1,
  0,0,0,1,0,0,1,1,-1,1,0,1,0,0,1,1,
  0,0,-1,-1,1,0,1,1,0,-1,0,-1,1,0,1,1,
  1,0,0,-1,1,0,1,1,1,1,0,-1,1,0,1,1,
  0,-1,1,-1,1,0,1,1,0,0,1,-1,1,0,1,1,
  -1,0,-1,0,1,0,1,1,1,0,-1,0,1,0,1,1,
  1,1,-1,0,1,0,1,1,1,-1,0,0,1,0,1,1,
  0,0,0,0,1,0,1,1,1,0,0,0,1,0,1,1,
  -1,1,0,0,1,0,1,1,-1,-1,1,0,1,0,1,1,
  1,-1,1,0,1,0,1,1,1,0,-1,1,1,0,1,1,
  -1,-1,0,1,1,0,1,1,0,0,0,1,1,0,1,1,
  1,0,0,1,1,0,1,1,0,1,0,1,1,0,1,1,
  0,-1,1,1,1,0,1,1,-1,0,1,1,1,0,1,1,
  1,0,1,1,1,0,1,1,-1,-1,-1,-1,-1,1,1,1,
  1,-1,-1,-1,-1,1,1,1,-1,1,-1,-1,-1,1,1,1,
  1,1,-1,-1,-1,1,1,1,-1,-1,1,-1,-1,1,1,1,
  1,-1,1,-1,-1,1,1,1,-1,1,1,-1,-1,1,1,1,
  1,1,1,-1,-1,1,1,1,0,-1,0,0,-1,1,1,1,
  -1,0,0,0,-1,1,1,1,1,0,0,0,-1,1,1,1,
  0,1,0,0,-1,1,1,1,-1,-1,-1,1,-1,1,1,1,
  1,-1,-1,1,-1,1,1,1,-1,1,-1,1,-1,1,1,1,
  1,1,-1,1,-1,1,1,1,0,0,0,1,-1,1,1,1,
  -1,-1,1,1,-1,1,1,1,1,-1,1,1,-1,1,1,1,
  -1,1,1,1,-1,1,1,1,1,1,1,1,-1,1,1,1,
  0,0,-1,-1,0,1,1,1,-1,0,0,-1,0,1,1,1,
  0,1,0,-1,0,1,1,1,0,-1,1,-1,0,1,1,1,
  0,0,1,-1,0,1,1,1,0,-1,-1,0,0,1,1,1,
  -1,-1,0,0,0,1,1,1,0,0,0,0,0,1,1,1,
  1,1,0,0,0,1,1,1,0,-1,1,0,0,1,1,1,
  1,0,1,0,0,1,1,1,0,1,1,0,0,1,1,1,
  -1,-1,0,1,0,1,1,1,1,0,0,1,0,1,1,1,
  -1,-1,-1,-1,1,1,1,1,1,-1,-1,-1,1,1,1,1,
  -1,1,-1,-1,1,1,1,1,1,1,-1,-1,1,1,1,1,
  -1,-1,1,-1,1,1,1,1,1,-1,1,-1,1,1,1,1,
  -1,1,1,-1,1,1,1,1,1,1,1,-1,1,1,1,1,
  0,-1,0,0,1,1,1,1,-1,0,0,0,1,1,1,1,
  1,0,0,0,1,1,1,1,-1,-1,-1,1,1,1,1,1,
  1,-1,-1,1,1,1,1,1,-1,1,-1,1,1,1,1,1,
  1,1,-1,1,1,1,1,1,0,0,0,1,1,1,1,1,
  -1,-1,1,1,1,1,1,1,1,-1,1,1,1,1,1,1,
  -1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
};

/* GGML IQ1_S: 256 values per 50 bytes (type 19).
 * Layout: d(fp16) qs[32] qh[16]. Each 32-value sub-block: dl from qh high bits,
 * delta sign from qh[ib]&0x8000, 4 grids of 8 values selected by qs + qh bits. */
static int ku_dequant_iq1_s(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    const uint8_t  *qs = raw + 2;
    const uint16_t *qh = (const uint16_t *)(raw + 34);
    for (int ib = 0; ib < 8; ib++) {
        float dl = d * (float)(2*((qh[ib] >> 12) & 7) + 1);
        float delta = (qh[ib] & 0x8000) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; l++) {
            int idx = qs[l] | (((qh[ib] >> (3*l)) & 7) << 8);
            const int8_t *g = ku_iq1s_grid + idx * 8;
            for (int j = 0; j < 8; j++) out[ib*32 + l*8 + j] = dl * ((float)g[j] + delta);
        }
        qs += 4;
    }
    return 256;
}

/* Tables verbatim from ggml/src/ggml-common.h (MIT), see LICENSE.ggml. */
static const uint8_t ku_kmask_iq2xs[8] = {
    1, 2, 4, 8, 16, 32, 64, 128
};
static const uint8_t ku_ksigns_iq2xs[128] = {
    0, 129, 130, 3,
    132, 5, 6, 135,
    136, 9, 10, 139,
    12, 141, 142, 15,
    144, 17, 18, 147,
    20, 149, 150, 23,
    24, 153, 154, 27,
    156, 29, 30, 159,
    160, 33, 34, 163,
    36, 165, 166, 39,
    40, 169, 170, 43,
    172, 45, 46, 175,
    48, 177, 178, 51,
    180, 53, 54, 183,
    184, 57, 58, 187,
    60, 189, 190, 63,
    192, 65, 66, 195,
    68, 197, 198, 71,
    72, 201, 202, 75,
    204, 77, 78, 207,
    80, 209, 210, 83,
    212, 85, 86, 215,
    216, 89, 90, 219,
    92, 221, 222, 95,
    96, 225, 226, 99,
    228, 101, 102, 231,
    232, 105, 106, 235,
    108, 237, 238, 111,
    240, 113, 114, 243,
    116, 245, 246, 119,
    120, 249, 250, 123,
    252, 125, 126, 255
};
static const uint64_t ku_iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908
};
static const uint64_t ku_iq2xs_grid[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919,
    0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919,
    0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819,
    0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808,
    0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b,
    0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908,
    0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808,
    0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908,
    0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908,
    0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808,
    0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819,
    0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908,
    0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b,
    0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919,
    0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819,
    0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b,
    0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808,
    0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808,
    0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808,
    0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908,
    0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808,
    0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819,
    0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908,
    0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908,
    0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08,
    0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b,
    0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808,
    0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b,
    0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b,
    0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08,
    0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808,
    0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819,
    0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808,
    0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819,
    0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908,
    0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b,
    0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908,
    0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808,
    0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819,
    0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808,
    0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819,
    0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08,
    0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19,
    0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808,
    0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b,
    0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b,
    0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08,
    0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808,
    0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808,
    0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08,
    0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19,
    0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919,
    0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08,
    0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908,
    0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908,
    0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b,
    0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808,
    0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08,
    0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b,
    0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b,
    0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b
};
static const int8_t ku_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/* ---- qwen4exp compatibility dequants, ported from ggml-quants.c (MIT). ---- */

/* Q5_K: 256 values per 176 bytes: d(fp16) dmin(fp16) scales[12] qh[32] qs[128]. */
static int ku_dequant_q5_k(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    const uint8_t *sc = raw + 4;
    const uint8_t *qh = raw + 16;
    const uint8_t *ql = raw + 48;
    float d  = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    float dm = ku_fp16_to_fp32(((const uint16_t *)(raw + 2))[0]);
    int is = 0;
    unsigned u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        int s1, m1, s2, m2;
        ku_get_scale_min_k4(is + 0, sc, &s1, &m1);
        ku_get_scale_min_k4(is + 1, sc, &s2, &m2);
        float d1 = d * (float)s1, m1f = dm * (float)m1;
        float d2 = d * (float)s2, m2f = dm * (float)m2;
        for (int l = 0; l < 32; ++l) out[j + l]      = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1f;
        for (int l = 0; l < 32; ++l) out[j + 32 + l] = d2 * (float)((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2f;
        ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
    }
    return 256;
}

/* IQ2_XXS: 256 values per 66 bytes: d(fp16) qs[32] u16. 2.0625 bpw. */
static int ku_dequant_iq2_xxs(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    const uint8_t *qs = raw + 2;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32[2];
        memcpy(aux32, qs + 4 * ib32, 8);
        const uint8_t *aux8 = (const uint8_t *)aux32;
        float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid = (const uint8_t *)(ku_iq2xxs_grid + aux8[l]);
            uint8_t signs = ku_ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
            for (int j = 0; j < 8; ++j)
                out[ib32 * 32 + l * 8 + j] = db * (float)grid[j] * ((signs & ku_kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
    }
    return 256;
}

/* IQ2_XS: 256 values per 74 bytes: d(fp16) qs[32] u16 scales[8]. 2.3125 bpw. */
static int ku_dequant_iq2_xs(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    const uint16_t *qs = (const uint16_t *)(raw + 2);
    const uint8_t *scales = raw + 66;
    float db[2];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        db[0] = d * (0.5f + (float)(scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (float)(scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            uint16_t q = qs[4 * ib32 + l];
            const uint8_t *grid = (const uint8_t *)(ku_iq2xs_grid + (q & 511));
            uint8_t signs = ku_ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j)
                out[ib32 * 32 + l * 8 + j] = db[l / 2] * (float)grid[j] * ((signs & ku_kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
    }
    return 256;
}

/* IQ1_M: 256 values per 56 bytes: qs[32] qh[16] scales[8]; scale packed in
 * scales high bits as an fp16. Uses the shared 2048-entry iq1s grid. */
static int ku_dequant_iq1_m(const uint8_t *raw, float *out, int n) {
    if (n % 256 != 0) return -1;
    const uint8_t *qs = raw;
    const uint8_t *qh = raw + 32;
    const uint16_t *sc = (const uint16_t *)(raw + 48);
    uint16_t su16 = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));
    float d = ku_fp16_to_fp32(su16);
    for (int ib = 0; ib < 8; ++ib) {
        float dl1 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
        float dl2 = d * (float)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
        uint16_t idx[4];
        idx[0] = (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700));
        idx[1] = (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700));
        idx[2] = (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700));
        idx[3] = (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700));
        float delta[4];
        delta[0] = (qh[0] & 0x08) ? -0.125f : 0.125f;
        delta[1] = (qh[0] & 0x80) ? -0.125f : 0.125f;
        delta[2] = (qh[1] & 0x08) ? -0.125f : 0.125f;
        delta[3] = (qh[1] & 0x80) ? -0.125f : 0.125f;
        for (int l = 0; l < 2; ++l) {
            const int8_t *grid = (const int8_t *)(ku_iq1s_grid + idx[l] * 8);
            for (int j = 0; j < 8; ++j) out[ib * 32 + l * 8 + j] = dl1 * ((float)grid[j] + delta[l]);
        }
        for (int l = 2; l < 4; ++l) {
            const int8_t *grid = (const int8_t *)(ku_iq1s_grid + idx[l] * 8);
            for (int j = 0; j < 8; ++j) out[ib * 32 + l * 8 + j] = dl2 * ((float)grid[j] + delta[l]);
        }
        qs += 4; qh += 2;
    }
    return 256;
}

/* IQ4_NL: 32 values per 18 bytes: d(fp16) qs[16], 16-entry value table. */
static int ku_dequant_iq4_nl(const uint8_t *raw, float *out, int n) {
    if (n % 32 != 0) return -1;
    const uint8_t *qs = raw + 2;
    float d = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    for (int j = 0; j < 16; ++j) {
        out[j]      = d * (float)ku_kvalues_iq4nl[qs[j] & 0xf];
        out[j + 16] = d * (float)ku_kvalues_iq4nl[qs[j] >> 4];
    }
    return 32;
}

/* F16: one IEEE half per 2 bytes. */
static int ku_dequant_f16(const uint8_t *raw, float *out, int n) {
    (void)n;
    out[0] = ku_fp16_to_fp32(((const uint16_t *)raw)[0]);
    return 1;
}

/* Block geometry for supported ggml types: (elements per block, bytes per block). */
static int ku_block_geom(int ggml_type, int *elems, int *bytes) {
    switch (ggml_type) {
        case 0:  *elems = 1;   *bytes = 4;   return 0;   /* F32 */
        case 2:  *elems = 32;  *bytes = 18;  return 0;   /* Q4_0 */
        case 8:  *elems = 32;  *bytes = 34;  return 0;   /* Q8_0 */
        case 12: *elems = 256; *bytes = 144; return 0;   /* Q4_K */
        case 14: *elems = 256; *bytes = 210; return 0;   /* Q6_K */
        case 30: *elems = 1;   *bytes = 2;   return 0;   /* BF16 */
        case 19: *elems = 256; *bytes = 50;  return 0;   /* IQ1_S */
        case 1:  *elems = 1;   *bytes = 2;   return 0;   /* F16 */
        case 13: *elems = 256; *bytes = 176; return 0;   /* Q5_K */
        case 16: *elems = 256; *bytes = 66;  return 0;   /* IQ2_XXS */
        case 17: *elems = 256; *bytes = 74;  return 0;   /* IQ2_XS */
        case 20: *elems = 32;  *bytes = 18;  return 0;   /* IQ4_NL */
        case 29: *elems = 256; *bytes = 56;  return 0;   /* IQ1_M */
        default: return -1;
    }
}
static int ku_dequant_block(int ggml_type, const uint8_t *raw, float *out) {
    switch (ggml_type) {
        case 2:  return ku_dequant_q4_0(raw, out, 32);
        case 8:  return ku_dequant_q8_0(raw, out, 32);
        case 12: return ku_dequant_q4_k(raw, out, 256);
        case 14: return ku_dequant_q6_k(raw, out, 256);
        case 30: return ku_dequant_bf16(raw, out, 1);
        case 19: return ku_dequant_iq1_s(raw, out, 256);
        case 1:  return ku_dequant_f16(raw, out, 1);
        case 13: return ku_dequant_q5_k(raw, out, 256);
        case 16: return ku_dequant_iq2_xxs(raw, out, 256);
        case 17: return ku_dequant_iq2_xs(raw, out, 256);
        case 20: return ku_dequant_iq4_nl(raw, out, 32);
        case 29: return ku_dequant_iq1_m(raw, out, 256);
        default: return -1;
    }
}

/* Read n values of a GGUF tensor at absolute byte offset data_off, decoding
 * the ggml type (0=F32, 2=Q4_0, 8=Q8_0, 12=Q4_K, 14=Q6_K). Chunked for bounded memory. */
int moonku_gguf_dequant(const uint8_t *path, int path_len, int64_t data_off,
                        int ggml_type, float *out, int n) {
    if (!path || path_len <= 0 || !out || n <= 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    if (_fseeki64(f, data_off, SEEK_SET) != 0) { fclose(f); return -3; }

    if (ggml_type == 0) {
        if (fread(out, sizeof(float), (size_t)n, f) != (size_t)n) { fclose(f); return -4; }
        fclose(f);
        return n;
    }
    { int be, bs;
      if (ku_block_geom(ggml_type, &be, &bs) == 0 && ggml_type != 0) {
        uint8_t raw[210];
        int done = 0;
        while (done < n) {
            if (fread(raw, 1, (size_t)bs, f) != (size_t)bs) { fclose(f); return -5; }
            int got = ku_dequant_block(ggml_type, raw, out + done);
            if (got < 0) { fclose(f); return -6; }
            done += got;
        }
        fclose(f);
        return n;
      }
    }
    fclose(f);
    return -7;  /* unsupported type */
}

/* Dequantize one expert slice of a 3D GGUF tensor with dims [ne0, ne1, E].
 * ggml stores experts contiguously: slice e occupies ne0*ne1 elements starting
 * at e*ne0*ne1. With ne0 a multiple of the block element count the slice is
 * block-aligned, so its byte offset = base + (e*ne0*ne1/be)*bs. Only one slice
 * (ne0*ne1 floats) is materialized, keeping memory bounded for big MoE models. */
int moonku_gguf_dequant_expert(const uint8_t *path, int path_len, int64_t data_off,
                               int ggml_type, int ne0, int ne1, int expert,
                               float *out, int n) {
    if (!path || path_len <= 0 || !out || n <= 0 || ne0 <= 0 || ne1 <= 0 || expert < 0) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;
    if (ggml_type == 0) {
        int64_t off = data_off + (int64_t)expert * ne0 * ne1 * 4;
        if (_fseeki64(f, off, SEEK_SET) != 0) { fclose(f); return -3; }
        if (fread(out, sizeof(float), (size_t)n, f) != (size_t)n) { fclose(f); return -4; }
        fclose(f);
        return n;
    }
    int be, bs;
    if (ku_block_geom(ggml_type, &be, &bs) != 0) { fclose(f); return -7; }
    if ((ne0 % be) != 0 || (ne0 * ne1) != n) { fclose(f); return -8; }
    int64_t blocks_per_slice = (int64_t)(ne0 / be) * ne1;
    int64_t off = data_off + (int64_t)expert * blocks_per_slice * bs;
    if (_fseeki64(f, off, SEEK_SET) != 0) { fclose(f); return -3; }
    uint8_t raw[210];
    int done = 0;
    while (done < n) {
        if (fread(raw, 1, (size_t)bs, f) != (size_t)bs) { fclose(f); return -5; }
        int got = ku_dequant_block(ggml_type, raw, out + done);
        if (got < 0) { fclose(f); return -6; }
        done += got;
    }
    fclose(f);
    return n;
}

/* LM head over a Q6_K [dim, vocab] embedding: dot hidden with each token row,
 * dequantizing one 4KB page at a time. Avoids materializing the 1.4GB table. */
int moonku_gguf_lm_head(const uint8_t *path, int path_len, int64_t data_off,
                        int ggml_type, int vocab, const float *hidden, int dim,
                        int v_start, int v_end, float *out) {
    if (!path || path_len <= 0 || !hidden || !out || dim <= 0 || v_end <= v_start) return -1;
    char *p = (char *)malloc((size_t)path_len + 1);
    if (!p) return -1;
    memcpy(p, path, (size_t)path_len);
    p[path_len] = '\0';
    FILE *f = fopen(p, "rb");
    free(p);
    if (!f) return -2;

    if (ggml_type == 0) {
        float *buf = (float *)malloc((size_t)dim * sizeof(float));
        if (!buf) { fclose(f); return -1; }
        for (int v = v_start; v < v_end; v++) {
            if (_fseeki64(f, data_off + (int64_t)v * dim * 4, SEEK_SET) != 0) { free(buf); fclose(f); return -3; }
            if (fread(buf, sizeof(float), (size_t)dim, f) != (size_t)dim) { free(buf); fclose(f); return -4; }
            double acc = 0.0;
            for (int i = 0; i < dim; i++) acc += (double)hidden[i] * buf[i];
            out[v - v_start] = (float)acc;
        }
        free(buf);
        fclose(f);
        return v_end - v_start;
    }
    { int be, bs;
      if (ku_block_geom(ggml_type, &be, &bs) == 0 && ggml_type != 0) {
        /* token_embd is [dim, vocab]; GGUF stores it as [vocab, dim] row-major.
         * Row bytes = (dim/be)*bs. */
        int64_t row_bytes = (int64_t)(dim / be) * bs;
        float *buf = (float *)malloc((size_t)dim * sizeof(float));
        uint8_t raw[210];
        if (!buf) { fclose(f); return -1; }
        for (int v = v_start; v < v_end; v++) {
            if (_fseeki64(f, data_off + (int64_t)v * row_bytes, SEEK_SET) != 0) { free(buf); fclose(f); return -3; }
            int done = 0;
            while (done < dim) {
                if (fread(raw, 1, (size_t)bs, f) != (size_t)bs) { free(buf); fclose(f); return -5; }
                int got = ku_dequant_block(ggml_type, raw, buf + done);
                if (got < 0) { free(buf); fclose(f); return -6; }
                done += got;
            }
            double acc = 0.0;
            for (int i = 0; i < dim; i++) acc += (double)hidden[i] * buf[i];
            out[v - v_start] = (float)acc;
        }
        free(buf);
        fclose(f);
        return v_end - v_start;
      }
    }
    fclose(f);
    return -7;
}

int64_t moonku_time_ms(void) {
#if defined(_WIN32)
    return (int64_t)GetTickCount64();
#else
    return 0;
#endif
}
