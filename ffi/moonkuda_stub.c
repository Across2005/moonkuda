/* MoonKUDA C stub: thin ABI adapter for nvcuda.dll (CUDA Driver API).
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

int moonku_cu_memset(uint64_t ptr, size_t offset, unsigned char value,
                      size_t bytes) {
    void *p = (void *)((uintptr_t)ptr + offset);
    return p_cuMemsetD8_v2(p, bytes, value);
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
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -2; }
    long n = ftell(f);
    fclose(f);
    if (n < 0) return -2;
    return (int64_t)n;
}
