/* Exact trace of the memory that compiled code outside every loaded module allocates with malloc and realloc
   and releases with free on one thread: in a Julia process, the code that Julia and Enzyme generate, such as
   the records of a reverse sweep, which do not enter Julia's count of allocated bytes.
   memtrace_start() sets three debug registers of the calling thread to the entries of malloc, realloc and
   free, so that the processor raises a trap when the thread calls one of them. A handler reads the size (and
   for realloc the old block) from the arguments, puts a fourth breakpoint on the return address to read the
   new block, and keeps a table of the live blocks with their sizes. Calls from a loaded module (the C library
   itself, Julia's runtime, precompiled code) are left alone. The counts depend only on the calls that the
   code makes, not on the state of the machine.
   Windows (x86-64) only: a vectored exception handler.
   Build: gcc -O2 -shared -o memtrace.dll memtrace.c -lpsapi */
#if !defined(_WIN32) || !(defined(__x86_64__) || defined(_M_X64))
#error "the memory trace needs Windows on an x86-64 processor"
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <stdlib.h>
#define EXPORT __declspec(dllexport)

#define ARM_CODE 0xE0A70001u   /* raised by the traced thread to set or clear its debug registers */
#define RESUME_FLAG 0x10000u
/* 2^25 slots (512 MB), so that up to 2^24 blocks are live: Enzyme's caches of the 3D forward step as it stands
   in blocks of 96 steps hold more than 2^21 at once. */
#define TABLE_BITS 25
#define TABLE_MASK ((1u << TABLE_BITS) - 1)

static ULONG_PTR entry_malloc, entry_realloc, entry_free;
static volatile DWORD traced_thread = 0;
static volatile int arm = 0;
/* The call between its entry and its return. */
static int pending = 0;            /* 1 malloc, 2 realloc */
static ULONG_PTR pending_return, pending_stack, pending_old;
static unsigned long long pending_size;
/* Loaded modules, whose calls are not traced. */
#define MAX_MODULES 4096
static ULONG_PTR module_low[MAX_MODULES], module_high[MAX_MODULES];
static int modules = 0;
/* Live blocks: open addressing with linear probing. */
static ULONG_PTR *keys = NULL;
static unsigned long long *sizes = NULL;
static unsigned long long live_blocks = 0;
static volatile long long allocated = 0, live = 0, peak = 0, calls = 0, unknown_frees = 0, overflow = 0;

static unsigned slot(ULONG_PTR p) { return (unsigned)((p * 0x9e3779b97f4a7c15ull) >> (64 - TABLE_BITS)); }

static void insert(ULONG_PTR p, unsigned long long n) {
    unsigned i = slot(p);
    while (keys[i] != 0 && keys[i] != p) i = (i + 1) & TABLE_MASK;
    if (keys[i] == 0) {
        /* Keep an empty slot for every unsuccessful lookup even after overflow.
           The caller rejects the measurement when it sees the flag. */
        if (live_blocks >= (1u << (TABLE_BITS - 1))) { overflow = 1; return; }
        live_blocks++;
    }
    keys[i] = p; sizes[i] = n;
}

/* Remove `p` and return its size; 0 if the table does not hold it. Backward-shift deletion keeps every
   probe sequence unbroken. */
static unsigned long long take(ULONG_PTR p) {
    if (p == 0) return 0;
    unsigned i = slot(p);
    while (keys[i] != p) { if (keys[i] == 0) return 0; i = (i + 1) & TABLE_MASK; }
    unsigned long long n = sizes[i];
    live_blocks--;
    unsigned j = i;
    for (;;) {
        j = (j + 1) & TABLE_MASK;
        if (keys[j] == 0) { keys[i] = 0; return n; }
        unsigned h = slot(keys[j]);
        if (i <= j ? (i < h && h <= j) : (i < h || h <= j)) continue;
        keys[i] = keys[j]; sizes[i] = sizes[j]; i = j;
    }
}

static int from_module(ULONG_PTR address) {
    for (int k = 0; k < modules; k++) if (address >= module_low[k] && address < module_high[k]) return 1;
    return 0;
}

static void note_peak(void) { if (live > peak) peak = live; }

static LONG CALLBACK on_trap(PEXCEPTION_POINTERS ep) {
    CONTEXT *c = ep->ContextRecord;
    DWORD code = ep->ExceptionRecord->ExceptionCode;
    if (code == ARM_CODE) {
        c->ContextFlags |= CONTEXT_DEBUG_REGISTERS;
        if (arm) {
            c->Dr0 = entry_malloc; c->Dr1 = entry_realloc; c->Dr2 = entry_free; c->Dr3 = 0;
            c->Dr7 = 0x15;   /* L0, L1, L2: break on execution of the three entries */
        } else {
            c->Dr0 = c->Dr1 = c->Dr2 = c->Dr3 = 0; c->Dr7 = 0;
        }
        c->Dr6 = 0;
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (code != EXCEPTION_SINGLE_STEP || GetCurrentThreadId() != traced_thread) return EXCEPTION_CONTINUE_SEARCH;
    DWORD64 hits = c->Dr6 & 0xF;
    if (hits == 0) return EXCEPTION_CONTINUE_SEARCH;
    c->ContextFlags |= CONTEXT_DEBUG_REGISTERS;
    ULONG_PTR rip = c->Rip;
    if ((hits & 8) && pending && rip == pending_return && c->Rsp == pending_stack + 8) {
        ULONG_PTR block = (ULONG_PTR)c->Rax;
        if (pending == 1) {
            if (block) { insert(block, pending_size); allocated += pending_size; live += pending_size; note_peak(); }
        } else if (block) {
            unsigned long long old = take(pending_old);
            insert(block, pending_size);
            if (pending_size > old) allocated += pending_size - old;
            live += (long long)pending_size - (long long)old; note_peak();
        } else if (pending_size == 0) {
            live -= (long long)take(pending_old);   /* realloc(p, 0) released the block */
        }
        pending = 0;
        c->Dr3 = 0; c->Dr7 &= ~(DWORD64)0xC0;   /* clear L3/G3 */
    } else if ((hits & 7) && !pending) {
        ULONG_PTR caller = *(ULONG_PTR *)c->Rsp;
        if (!from_module(caller)) {
            if (rip == entry_free) {
                unsigned long long n = take((ULONG_PTR)c->Rcx);
                if (c->Rcx != 0 && n == 0) unknown_frees++;
                live -= (long long)n; calls++;
            } else if (rip == entry_malloc || rip == entry_realloc) {
                pending = rip == entry_malloc ? 1 : 2;
                pending_size = rip == entry_malloc ? (unsigned long long)c->Rcx : (unsigned long long)c->Rdx;
                pending_old = rip == entry_malloc ? 0 : (ULONG_PTR)c->Rcx;
                pending_return = caller; pending_stack = c->Rsp; calls++;
                c->Dr3 = caller; c->Dr7 |= 0x40;   /* L3: break on execution of the return address */
            }
        }
    }
    c->Dr6 = 0;
    c->EFlags |= RESUME_FLAG;   /* execute the instruction at the breakpoint without a second trap */
    return EXCEPTION_CONTINUE_EXECUTION;
}

/* The entries of the C library's malloc, realloc and free that the compiled code calls. */
EXPORT int memtrace_install(void *m, void *r, void *f) {
    static PVOID handler = NULL;
    entry_malloc = (ULONG_PTR)m; entry_realloc = (ULONG_PTR)r; entry_free = (ULONG_PTR)f;
    if (!keys) {
        keys = (ULONG_PTR *)calloc((size_t)1 << TABLE_BITS, sizeof(ULONG_PTR));
        sizes = (unsigned long long *)calloc((size_t)1 << TABLE_BITS, sizeof(unsigned long long));
        if (!keys || !sizes) {
            free(keys); free(sizes); keys = NULL; sizes = NULL;
            return 0;
        }
    }
    if (!handler) handler = AddVectoredExceptionHandler(1, on_trap);
    return handler != NULL;
}

/* Begin the trace on the calling thread. Modules loaded later count as generated code. */
EXPORT int memtrace_start(void) {
    HMODULE handles[MAX_MODULES];
    DWORD bytes = 0;
    if (!EnumProcessModules(GetCurrentProcess(), handles, sizeof(handles), &bytes)) return 0;
    if (bytes > sizeof(handles)) return 0;
    modules = 0;
    for (DWORD k = 0; k < bytes / sizeof(HMODULE); k++) {
        MODULEINFO info;
        if (GetModuleInformation(GetCurrentProcess(), handles[k], &info, sizeof(info))) {
            module_low[modules] = (ULONG_PTR)info.lpBaseOfDll;
            module_high[modules] = module_low[modules] + info.SizeOfImage;
            modules++;
        }
    }
    pending = 0;
    traced_thread = GetCurrentThreadId();
    arm = 1;
    RaiseException(ARM_CODE, 0, 0, NULL);
    return 1;
}

EXPORT void memtrace_stop(void) {
    arm = 0;
    RaiseException(ARM_CODE, 0, 0, NULL);
    traced_thread = 0;
}

EXPORT long long memtrace_allocated(void) { return allocated; }
EXPORT long long memtrace_live(void) { return live; }
EXPORT long long memtrace_peak(void) { return peak; }
EXPORT void memtrace_reset_peak(void) { peak = live; }
EXPORT long long memtrace_calls(void) { return calls; }
EXPORT long long memtrace_unknown_frees(void) { return unknown_frees; }
EXPORT long long memtrace_overflow(void) { return overflow; }
