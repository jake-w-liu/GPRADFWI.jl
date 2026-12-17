/* Exact counts of the instructions that one thread executes in a region of a program.
   icount_start() sets the trap flag of the calling thread, so that the processor raises a single-step trap
   after every instruction; a handler counts the traps of that thread and sets the flag again; icount_stop()
   ends the region and returns the count. Only instructions executed in user mode are counted. The count is
   a property of the code path that the thread executes and does not depend on the load of the machine.
   Windows (x86-64): a vectored exception handler. Linux (x86-64): a SIGTRAP handler.
   The memory allocator of the C library on Windows places blocks at random, so that its own instructions
   differ from call to call. A call of one of its functions (icount_allocator) is therefore counted as one
   instruction: the trap at the entry clears the flag and puts a debug-register breakpoint on the return
   address, where the flag is set again. icount_allocator_calls() gives the number of such calls.
   Build: gcc -O2 -shared -o icount.dll icount.c          (Windows, MinGW-w64)
          cc -O2 -shared -fPIC -o libicount.so icount.c   (Linux) */
#if !defined(__x86_64__) && !defined(_M_X64)
#error "the single-step counter needs an x86-64 processor"
#endif

#define TRAP_FLAG 0x100u

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define EXPORT __declspec(dllexport)
typedef DWORD thread_id;
static thread_id current_thread(void) { return GetCurrentThreadId(); }
#elif defined(__linux__)
#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <string.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#define EXPORT __attribute__((visibility("default")))
typedef pid_t thread_id;
static thread_id current_thread(void) { return (thread_id)syscall(SYS_gettid); }
#else
#error "the single-step counter supports Windows and Linux"
#endif

static volatile thread_id counted_thread = 0;
static volatile unsigned long long steps = 0;

/* Every single-step trap is taken here. A trap of the counted thread is counted and the flag is set again;
   any other trap, such as the one after a region ends, clears the flag. */
#if defined(_WIN32)
#define MAX_ENTRIES 64
#define RESUME_FLAG 0x10000u
static ULONG_PTR entries[MAX_ENTRIES];
static int nentries = 0;
static int paused = 0;
static ULONG_PTR pause_return = 0, pause_stack = 0;
static unsigned long long allocator_calls = 0;
static LONG CALLBACK on_step(PEXCEPTION_POINTERS ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
    CONTEXT *c = ep->ContextRecord;
    if (paused && (c->Dr6 & 1)) {
        /* The breakpoint on the return address of an allocator call. */
        c->ContextFlags |= CONTEXT_DEBUG_REGISTERS;
        c->Dr6 = 0;
        c->EFlags |= RESUME_FLAG;
        if (c->Rip == pause_return && c->Rsp == pause_stack + 8) {
            paused = 0;
            c->Dr0 = 0; c->Dr7 &= ~(DWORD64)3;
            if (counted_thread == current_thread()) c->EFlags |= TRAP_FLAG;
        }
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    if (counted_thread == current_thread()) {
        steps++;
        for (int k = 0; k < nentries; k++) {
            if (c->Rip == entries[k]) {
                /* Run the allocator without the trap and count the call as its one instruction. */
                paused = 1; allocator_calls++;
                pause_return = *(ULONG_PTR *)c->Rsp; pause_stack = c->Rsp;
                c->ContextFlags |= CONTEXT_DEBUG_REGISTERS;
                c->Dr0 = pause_return; c->Dr7 = (c->Dr7 & ~(DWORD64)0x000F0003) | 1;
                c->EFlags &= ~TRAP_FLAG;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        c->EFlags |= TRAP_FLAG;
    }
    else c->EFlags &= ~TRAP_FLAG;
    return EXCEPTION_CONTINUE_EXECUTION;
}
/* The entries of an allocator function (malloc, realloc, free, ...) whose calls count as one instruction. */
EXPORT int icount_allocator(void *entry) {
    /* Forwarded exports and repeated loads can register the same address. */
    for (int k = 0; k < nentries; k++) if (entries[k] == (ULONG_PTR)entry) return 1;
    if (nentries == MAX_ENTRIES) return 0;
    entries[nentries++] = (ULONG_PTR)entry;
    return 1;
}
EXPORT unsigned long long icount_allocator_calls(void) { return allocator_calls; }
EXPORT int icount_install(void) {
    static PVOID handler = NULL;
    if (!handler) handler = AddVectoredExceptionHandler(1, on_step);
    return handler != NULL;
}
#else
static void on_step(int signal, siginfo_t *info, void *context) {
    ucontext_t *uc = (ucontext_t *)context;
    (void)signal; (void)info;
    if (counted_thread == current_thread()) { steps++; uc->uc_mcontext.gregs[REG_EFL] |= TRAP_FLAG; }
    else uc->uc_mcontext.gregs[REG_EFL] &= ~(greg_t)TRAP_FLAG;
}
EXPORT int icount_install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_step;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    return sigaction(SIGTRAP, &sa, NULL) == 0;
}
#endif

#if defined(_MSC_VER)
#include <intrin.h>
static void set_trap_flag(void) { __writeeflags(__readeflags() | TRAP_FLAG); }
#else
static void set_trap_flag(void) { __asm__ volatile("pushfq\n\torq $0x100, (%%rsp)\n\tpopfq" ::: "memory", "cc"); }
#endif

/* A trap that the thread blocks would end the process (Julia blocks SIGTRAP in its threads), so the
   counted thread unblocks it. */
static void unblock_trap(void) {
#if !defined(_WIN32)
    sigset_t set;
    sigemptyset(&set);
    sigaddset(&set, SIGTRAP);
    pthread_sigmask(SIG_UNBLOCK, &set, NULL);
#endif
}

/* Parts of a region. A program marks the beginning (phase 0) and the end (phase 1) of each repeated part
   of its work, such as a time step or a block of steps, with a kind and a length (icount_point). The region
   counts everything outside the parts and the first two instances of each part in full. Once two instances
   of a part have the same count, its later instances run without the trap and add that count; a part whose
   two counted instances differ is counted in full every time. Parts do not nest.
   icount_point stops counting at its first statement and resumes at its last, so that every call counts the
   same instructions whatever it decides; a skipped instance therefore adds exactly what a counted instance
   spans, and the instructions of the calls themselves are a constant per call (icount_point_cost).
   A kind can also be predicted (icount_predict): its instances run without the trap and add a + b * length,
   for parts whose count is an affine function of their length, such as the blocks of a reverse sweep,
   whose a and b a program counts on short blocks first. With icount_trust_first, one counted instance
   suffices to skip the later ones (used to count such short blocks). A part whose first two instances
   differ (irregular) is counted on: once three consecutive instances agree, the later ones are skipped,
   which covers a first instance that does work once, such as an initialization. icount_part_first
   gives the counts of the first three instances. */
#define MAX_PARTS 1024
typedef struct {
    long long kind, length;
    unsigned long long count, instances, skipped, first[3];
    int state;                       /* 0 none counted, 1 one counted, 2 verified, 3 irregular, 4 predicted */
    int run;                         /* consecutive instances with the count `count` */
} part_t;
#define MAX_KINDS 128
static part_t parts[MAX_PARTS];
static int nparts = 0, open_part = -1, skipping = 0, overflow = 0, allow_skip = 1, trust_first = 0;
static int predicted[MAX_KINDS];
static long long predicted_a[MAX_KINDS], predicted_b[MAX_KINDS];
static volatile int in_region = 0;
static unsigned long long part_start = 0, calls = 0;
static long long added = 0;

static int find_part(long long kind, long long length) {
    for (int i = 0; i < nparts; i++) if (parts[i].kind == kind && parts[i].length == length) return i;
    if (nparts == MAX_PARTS) { overflow = 1; return -1; }
    part_t *q = &parts[nparts];
    q->kind = kind; q->length = length; q->count = q->instances = q->skipped = 0; q->state = 0; q->run = 0;
    q->first[0] = q->first[1] = q->first[2] = 0;
    return nparts++;
}

#if defined(_MSC_VER)
#define BARRIER() _ReadWriteBarrier()
#else
#define BARRIER() __asm__ volatile("" ::: "memory")
#endif

EXPORT void icount_start(void) {
    unblock_trap();
#if defined(_WIN32)
    allocator_calls = 0;
#endif
    nparts = 0; open_part = -1; skipping = 0; overflow = 0; added = 0; calls = 0;
    steps = 0;
    in_region = 1;
    counted_thread = current_thread();
    set_trap_flag();
}
/* The trap after this store finds no counted thread and clears the flag. */
EXPORT unsigned long long icount_stop(void) {
    counted_thread = 0;
    in_region = 0;
    return steps;
}

EXPORT void icount_point(long long kind, long long length, long long phase) {
    counted_thread = 0;              /* the trap after this store clears the flag */
    BARRIER();
    int resume = in_region;
    calls++;
    if (phase == 0) {
        open_part = find_part(kind, length);
        if (open_part >= 0) {
            part_t *q = &parts[open_part];
            q->instances++;
            /* A one-step remainder lies outside the calibration domain. Count it directly. */
            if (allow_skip && length >= 2 && kind >= 0 && kind < MAX_KINDS && predicted[kind]) { skipping = 2; resume = 0; }
            else if (allow_skip && q->state == 2) { skipping = 1; resume = 0; }
            else part_start = steps;
        }
    } else if (open_part >= 0) {
        part_t *q = &parts[open_part];
        open_part = -1;
        if (skipping == 2) {
            skipping = 0; q->skipped++; q->state = 4;
            added += predicted_a[q->kind] + predicted_b[q->kind] * q->length;
        } else if (skipping) { skipping = 0; added += (long long)q->count; q->skipped++; }
        else {
            unsigned long long c = steps - part_start;
            if (q->instances <= 3) q->first[q->instances - 1] = c;
            if (q->state == 0) { q->count = c; q->run = 1; q->state = trust_first ? 2 : 1; }
            else if (c == q->count) {
                q->run++;
                if (q->state == 1 || q->run >= 3) q->state = 2;
            } else { q->count = c; q->run = 1; q->state = 3; }
        }
    }
    BARRIER();
    if (resume) {
        counted_thread = current_thread();
        set_trap_flag();
    }
}
/* Calls of icount_point in the last region. */
EXPORT unsigned long long icount_calls(void) { return calls; }
/* Full counting suspends both reuse and prediction. Return the caller's setting for restoration. */
EXPORT int icount_allow_skip(int on) {
    int previous = allow_skip;
    allow_skip = on;
    return previous;
}
/* Instructions of the skipped and predicted instances, to be added to the count of the region. */
EXPORT long long icount_added(void) { return added; }
/* Predict instances of length >= 2 as a + b * length (b > 0), or clear every prediction (kind < 0). */
EXPORT int icount_predict(long long kind, long long a, long long b) {
    if (kind < 0) { for (int k = 0; k < MAX_KINDS; k++) predicted[k] = 0; return 1; }
    if (kind >= MAX_KINDS || b <= 0) return 0;
    predicted[kind] = 1; predicted_a[kind] = a; predicted_b[kind] = b;
    return 1;
}
/* The counts of the first three instances of part i (0 for instances not counted). */
EXPORT void icount_part_first(int i, unsigned long long *first) {
    first[0] = parts[i].first[0]; first[1] = parts[i].first[1]; first[2] = parts[i].first[2];
}
/* Skip the later instances of a part after one counted instance (on) or after two equal ones (off). */
EXPORT void icount_trust_first(int on) { trust_first = on; }
EXPORT int icount_overflow(void) { return overflow; }
EXPORT int icount_nparts(void) { return nparts; }
EXPORT void icount_part(int i, long long *kind, long long *length, unsigned long long *count,
                        unsigned long long *instances, unsigned long long *skipped, int *state) {
    *kind = parts[i].kind; *length = parts[i].length; *count = parts[i].count;
    *instances = parts[i].instances; *skipped = parts[i].skipped; *state = parts[i].state;
}
