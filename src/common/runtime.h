// Bare-metal runtime: HTIF console/exit, tiny printf, performance counters.
#ifndef RUNTIME_H
#define RUNTIME_H

#include <stdint.h>
#include <stddef.h>

void exit(int code) __attribute__((noreturn));
void putchar_htif(char c);
int  printf(const char *fmt, ...);

void *memcpy(void *dst, const void *src, size_t n);
void *memset(void *dst, int c, size_t n);
int   memcmp(const void *a, const void *b, size_t n);

static inline uint64_t rdcycle(void)   { uint64_t x; __asm__ volatile("rdcycle %0"   : "=r"(x)); return x; }
static inline uint64_t rdinstret(void) { uint64_t x; __asm__ volatile("rdinstret %0" : "=r"(x)); return x; }

// Region markers: a uniquely-encoded no-op (slti x0, x0, id) that trace and
// histogram scripts can search for to attribute instructions to operators.
#define MARK(id) __asm__ volatile("slti x0, x0, %0" :: "i"(id))

// CV-Wally RTL runs (-DWALLY) also count stall events with the hardware performance counters
// (mhpmcounter n counts event n): 6 branch mispredictions, 11 load-use stalls, 14 D$ misses,
// 15 D$ miss stall cycles, 18 I$ miss stall cycles. Spike runs do not use them.
#ifdef WALLY
#define HPM_EN_(n) __asm__ volatile("csrw mhpmevent" #n ", %0" :: "r"(1))
#define HPM_(n)    ({ uint64_t x_; __asm__ volatile("csrr %0, mhpmcounter" #n : "=r"(x_)); x_; })
#define HPM_START  HPM_EN_(6); HPM_EN_(11); HPM_EN_(14); HPM_EN_(15); HPM_EN_(18); \
                   uint64_t hpm0_[5] = { HPM_(6), HPM_(11), HPM_(14), HPM_(15), HPM_(18) }
#define HPM_PRINT  printf("RTL events: mispredict %lu, load-use %lu, D$ miss %lu, D$ stall %lu, " \
                          "I$ stall %lu cycles\n", HPM_(6) - hpm0_[0], HPM_(11) - hpm0_[1],     \
                          HPM_(14) - hpm0_[2], HPM_(15) - hpm0_[3], HPM_(18) - hpm0_[4])
#else
#define HPM_START  do { } while (0)
#define HPM_PRINT  do { } while (0)
#endif

#endif
