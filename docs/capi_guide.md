# Wotan from other languages: the C interface

`wotan/capi` turns Wotan into a shared library with a C interface, `wotan.dll` (`wotan.so`, `wotan.dylib`), described by one header, [`wotan/capi/wotan.h`](../wotan/capi/wotan.h). Every language that can call C can use it: C and C++ directly, Python through `ctypes` (or cffi), Rust through `extern "C"`, Java through the Foreign Function & Memory API, and others such as C#, Go, Julia and R in the same way.

The interface has two parts:

- **Generated:** a function for every procedure of the `stats` package whose arguments and results have a C form, 392 of them. These cover distributions, hypothesis tests, ANOVA, effect sizes, power analysis, meta-analysis and more.
- **Hand-written:** functions for results that hold arrays (handles), log densities written in your language (callbacks), and options structs. These cover MCMC sampling, Bayesian GLMs and Black–Scholes.

A tool, `tools/capi_gen`, writes both the generated wrappers and the whole header from Odin's own source, so the header always matches the library.

This guide is for two readers: programmers who call Wotan from another language (sections 1 to 8) and Wotan developers who add procedures to the interface (section 9). Every example was compiled and run against the current code, and the output shown is the real output.

## Contents

1. [Building the library](#1-building-the-library)
2. [A first call from C](#2-a-first-call-from-c)
3. [The conventions](#3-the-conventions)
4. [Handles: results that hold arrays (C++)](#4-handles-results-that-hold-arrays-c)
5. [Python](#5-python)
6. [Rust](#6-rust)
7. [Java](#7-java)
8. [Your own log density](#8-your-own-log-density)
9. [Extending the interface](#9-extending-the-interface)
10. [Accuracy and validation](#10-accuracy-and-validation)
11. [Limits](#11-limits)
12. [Quick reference](#12-quick-reference)

## 1. Building the library

From the repository root:

```
odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll
```

This writes `wotan.dll` and its import library `wotan.lib`. Use `-linker:lld` on Windows: the default linker writes an import library whose entries name a descriptor it does not contain, and Microsoft's `link.exe` (used by Rust and MSVC C++) refuses it. MinGW's gcc links against the DLL itself and works either way. On Linux and macOS, name the output `libwotan.so` or `libwotan.dylib`. The library has been built and tested on Windows only so far.

The DLL needs only Windows' own system libraries, not even a C runtime. Put it next to your program or on the `PATH`, and the header [`wotan/capi/wotan.h`](../wotan/capi/wotan.h) on your include path.

## 2. A first call from C

Welch's t-test on R's `sleep` data, the extra hours of sleep of ten patients under two drugs:

```c
#include <stdio.h>
#include "wotan.h"

int main(void) {
    double a[] = {0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0};
    double b[] = {1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4};
    wotan_stats_mean_test_result r;
    wotan_status s = wotan_stats_t_test_two_sample(a, 10, b, 10, 0.0, 0,
        WOTAN_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r);
    if (s != WOTAN_STATUS_OK) {
        fprintf(stderr, "%s\n", wotan_last_error());
        return 1;
    }
    printf("t = %.4f, df = %.2f, p = %.4f, 95%% CI [%.3f, %.3f]\n",
           r.statistic, r.df, r.p_value, r.ci_low, r.ci_high);

    /* one value is not a sample */
    s = wotan_stats_t_test_two_sample(a, 1, b, 10, 0.0, 0,
        WOTAN_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r);
    printf("status %d: %s\n", s, wotan_last_error());
    return 0;
}
```

```
gcc first.c wotan.dll -o first.exe
```

```
t = -1.8608, df = 17.78, p = 0.0794, 95% CI [-3.365, 0.205]
status 2: wotan_stats_t_test_two_sample: the input is not valid for stats.t_test_two_sample
```

These are R's `t.test(extra ~ group, data = sleep)` numbers. The header comment of each function is the Odin procedure's own documentation, followed by the defaults of its Odin arguments:

```c
/*
 * Two-sample t-test: is mean(x) - mean(y) equal to mu? By default Welch's
 * test, which does not assume equal variances (as R's t.test); equal_var
 * gives Student's test with the pooled variance (scipy's default). Needs 2
 * values in each sample.
 *
 * Wraps stats.t_test_two_sample. Defaults in Odin: mu = 0.0, equal_var = 0, alternative = WOTAN_STATS_ALTERNATIVE_TWO_SIDED, confidence = 0.95.
 */
WOTAN_API wotan_status wotan_stats_t_test_two_sample(
    const double *x,
    int64_t x_len,
    const double *y,
    int64_t y_len,
    double mu,
    int32_t equal_var,
    wotan_stats_alternative alternative,
    double confidence,
    wotan_stats_mean_test_result *out_res);
```

The [statistics guide](stats_guide.md) describes each procedure in full. The C function does the same thing under the name `wotan_stats_<procedure>`.

## 3. The conventions

**Names.** Functions are `wotan_<package>_<procedure>` and types `wotan_<package>_<type>`, all lower case. Enum constants are `WOTAN_<TYPE>_<VALUE>`, for example `WOTAN_STATS_ALTERNATIVE_LESS`. Where an Odin type and a procedure would get the same C name (`Extremal_Index` and `extremal_index`), the type gets a `_result` suffix: `wotan_stats_extremal_index_result`.

**Arrays.** An Odin slice becomes a pointer and a length: `x` and `x_len`. A slice of slices (`[][]f64`, such as the groups of an ANOVA) becomes an array of pointers, their lengths and their count: `samples`, `samples_lens`, `samples_count`. Matrices are row-major. A function only reads its arrays, which the header marks `const`; the arrays it writes are named `out...`.

**Structs as arguments.** A parameter whose type is a small struct of numbers is passed one field at a time. The normal distribution `d: Normal` becomes `d_mu, d_sigma`:

```c
double z;
wotan_stats_normal_ppf(0.0, 1.0, 0.975, &z);   /* 1.959964 */
```

**Results.** Functions return a `wotan_status` and write their results through `out_...` pointers. The status is one of:

| Status | Meaning |
|---|---|
| `WOTAN_STATUS_OK` (0) | success |
| `WOTAN_STATUS_INVALID_ARGUMENT` (1) | a NULL pointer, a negative length, an enum value out of range, a NULL output |
| `WOTAN_STATUS_FAILED` (2) | Wotan rejected the input (the Odin procedure returned `ok = false`), or the computation failed |

After a failure, `wotan_last_error()` returns a message naming the function and the reason. The message belongs to the calling thread and stays valid until that thread's next call; a successful call clears it. Wotan's distribution procedures have no `ok` result and report invalid parameters (a negative standard deviation, a probability outside [0, 1]) as NaN, as in Odin. Their C functions return `WOTAN_STATUS_OK` with a NaN result in that case.

**Defaults.** C has no default arguments, so every argument is passed. The comment of each function lists the defaults of the Odin procedure. The hand-written options structs (section 4) work differently: a zero field means the default.

**Booleans and enums** are 32-bit integers: `int32_t` 0 or 1, and `typedef int32_t wotan_stats_alternative` with `enum` constants.

**Memory.** Functions that return numbers or structs of numbers allocate nothing you have to free. Results that hold arrays are handles (section 4). Arrays you pass in belong to you; Wotan reads them during the call and keeps no pointer to them afterwards.

**Threads.** Every function may be called from any thread, also from several at once. Wotan's own loops run on a pool of worker threads that it starts on the first parallel call and keeps for the life of the process. `wotan_set_max_threads(n)` caps them (0 = one per logical processor, 1 = serial); call it before anything else.

**Version.** `wotan_api_version()` returns the version of the interface in the loaded library. Compare it with `WOTAN_API_VERSION` from the header you compiled against.

## 4. Handles: results that hold arrays (C++)

A Bayesian GLM gives thousands of draws. `wotan_bayes_glm` returns them in a handle, an opaque `wotan_bayes_glm_fit *`. You read it through accessor functions and free it with `wotan_bayes_glm_free`. In C++ a `std::unique_ptr` with the free function as deleter does the freeing:

```cpp
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>
#include "wotan.h"

// a handle that frees itself, and a status that throws
using glm_ptr = std::unique_ptr<wotan_bayes_glm_fit, decltype(&wotan_bayes_glm_free)>;
static void check(wotan_status s) {
    if (s != WOTAN_STATUS_OK) throw std::runtime_error(wotan_last_error());
}

int main() {
    // the 23 shuttle flights before Challenger: temperature (°F), O-ring failure
    std::vector<double> temp = {66, 70, 69, 68, 67, 72, 73, 70, 57, 63, 70, 78,
                                67, 53, 67, 75, 70, 81, 76, 79, 75, 58, 76};
    std::vector<double> fail = {0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0,
                                0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0};
    wotan_bayes_glm_options o;
    wotan_bayes_glm_options_init(&o);
    o.seed = 42;

    wotan_bayes_glm_fit *raw = nullptr;
    check(wotan_bayes_glm(temp.data(), fail.data(), 23, 1, WOTAN_BAYES_GLM_FAMILY_BINOMIAL, &o, &raw));
    glm_ptr fit(raw, &wotan_bayes_glm_free);

    int64_t draws, q, slope;
    wotan_bayes_glm_dims(fit.get(), &draws, &q, &slope);
    wotan_bayes_chain_summary s;
    check(wotan_bayes_glm_summary(fit.get(), slope, &s));
    std::printf("temperature: %.3f per degree [%.3f, %.3f], R-hat %.3f\n", s.mean, s.lower, s.upper, s.rhat);

    std::vector<double> p(draws);
    double x31 = 31;
    check(wotan_bayes_glm_mean(fit.get(), &x31, 1, -1, p.data(), draws));
    double m = 0;
    for (double v : p) m += v;
    std::printf("P(failure at 31 F) = %.3f over %lld draws\n", m / draws, (long long)draws);
}
```

```
temperature: -0.254 per degree [-0.501, -0.077], R-hat 1.001
P(failure at 31 F) = 0.988 over 4000 draws
```

This is the logistic regression of the [Bayesian statistics guide](bayes_guide.md#a-first-model), sampled by NUTS with 4 chains of 1000 draws after 1000 warmup iterations.

**Options structs.** `wotan_bayes_glm_options` and `wotan_bayes_sample_options` start with `struct_size`. A zero field means the default (4 chains, 1000 draws, a random seed), so zero the struct and set `struct_size`, which is what the `*_options_init` functions do. Passing NULL instead of options gives all defaults. When a later version adds fields at the end, a program compiled against the older, shorter struct keeps working: Wotan reads only the bytes `struct_size` says are there and gives the new fields their defaults. A `struct_size` of 0 is refused with `WOTAN_STATUS_INVALID_ARGUMENT`.

**Seeds.** `seed` makes a run reproducible: the same seed gives the same draws, bit for bit, on any number of threads. A seed of 0 draws a random one.

**Borrowed pointers.** `wotan_bayes_glm_draws(fit)` returns a pointer to the fit's own draws, `draws x q` values with draw `s`, parameter `j` at `[s * q + j]`. Nothing is copied. The pointer stays valid until the handle is freed, so copy the values if you need them longer.

## 5. Python

The `ctypes` module of the standard library loads the DLL. Declare each function's argument types once. NumPy arrays pass without copying when they are `float64` and contiguous:

```python
import ctypes as C
import numpy as np

lib = C.CDLL("./wotan.dll")
D, I32, I64, U64, P = C.c_double, C.c_int32, C.c_int64, C.c_uint64, C.c_void_p
DP = C.POINTER(D)
lib.wotan_last_error.restype = C.c_char_p

class MeanTest(C.Structure):
    _fields_ = [(n, D) for n in ("statistic", "p_value", "df", "estimate",
                                 "std_error", "ci_low", "ci_high")]

lib.wotan_stats_t_test_two_sample.argtypes = [DP, I64, DP, I64, D, I32, I32, D,
                                              C.POINTER(MeanTest)]

def ptr(a):
    return a.ctypes.data_as(DP)   # no copy: the array must be float64 and contiguous

a = np.array([0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0])
b = np.array([1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4])
r = MeanTest()
if lib.wotan_stats_t_test_two_sample(ptr(a), len(a), ptr(b), len(b), 0.0, 0, 0, 0.95, C.byref(r)):
    raise RuntimeError(lib.wotan_last_error().decode())
print(f"t = {r.statistic:.4f}, p = {r.p_value:.4f}")
```

```
t = -1.8608, p = 0.0794
```

A `ctypes.Structure` must list the fields of the C struct in the same order and with the same types; the header shows them. `ctypes` releases the GIL while a Wotan function runs, so other Python threads keep running. Section 8 continues this example with a log density written in Python.

## 6. Rust

Declare the functions in an `extern "C"` block and link against the import library:

```rust
use std::ffi::CStr;
use std::os::raw::c_char;

#[repr(C)]
#[derive(Default)]
struct MeanTest { statistic: f64, p_value: f64, df: f64, estimate: f64, std_error: f64, ci_low: f64, ci_high: f64 }

#[link(name = "wotan", kind = "dylib")]
extern "C" {
    fn wotan_last_error() -> *const c_char;
    fn wotan_stats_normal_ppf(d_mu: f64, d_sigma: f64, p: f64, out_result: *mut f64) -> i32;
    fn wotan_stats_t_test_two_sample(x: *const f64, x_len: i64, y: *const f64, y_len: i64, mu: f64,
        equal_var: i32, alternative: i32, confidence: f64, out_res: *mut MeanTest) -> i32;
}

fn check(status: i32) -> Result<(), String> {
    if status == 0 { return Ok(()); }
    Err(unsafe { CStr::from_ptr(wotan_last_error()) }.to_string_lossy().into_owned())
}

fn main() -> Result<(), String> {
    let a = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];
    let b = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];
    let mut r = MeanTest::default();
    check(unsafe { wotan_stats_t_test_two_sample(a.as_ptr(), a.len() as i64, b.as_ptr(), b.len() as i64,
        0.0, 0, 0, 0.95, &mut r) })?;
    println!("t = {:.4}, p = {:.4}", r.statistic, r.p_value);
    let mut z = 0.0;
    check(unsafe { wotan_stats_normal_ppf(0.0, 1.0, 0.975, &mut z) })?;
    println!("z(0.975) = {:.6}", z);
    // one value: wotan rejects it, and check turns the status into an Err
    let e = check(unsafe { wotan_stats_t_test_two_sample(a.as_ptr(), 1, b.as_ptr(), b.len() as i64,
        0.0, 0, 0, 0.95, &mut r) });
    println!("{:?}", e);
    Ok(())
}
```

```
rustc -O --edition 2021 main.rs -L <folder of wotan.lib>
```

```
t = -1.8608, p = 0.0794
z(0.975) = 1.959964
Err("wotan_stats_t_test_two_sample: the input is not valid for stats.t_test_two_sample")
```

In a Cargo project, a `build.rs` with `println!("cargo:rustc-link-search=<folder>")` does the same as `-L`. The `bindgen` tool can generate the `extern` block and the `#[repr(C)]` structs from `wotan.h`.

## 7. Java

Java 22 and later have the Foreign Function & Memory API as standard; Java 21 has it as a preview (compile and run with `--enable-preview`). A downcall handle describes a function's C signature:

```java
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import static java.lang.foreign.ValueLayout.*;

public class TTest {
    public static void main(String[] args) throws Throwable {
        Linker linker = Linker.nativeLinker();
        SymbolLookup wotan = SymbolLookup.libraryLookup(Path.of("wotan.dll"), Arena.global());
        MethodHandle tTest = linker.downcallHandle(
            wotan.find("wotan_stats_t_test_two_sample").orElseThrow(),
            FunctionDescriptor.of(JAVA_INT, ADDRESS, JAVA_LONG, ADDRESS, JAVA_LONG,
                JAVA_DOUBLE, JAVA_INT, JAVA_INT, JAVA_DOUBLE, ADDRESS));
        MethodHandle lastError = linker.downcallHandle(
            wotan.find("wotan_last_error").orElseThrow(), FunctionDescriptor.of(ADDRESS));

        double[] a = {0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0};
        double[] b = {1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4};
        try (Arena arena = Arena.ofConfined()) {
            // wotan_stats_mean_test_result: 7 doubles
            MemorySegment r = arena.allocate(7 * 8);
            int status = (int) tTest.invokeExact(arena.allocateArray(JAVA_DOUBLE, a), (long) a.length,
                arena.allocateArray(JAVA_DOUBLE, b), (long) b.length, 0.0, 0, 0, 0.95, r);
            if (status != 0) {
                MemorySegment msg = ((MemorySegment) lastError.invokeExact()).reinterpret(512);
                throw new RuntimeException(msg.getUtf8String(0));
            }
            System.out.printf(java.util.Locale.ROOT, "t = %.4f, df = %.2f, p = %.4f%n",
                r.getAtIndex(JAVA_DOUBLE, 0), r.getAtIndex(JAVA_DOUBLE, 2), r.getAtIndex(JAVA_DOUBLE, 1));
        }
    }
}
```

```
javac --release 21 --enable-preview TTest.java
java --enable-preview --enable-native-access=ALL-UNNAMED TTest
```

```
t = -1.8608, df = 17.78, p = 0.0794
```

Java 22 renamed two methods: `allocateArray` is `allocateFrom` and `getUtf8String` is `getString`. A pointer returned by Wotan (an error message, borrowed draws) arrives as a segment of length zero; `reinterpret` gives it a length. The `jextract` tool generates the handles and struct layouts from `wotan.h`.

## 8. Your own log density

`wotan_bayes_sample` runs NUTS (or Metropolis, slice sampling, variational inference) on a log density you write in your own language. You pass a function pointer of type `wotan_bayes_log_density`:

```c
typedef double (*wotan_bayes_log_density)(const double *x, double *grad, int64_t dim, void *user);
```

It returns the log density at `x` up to a constant. With `has_gradient` set in the options it also writes the gradient into `grad` when `grad` is not NULL. `grad` is NULL when only the value is needed. Without `has_gradient`, Wotan takes central differences, which costs 2 · dim extra calls per gradient. `user` is passed through unchanged, for your data.

Continuing the Python example of section 5, a correlated normal written in Python:

```python
class SampleOptions(C.Structure):
    _fields_ = [("struct_size", I64), ("sampler", I32), ("chains", I32), ("warmup", I32),
                ("draws", I32), ("has_gradient", I32), ("serial", I32), ("seed", U64),
                ("init_radius", D), ("init", DP)]

LOGP = C.CFUNCTYPE(D, DP, DP, I64, P)
lib.wotan_bayes_sample.argtypes = [LOGP, P, I64, C.POINTER(SampleOptions), C.POINTER(P)]
lib.wotan_bayes_sample_dims.argtypes = [P, C.POINTER(I64), C.POINTER(I64), C.POINTER(I64)]
lib.wotan_bayes_sample_draws.argtypes = [P]
lib.wotan_bayes_sample_draws.restype = DP
lib.wotan_bayes_sample_free.argtypes = [P]

RHO = 0.9

@LOGP
def logp(x, grad, dim, user):
    x0, x1 = x[0], x[1]
    d = 1.0 - RHO * RHO
    if grad:
        grad[0] = -(x0 - RHO * x1) / d
        grad[1] = -(x1 - RHO * x0) / d
    return -0.5 * (x0 * x0 - 2.0 * RHO * x0 * x1 + x1 * x1) / d

o = SampleOptions()
lib.wotan_bayes_sample_options_init(C.byref(o))
o.has_gradient, o.seed = 1, 7
h = P()
if lib.wotan_bayes_sample(logp, None, 2, C.byref(o), C.byref(h)):
    raise RuntimeError(lib.wotan_last_error().decode())
chains, draws, dim = I64(), I64(), I64()
lib.wotan_bayes_sample_dims(h, C.byref(chains), C.byref(draws), C.byref(dim))
# a view of wotan's memory, valid until the handle is freed
x = np.ctypeslib.as_array(lib.wotan_bayes_sample_draws(h),
                          shape=(chains.value, draws.value, dim.value)).copy()
lib.wotan_bayes_sample_free(h)
flat = x.reshape(-1, 2)
print(f"{x.shape}: means {flat.mean(axis=0).round(3)}, correlation {np.corrcoef(flat.T)[0, 1]:.3f}")
```

```
(4, 1000, 2): means [-0.059 -0.067], correlation 0.900
```

**Threads.** The chains run in parallel, so the function is called from several of Wotan's worker threads at once. It must not change shared state without a lock. Set `serial = 1` to run the chains one after another on the calling thread. In Python, each call takes the GIL, so the chains take turns and a Python log density is no faster with four chains than with one. That is fine for small models. For large ones, write the density in C, Rust or Numba, or use the models Wotan has built in, such as `wotan_bayes_glm`. Java and Rust callbacks run truly in parallel.

**Errors in the callback.** Return NaN or −infinity for a point outside the support. Do not let an exception or a panic cross into Wotan: in Python, `ctypes` prints the exception and returns 0; in Rust, catch panics with `std::panic::catch_unwind`.

## 9. Extending the interface

This section is for Wotan developers.

**The generator.** `tools/capi_gen` reads the packages listed in its `PACKAGES` table with Odin's parser (`core:odin/parser`). For each public procedure whose signature has a C form, it writes an exported wrapper into `wotan/capi/gen_<package>.odin`. It then reads every file of `wotan/capi`, the hand-written ones and the generated ones, and writes `wotan/capi/wotan.h` from their exported procedures, types, constants and comments. After changing `wotan/capi` or a wrapped package, run it from the repository root:

```
odin run tools/capi_gen/cmd
```

```
stats: 392 procedures wrapped
left out:
     1  array result
     4  fixed array
     4  generic
    35  other
   204  pointer
     2  procedure
    18  result: other
     4  result: struct holding slices (needs a handle)
    35  slice of another type
    37  struct or enum with other fields
    72  type of another package (DataFrame, Matrix, ...)
written: wotan\capi\gen_stats.odin
written: wotan\capi\wotan.h
```

`odin run tools/capi_gen/cmd -- -check` only reports whether the files are current, and the test `capi_test` fails when they are not. Never edit `gen_*.odin` or `wotan.h` by hand.

**What gets wrapped.** A procedure is wrapped when every parameter is `f64`, `int`, `bool`, an enum of the package, `[]f64`, `[]int`, `[][]f64`, a struct of such numbers (passed field by field), the allocator or `#caller_location` (both left out in C). Its results must be numbers, enums or structs of numbers, nested structs and fixed arrays of `f64` or `int`. A last result `ok: bool` becomes the status. The report above counts the procedures left out by their first obstacle. Most take a pointer to a result struct (the `*_destroy` and `*_predict` procedures of fitted models) or a DataFrame. Those need handles and are written by hand.

**The tables in the generator.**

| Table | Purpose |
|---|---|
| `PACKAGES` | the packages to wrap, with the prefix of their C names |
| `EXCLUDE` | procedures to leave out although their signature has a C form |
| `OUTPUT_PARAMS` | slice parameters a procedure writes although their name does not start with `out` (`stats.chi_square_contingency.expected`); they become `out_<name>` in C, which makes them non-const in the header |

**Adding a package.** A wrapper hands its arguments to the Odin procedure unchanged. If that procedure asserts or indexes out of bounds on bad input, the process of the caller ends, and a Python user loses their session. Add a package to `PACKAGES` only after checking that its procedures report bad input through `ok` or NaN. In `stats` that holds: it has one assert in all its code, and its procedures check their arguments. The generator assumes that slice parameters are only read, apart from those named `out...` and those in `OUTPUT_PARAMS`. Check new packages for procedures that write into their inputs.

**Hand-written functions.** Write them in a file of `wotan/capi` named after the package (`bayes.odin`, `finance.odin`), and follow the rules the header generator relies on:

- Exported procedures use the `"c"` calling convention, carry `@(export, link_name = "wotan_<package>_<name>")` with the procedure's own name, and return a `Status` when they can fail.
- The first statement sets the context: `context = runtime.default_context()`. Roll temp memory back with `runtime.DEFAULT_TEMP_ALLOCATOR_TEMP_GUARD()`, never `free_all`, so that an Odin caller on the same thread keeps its own temp memory.
- Types are named `<Package>_<Type>` and enums are `enum i32`. A struct whose fields all have a C type becomes a C struct. Any other struct becomes an opaque handle, for example one that holds a Wotan result with `using fit: bay.Bayes_Glm`.
- Pointer parameters the function writes are named `out...` (or `grad` in a log density); all others are `const` in C.
- Check every input before Wotan sees it, with `_slice`, `_slices` and `_read_options` from `capi.odin`, and report through `_fail(status, message)`.
- Set a random generator for a seed at function scope. A `context` change inside an `if` block ends with the block.
- The comment above a declaration becomes its comment in the header, and a trailing comment on a struct field becomes the field's comment.

The generator fails with a message when two declarations would get the same C name or a parameter has no C type.

## 10. Accuracy and validation

- **The interface changes no bit.** Five programs ran the same computations: native Odin calling Wotan directly, and C (gcc), Python (`ctypes`), Rust (`rustc`) and Java 21 through the DLL. They printed the raw bits of every result: the t-test, Black–Scholes prices and Greeks, the draws, summaries and posterior means of a seeded Bayesian GLM, and NUTS draws of a log density written in each language. All five printed the same bits. The callbacks of the other languages ran on Wotan's worker threads.
- **The values are right.** The t-test matches scipy's `ttest_ind(equal_var = False)` within 7e-16. Black–Scholes prices and Greeks match the closed form exactly. The GLM's posterior means and standard deviations on the Challenger data are within 0.84 Monte Carlo standard errors of the exact posterior (from quadrature), with R-hat below 1.001.
- **Threads.** Eight host threads fitting the same seeded GLM at once got the same bits as one thread. Each thread got its own error message.
- **Memory.** 300 fits in a row with create and free left the process memory unchanged.
- **The test.** `capi_test` (see the [test catalog](test_catalog.md)) runs in the test suite. It checks that the generated files are current, compares generated and hand-written functions with the Odin procedures they wrap bit for bit, and covers every error path and the options versioning.

## 11. Limits

- **Platforms.** Built and tested on Windows x64 only. Linux and macOS builds should need only the output name, but have not been tried.
- **Coverage.** Only `stats` is generated. Of the other packages, the interface has Bayesian GLMs, MCMC on your own log density and Black–Scholes. DataFrames, fitted models (`*_predict`, `*_destroy`) and procedures that return arrays need handles and are not in it yet.
- **Crashes instead of errors.** Inputs are checked at the boundary. A bug in Wotan that asserts or indexes out of bounds still ends the calling process, as it ends an Odin program.
- **Memory of the thread pool.** Each worker thread keeps about 4 MB of scratch memory. After the first parallel call on a machine with 16 logical processors the process holds about 70 MB more. `wotan_set_max_threads(1)` avoids the pool.
- **Callbacks in Python** run one at a time because of the GIL (section 8).

## 12. Quick reference

**Library**

| Function | Purpose |
|---|---|
| `wotan_api_version()` | the interface version of the loaded library |
| `wotan_last_error()` | the message of the last failure on this thread |
| `wotan_set_max_threads(n)` | cap Wotan's worker threads (0 = all, 1 = serial) |

**Generated (`stats`)**: `wotan_stats_<procedure>` for 392 procedures of the [statistics guide](stats_guide.md). Search `wotan.h` for a procedure's name.

**Hand-written**

| Function | Purpose |
|---|---|
| `wotan_bayes_sample_options_init(o)` | defaults for `wotan_bayes_sample_options` |
| `wotan_bayes_sample(f, user, dim, options, &h)` | MCMC on your log density → handle |
| `wotan_bayes_sample_dims(h, &chains, &draws, &dim)` | the shape of the draws |
| `wotan_bayes_sample_draws(h)` | the draws, `[(c * draws + i) * dim + j]` (borrowed) |
| `wotan_bayes_sample_summary(h, j, prob, &s)` | mean, sd, intervals, MCSE, ESS, R-hat of coordinate `j` |
| `wotan_bayes_sample_divergences(h)` | NUTS divergent transitions |
| `wotan_bayes_sample_free(h)` | free the handle |
| `wotan_bayes_glm_options_init(o)` | defaults for `wotan_bayes_glm_options` |
| `wotan_bayes_glm(x, y, n, p, family, options, &h)` | a Bayesian GLM sampled by NUTS → handle |
| `wotan_bayes_glm_dims(h, &draws, &q, &slope_index)` | draws, parameters per draw, where the slopes start |
| `wotan_bayes_glm_draws(h)` | the draws, `[s * q + j]` (borrowed) |
| `wotan_bayes_glm_summary(h, j, &s)` | the summary of parameter `j` |
| `wotan_bayes_glm_mean(h, x_new, p, group, out, out_len)` | draws of the mean response at `x_new` |
| `wotan_bayes_glm_free(h)` | free the handle |
| `wotan_finance_black_scholes(S, K, T, r, sigma, type, &g)` | price and Greeks of a European option |

**Rebuilding the interface**

| Command | Purpose |
|---|---|
| `odin run tools/capi_gen/cmd` | regenerate `gen_*.odin` and `wotan.h` |
| `odin run tools/capi_gen/cmd -- -check` | report whether they are current |
| `odin build wotan/capi -build-mode:dll -o:speed -linker:lld -out:wotan.dll` | build the library |
