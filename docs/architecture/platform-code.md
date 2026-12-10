# Platform code

OS code lives only in `src/platform/` and `include/basalt/platform/`. Anywhere else there is no `__linux__`, `<sys/mman.h>`,
`<unistd.h>` or raw OS call (mmap, madvise, pread, pthread/affinity, fork/exec/pipe, dlopen, /proc or /sys reads).
`tools/check_platform_boundary.sh` enforces it. Each seam has a test in `tests/platform/`. Paths are UTF-8 and go through the
platform file calls.
