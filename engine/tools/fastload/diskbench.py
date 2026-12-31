#!/usr/bin/env python3
"""CPU-side storage and host-memory measurements for FAST-LOAD.md.

Read-only on one synthetic file. Never drops the system page cache: it only
asks the kernel to forget this file's own pages (POSIX_FADV_DONTNEED).
Run:  python3 -I diskbench.py synth8g.bin [test ...]
"""
import mmap, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

GIB = 1 << 30
MIB = 1 << 20
PATH = sys.argv[1]
ONLY = set(sys.argv[2:])
SIZE = os.path.getsize(PATH)
BUFFERED = min(3 * GIB, SIZE)  # keep page-cache pressure on the shared box small


def forget():
    fd = os.open(PATH, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def report(name, nbytes, wall, cpu):
    print(f"{name:58s} {nbytes / GIB:5.1f} GiB {wall:7.2f} s {nbytes / GIB / wall:6.2f} GiB/s  cpu {cpu:5.2f} s", flush=True)


def timed(name, nbytes, fn):
    if ONLY and not any(name.startswith(o) for o in ONLY):
        return
    w, c = time.perf_counter(), time.process_time()
    fn()
    report(name, nbytes, time.perf_counter() - w, time.process_time() - c)


def direct(bs, threads, total):
    """O_DIRECT pread of `total` bytes in bs blocks, block i handled by thread i % threads."""
    fd = os.open(PATH, os.O_RDONLY | os.O_DIRECT)
    blocks = total // bs

    def work(t):
        buf = mmap.mmap(-1, bs)
        for i in range(t, blocks, threads):
            assert os.preadv(fd, [buf], i * bs) == bs
        buf.close()

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(work, range(threads)))
    os.close(fd)


def buffered(bs, advice):
    fd = os.open(PATH, os.O_RDONLY)
    if advice is not None:
        os.posix_fadvise(fd, 0, 0, advice)
    buf = mmap.mmap(-1, bs)
    for off in range(0, BUFFERED, bs):
        os.preadv(fd, [buf], off)
    os.close(fd)


def touch(mm):
    # one byte per 4 KiB page: forces every page to be faulted in, copies nothing
    return int(np.frombuffer(mm, dtype=np.uint8)[::4096].sum())


def mapped(flags, advice, action, dst=None):
    fd = os.open(PATH, os.O_RDONLY)
    mm = mmap.mmap(fd, BUFFERED, flags=mmap.MAP_SHARED | flags, prot=mmap.PROT_READ)
    if advice is not None:
        mm.madvise(advice)
    if action == "touch":
        touch(mm)
    elif action == "copy":
        src = np.frombuffer(mm, dtype=np.uint8)
        step = 64 * MIB
        for off in range(0, BUFFERED, step):
            np.copyto(dst[off:off + step], src[off:off + step])
        del src
    mm.close()
    os.close(fd)


def anon(n, huge):
    m = mmap.mmap(-1, n)
    if huge:
        m.madvise(mmap.MADV_HUGEPAGE)
    return m


def first_touch(n, huge):
    m = anon(n, huge)
    a = np.frombuffer(m, dtype=np.uint8)
    a[::4096] = 1
    del a
    m.close()


def main():
    print(f"file {PATH} {SIZE / GIB:.1f} GiB; buffered tests use the first {BUFFERED / GIB:.0f} GiB")

    # A/B: raw device through the filesystem, page cache bypassed
    for bs in (128 * 1024, MIB, 4 * MIB, 16 * MIB, 64 * MIB):
        timed(f"direct  1 thread  bs={bs // 1024}K", 4 * GIB, lambda: direct(bs, 1, 4 * GIB))
    for th in (2, 4, 8):
        for bs in (MIB, 4 * MIB, 16 * MIB):
            timed(f"direct  {th} threads bs={bs // 1024}K", SIZE, lambda: direct(bs, th, SIZE))

    # C: buffered read(), cold then warm
    forget()
    timed("buffered cold read() bs=1M default readahead", BUFFERED, lambda: buffered(MIB, None))
    timed("buffered warm read() bs=1M", BUFFERED, lambda: buffered(MIB, None))
    forget()
    timed("buffered cold read() bs=1M FADV_SEQUENTIAL", BUFFERED, lambda: buffered(MIB, os.POSIX_FADV_SEQUENTIAL))
    forget()
    timed("buffered cold read() bs=16M FADV_SEQUENTIAL", BUFFERED, lambda: buffered(16 * MIB, os.POSIX_FADV_SEQUENTIAL))

    # D: mmap, cold
    forget()
    timed("mmap cold touch default", BUFFERED, lambda: mapped(0, None, "touch"))
    forget()
    timed("mmap cold touch MADV_SEQUENTIAL", BUFFERED, lambda: mapped(0, mmap.MADV_SEQUENTIAL, "touch"))
    forget()
    timed("mmap cold touch MADV_WILLNEED", BUFFERED, lambda: mapped(0, mmap.MADV_WILLNEED, "touch"))
    forget()
    timed("mmap cold MAP_POPULATE (no touch)", BUFFERED, lambda: mapped(mmap.MAP_POPULATE, None, None))
    # D: mmap, warm (file now cached by the populate above)
    timed("mmap warm touch default (minor faults)", BUFFERED, lambda: mapped(0, None, "touch"))
    timed("mmap warm MAP_POPULATE + touch", BUFFERED, lambda: mapped(mmap.MAP_POPULATE, None, "touch"))

    # E: the host copy the engine does today: warm mapping -> staging buffer
    for huge in (False, True):
        m = anon(BUFFERED, huge)
        dst = np.frombuffer(m, dtype=np.uint8)
        dst[::4096] = 1  # prefault so the timing is the copy alone
        tag = "2M THP" if huge else "4K"
        timed(f"mmap warm copy -> prefaulted anon {tag}", BUFFERED, lambda: mapped(0, None, "copy", dst))
        timed(f"mmap warm MAP_POPULATE copy -> anon {tag}", BUFFERED, lambda: mapped(mmap.MAP_POPULATE, None, "copy", dst))
        src = anon(GIB, huge)
        s = np.frombuffer(src, dtype=np.uint8)
        s[::4096] = 1
        timed(f"memcpy anon -> anon {tag} (1 thread)", 8 * GIB, lambda: [np.copyto(dst[:GIB], s) for _ in range(8)])
        del s, dst
        src.close()
        m.close()
    forget()

    # F: cost of making a staging buffer
    timed("first touch 2 GiB anon 4K pages", 2 * GIB, lambda: first_touch(2 * GIB, False))
    timed("first touch 2 GiB anon MADV_HUGEPAGE", 2 * GIB, lambda: first_touch(2 * GIB, True))


main()
