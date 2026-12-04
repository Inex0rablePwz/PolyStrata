#!/usr/bin/env python3
# Print GGUF metadata keys (+ small values) matching a filter. Parses the header only.
# gguf.h types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64
import struct, sys

path, filt = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
SCALAR = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<B',
          10: '<Q', 11: '<q', 12: '<d'}
T_STRING, T_ARR = 8, 9

with open(path, 'rb') as f:
    buf = f.read(1 << 21)
assert buf[:4] == b'GGUF'
ver = struct.unpack_from('<I', buf, 4)[0]
nkv = struct.unpack_from('<Q', buf, 8)[0]
ntensor = struct.unpack_from('<Q', buf, 16)[0]
off = 24 if ver == 3 else 32

def rstr(off):
    n = struct.unpack_from('<Q', buf, off)[0]; off += 8
    return buf[off:off+n].decode('utf-8', 'replace'), off + n

def ritem(off, t):
    if t == T_STRING:
        return rstr(off)
    fmt = SCALAR[t]
    return struct.unpack_from(fmt, buf, off)[0], off + struct.calcsize(fmt)

def rval(off):
    t = struct.unpack_from('<I', buf, off)[0]; off += 4
    if t == T_ARR:
        at = struct.unpack_from('<I', buf, off)[0]; off += 4
        n = struct.unpack_from('<Q', buf, off)[0]; off += 8
        vals = []
        for _ in range(n):
            v, off = ritem(off, at)
            if len(vals) < 24:
                vals.append(v)
        return ('arr', at, n, vals), off
    return ritem(off, t)

for i in range(nkv):
    k, off = rstr(off)
    v, off = rval(off)
    if filt and filt not in k:
        continue
    if isinstance(v, tuple) and v and v[0] == 'arr':
        _, at, n, vals = v
        print("%-60s ARRAY(type=%d, n=%d) %s" % (k, at, n, vals))
    else:
        print("%-60s %s" % (k, v))
print('# nkv=%d ntensor=%d ver=%d header_bytes=%d' % (nkv, ntensor, ver, off))
