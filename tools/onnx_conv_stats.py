#!/usr/bin/env python3
"""Conv MAC counter that respects grouped convolution — no onnx package needed.

Parses the ONNX protobuf directly (just enough fields): node op_type/inputs/outputs and
the `group` attribute, initializer dims, and the shapes ONNX already recorded in
graph.value_info. Grouped convolutions multiply by the PER-GROUP input channels, which is
weight.dims[1]; using the total input channel count inflates depthwise layers by `group`.
"""
import sys
from struct import unpack_from


def read_varint(buf, i):
    shift = 0
    val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def fields(buf):
    """Yield (field_number, wire_type, value_or_slice) for one protobuf message."""
    i = 0
    n = len(buf)
    while i < n:
        key, i = read_varint(buf, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            v, i = read_varint(buf, i)
            yield fn, wt, v
        elif wt == 1:
            yield fn, wt, buf[i:i + 8]
            i += 8
        elif wt == 2:
            ln, i = read_varint(buf, i)
            yield fn, wt, buf[i:i + ln]
            i += ln
        elif wt == 5:
            yield fn, wt, buf[i:i + 4]
            i += 4
        else:
            raise ValueError(f'wire type {wt}')


def packed_ints(buf):
    out = []
    i = 0
    while i < len(buf):
        v, i = read_varint(buf, i)
        out.append(v)
    return out


def tensor_dims(buf):
    dims = []
    for fn, wt, val in fields(buf):
        if fn == 1:
            dims.extend(packed_ints(val) if wt == 2 else [val])
    return dims


def value_info(buf):
    name = None
    dims = []
    for fn, wt, val in fields(buf):
        if fn == 1 and wt == 2:
            name = val.decode('utf8', 'replace')
        elif fn == 2:
            for fn2, wt2, v2 in fields(val):          # TypeProto
                if fn2 == 1:                           # tensor_type
                    for fn3, wt3, v3 in fields(v2):    # Tensor
                        if fn3 == 2:                   # shape
                            for fn4, wt4, v4 in fields(v3):
                                if fn4 == 1:           # dim
                                    d = 0
                                    for fn5, wt5, v5 in fields(v4):
                                        if fn5 == 1:
                                            d = v5
                                    dims.append(d)
    return name, dims


def node_info(buf):
    ins, outs, op, group = [], [], None, 1
    for fn, wt, val in fields(buf):
        if fn == 1:
            ins.append(val.decode('utf8', 'replace'))
        elif fn == 2:
            outs.append(val.decode('utf8', 'replace'))
        elif fn == 4:
            op = val.decode('utf8', 'replace')
        elif fn == 5:
            aname, ival = None, None
            for fn2, wt2, v2 in fields(val):
                if fn2 == 1:
                    aname = v2.decode('utf8', 'replace')
                elif fn2 == 3:
                    ival = v2
            if aname == 'group' and ival:
                group = ival
    return op, ins, outs, group


def main(path):
    data = open(path, 'rb').read()
    graph = None
    for fn, wt, val in fields(data):
        if fn == 7:
            graph = val
            break
    if graph is None:
        raise SystemExit('no graph')
    nodes, inits, shapes = [], {}, {}
    for fn, wt, val in fields(graph):
        if fn == 1:
            nodes.append(node_info(val))
        elif fn == 5:
            name, dims = None, []
            for fn2, wt2, v2 in fields(val):
                if fn2 == 1:
                    dims.extend(packed_ints(v2) if wt2 == 2 else [v2])
                elif fn2 == 8:
                    name = v2.decode('utf8', 'replace')
            if name:
                inits[name] = dims
        elif fn in (11, 12, 13):
            name, dims = value_info(val)
            if name:
                shapes[name] = dims
    total = 0
    grouped = 0
    convs = 0
    rows = []
    for op, ins, outs, group in nodes:
        if op != 'Conv' or len(ins) < 2 or not outs:
            continue
        convs += 1
        w = inits.get(ins[1])
        out = shapes.get(outs[0])
        inp = shapes.get(ins[0])
        if not w or not out or len(w) != 4 or len(out) != 4:
            print(f'  ? unshaped conv {outs[0]} w={w} out={out}')
            continue
        cin_g = w[1]                      # per-group input channels
        mac = out[0] * out[1] * out[2] * out[3] * w[2] * w[3] * cin_g
        total += mac
        if group > 1:
            grouped += 1
        rows.append((mac, outs[0], out, w, group, inp))
    rows.sort(reverse=True)
    print(f'{path}: {convs} convs ({grouped} grouped)')
    print(f'  Conv MAC (per-group rule): {total:,} = {total/1e6:.2f} M = {total/1e9:.3f} GMAC')
    for mac, name, out, w, g, inp in rows[:4]:
        print(f'  {mac/1e6:9.3f} MMAC  out={out} w={w} group={g} in={inp}')
    return total


if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(p)
