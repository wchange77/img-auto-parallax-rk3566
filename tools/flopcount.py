#!/usr/bin/env python3
"""Count parameters + MACs of an ONNX graph using onnx shape inference.

Handles the op mix these depth models use: Conv, ConvTranspose, MatMul, MatMulNBits,
Gemm, plus per-op elementwise cloud counts (reported separately as non-MAC ops).
"""
import sys
from collections import Counter

import numpy as np
import onnx
from onnx import numpy_helper


def tensor_shapes(model):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    shapes = {}
    def take(vis):
        for vi in vis:
            tt = vi.type.tensor_type
            if not tt.HasField('shape'):
                continue
            dims = []
            for d in tt.shape.dim:
                if d.HasField('dim_value'):
                    dims.append(int(d.dim_value))
                else:
                    dims.append(-1)
            shapes[vi.name] = dims
    take(inferred.graph.input)
    take(inferred.graph.value_info)
    take(inferred.graph.output)
    for init in inferred.graph.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def numel(dims):
    n = 1
    for d in dims:
        if d <= 0:
            return -1
        n *= d
    return n


def main(path):
    model = onnx.load(path, load_external_data=False)
    shapes = tensor_shapes(model)
    inits = {i.name: i for i in model.graph.initializer}

    macs = Counter()
    out_elems = Counter()
    params = 0
    for init in model.graph.initializer:
        params += int(np.prod(init.dims)) if len(init.dims) else 1

    total_macs = 0
    unknown = []
    for node in model.graph.node:
        op = node.op_type
        ins = list(node.input)
        outs = list(node.output)
        on = numel(shapes.get(outs[0], [])) if outs else -1
        if on > 0:
            out_elems[op] += on
        m = 0
        if op == 'Conv':
            w = shapes.get(ins[1])
            if w and on > 0:
                kh, kw = (w[2], w[3]) if len(w) == 4 else (1, 1)
                cin_g = shapes[ins[0]][1] if shapes.get(ins[0]) else w[1]
                m = on * kh * kw * cin_g
        elif op == 'ConvTranspose':
            w = shapes.get(ins[1])
            xi = shapes.get(ins[0])
            if w and xi and len(xi) == 4:
                m = numel(xi) * w[1] * w[2] * w[3]
        elif op in ('MatMul', 'MatMulNBits'):
            a = shapes.get(ins[0])
            b = shapes.get(ins[1])
            if a and b and len(a) >= 2 and len(b) >= 2:
                m = numel(a[:-1]) * b[-1]
        elif op == 'Gemm':
            a = shapes.get(ins[0])
            b = shapes.get(ins[1])
            if a and b:
                m = a[-2] * b[-1] * a[-1] if len(a) == 2 else numel(a) * b[-1]
        if m > 0:
            macs[op] += m
            total_macs += m
        elif op not in ('Constant', 'Identity', 'Reshape', 'Flatten', 'Squeeze', 'Unsqueeze',
                        'Transpose', 'Concat', 'Cast', 'Shape', 'Gather', 'Slice', 'ConstantOfShape',
                        'Expand', 'Add', 'Mul', 'Sub', 'Div', 'Relu', 'Sigmoid', 'Tanh', 'Softmax',
                        'LayerNormalization', 'Resize', 'Upsample', 'Pad', 'MaxPool', 'AveragePool',
                        'GlobalAveragePool', 'ReduceMean', 'Where', 'Split', 'Erf', 'Pow', 'Sqrt',
                        'Clip', 'Neg', 'Exp', 'LeakyRelu', 'Elu', 'PRelu'):
            unknown.append((op, ins[:2], outs[:1]))

    ops = Counter(n.op_type for n in model.graph.node)
    io = [(i.name, shapes.get(i.name), i.type.tensor_type.elem_type) for i in model.graph.input]
    out = [(o.name, shapes.get(o.name), o.type.tensor_type.elem_type) for o in model.graph.output]

    print(f'== {path}')
    print(f'params: {params/1e6:.2f} M   nodes: {len(model.graph.node)}   graph bytes: {len(model.SerializeToString())/1e6:.1f} MB')
    print('inputs :', io)
    print('outputs:', out)
    print('op histogram:', dict(ops.most_common()))
    print('MACs total: %.2f GMAC (%.2f GFLOP)' % (total_macs/1e9, 2*total_macs/1e9))
    for op, v in macs.most_common():
        print(f'  {op:16s} {v/1e9:8.3f} GMAC')
    print('non-MAC output elems (top):', [(k, int(v)) for k, v in out_elems.most_common(6)])
    if unknown:
        print('unclassified ops:', unknown[:12])


if __name__ == '__main__':
    for p in sys.argv[1:]:
        main(p)
