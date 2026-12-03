import sys
import numpy as np
import onnx
from onnx import numpy_helper, helper

def count(path, W, H):
    m = onnx.load(path, load_external_data=False)
    # force static input size
    inp = m.graph.input[0]
    dims = inp.type.tensor_type.shape.dim
    vals = [1, 3, H, W]
    for d, v in zip(dims, vals):
        d.ClearField('dim_param')
        d.dim_value = v
    try:
        inf = onnx.shape_inference.infer_shapes(m, strict_mode=False)
        shp = {}
        for vi in list(inf.graph.input) + list(inf.graph.value_info) + list(inf.graph.output):
            tt = vi.type.tensor_type
            shp[vi.name] = [d.dim_value if d.HasField('dim_value') else -1 for d in tt.shape.dim]
        for i in m.graph.initializer:
            shp[i.name] = list(i.dims)
        ok = True
    except Exception as e:
        print('infer failed', e); return
    def numel(d):
        n = 1
        for x in d:
            if x <= 0: return -1
            n *= x
        return n
    total = 0
    per = {}
    unknown = []
    for n in m.graph.node:
        op, ins, outs = n.op_type, list(n.input), list(n.output)
        on = numel(shp.get(outs[0], [])) if outs else -1
        mac = 0
        if op == 'Conv':
            w = shp.get(ins[1])
            if w and on > 0:
                mac = on * w[2] * w[3] * shp[ins[0]][1]
        elif op == 'ConvTranspose':
            w, xi = shp.get(ins[1]), shp.get(ins[0])
            if w and xi and len(xi) == 4:
                mac = numel(xi) * w[1] * w[2] * w[3]
        elif op in ('MatMul', 'MatMulNBits'):
            a, b = shp.get(ins[0]), shp.get(ins[1])
            if a and b and len(a) >= 2 and len(b) >= 2:
                mac = numel(a[:-1]) * b[-1]
        if mac > 0:
            per[op] = per.get(op, 0) + mac
            total += mac
        elif op in ('MatMulNBits', 'MatMul', 'Conv'):
            unknown.append((op, [shp.get(i) for i in ins[:2]], [shp.get(o) for o in outs[:1]]))
    print(f'{path.split("/")[-1]}  {W}x{H}: {total/1e9:.2f} GMAC ({2*total/1e9:.1f} GFLOP)  ops={dict(per)}')
    if unknown:
        print('   unshaped:', unknown[:4])
    # output shape
    return total

path = sys.argv[1]
for (W, H) in [(518, 350), (448, 448), (322, 322), (294, 196), (224, 224), (196, 112), (140, 140), (112, 112)]:
    count(path, W, H)
