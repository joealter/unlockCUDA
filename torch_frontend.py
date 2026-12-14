"""Fuse straight-line float32 PyTorch export graphs for Vulkan or OpenCL."""
import math
import torch
from translate import lower


def compile_graph(program, target='vk'):
    if target not in ('vk','cl'):
        raise ValueError('expected vk or cl')
    signature = program.graph_signature
    if any(s.kind.name != 'USER_INPUT' for s in signature.input_specs):
        raise ValueError('parameters and buffers are unsupported')
    if len(signature.output_specs)!=1 or signature.output_specs[0].kind.name!='USER_OUTPUT':
        raise ValueError('expected one unmutated output')
    values, inputs, lines = {}, [], []
    shape = None
    aten = torch.ops.aten
    binary = {aten.add.Tensor:'+',aten.sub.Tensor:'-',aten.mul.Tensor:'*'}

    def arg(x):
        if type(x) in (int,float) and abs(x)<=3.4e38 and math.isfinite(x):
            return str(float(x))+'f'
        if isinstance(x,torch.fx.Node) and x in values:
            return values[x]
        raise ValueError('unsupported operand')

    for node in program.graph.nodes:
        if node.op == 'output':
            if len(inputs) not in (1,2):
                raise ValueError('expected one or two inputs')
            result, = node.args[0]
            lines.append(f'dst[i] = {arg(result)};')
            params = ', '.join('const float *'+name for name in inputs)
            src = ('__global__ void fused('+params+', float *dst, int n) {\n'
                   'int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
                   'if (i < n) {\n'+'\n'.join(lines)+'\n}\n}')
            return lower(src,target,64)
        tensor = node.meta.get('val')
        if (not isinstance(tensor,torch.Tensor) or tensor.dtype != torch.float32
                or any(type(d)!=int for d in tensor.shape) or not tensor.numel()
                or not tensor.is_contiguous()):
            raise ValueError('expected dense static FP32 tensors')
        if shape is None:
            shape = tensor.shape
        if shape != tensor.shape:
            raise ValueError('broadcasting is unsupported')
        if node.op == 'placeholder':
            name = f'inp{len(inputs)}'
            inputs.append(name)
            values[node] = name+'[i]'
            continue
        if node.op != 'call_function' or node.kwargs:
            raise ValueError(f'unsupported call: {node.target}')
        if node.target in binary and len(node.args)==2:
            a,b = map(arg,node.args)
            expr = f'{a} {binary[node.target]} {b}'
        elif node.target == aten.silu.default:
            a = arg(node.args[0])
            expr = f'{a} / (1.0f + exp(-{a}))'
        elif node.target == aten.neg.default:
            expr = f'-({arg(node.args[0])})'
        else:
            raise ValueError(f'unsupported operator: {node.target}')
        name = f'v{len(lines)}'
        lines.append(f'float {name} = {expr};')
        values[node] = name
    raise ValueError('missing graph output')
