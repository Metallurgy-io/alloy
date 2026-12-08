#!/usr/bin/env python3
"""Independent MLX0.32.5 elementwise/view export/import conformance fixtures."""
import argparse
import hashlib
import importlib.metadata
import json
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--family',choices=('all','slice','broadcast','reduction','indexed','layout','runtime'),default='all')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        parser.error('requires a new external output directory')
    import mlx.core as mx
    assert mx.__version__ == importlib.metadata.version('mlx') == '0.32.5'
    def scatter_set(x):
        result = mx.asarray(x,copy=True)
        result[mx.array([0,2],dtype=mx.int32)] = mx.array([8.,9.])
        return result

    def slice_set(x):
        y = mx.array(x)
        y[1:3] = mx.array([8.,9.])
        return y
    def slice_reverse(x):
        y = mx.array(x)
        y[::-1] = x
        return y
    def slice_empty(x):
        y = mx.array(x)
        y[2:2] = x[:0]
        return y
    def slice_matrix(x):
        y = x.reshape(2,2)
        y[:,1:2] = mx.array([[8.],[9.]])
        return y

    def masked(x, mask, values):
        y = mx.array(x)
        y[mask] = values
        return y
    def masked_batch(x):
        rows = x.reshape(2,2)
        return mx.vmap(lambda a,m,v:masked(a,m,v))(rows, rows%2==0, mx.array([[8.],[9.]]))

    functions = {
        'Add':lambda x:x+2, 'Subtract':lambda x:x-2, 'Multiply':lambda x:x*2,
        'Divide':lambda x:x/2, 'Remainder':lambda x:mx.remainder(x,2),
        'Power':lambda x:mx.power(x,2), 'Maximum':lambda x:mx.maximum(x,2),
        'Minimum':lambda x:mx.minimum(x,2), 'LogAddExp':lambda x:mx.logaddexp(x,-float('inf')),
        'DivMod':lambda x:mx.divmod(x,2), 'Equal':lambda x:x==2,
        'NotEqual':lambda x:x!=2, 'Greater':lambda x:x>2, 'GreaterEqual':lambda x:x>=2,
        'Less':lambda x:x<2, 'LessEqual':lambda x:x<=2,
        'LogicalAnd':lambda x:mx.logical_and(x,mx.array([True,False,True,False])),
        'LogicalOr':lambda x:mx.logical_or(x,mx.array([True,False,True,False])),
        'Negative':lambda x:-x, 'Sign':lambda x:mx.sign(x),
        'Square':lambda x:mx.square(x), 'Copy':lambda x:mx.asarray(x,copy=True),
        'StopGradient':lambda x:mx.stop_gradient(x), 'Conjugate':lambda x:mx.conjugate(x),
        'ReshapeInfer':lambda x:x.reshape(-1,2),
        'ReshapeEmpty':lambda x:x[:0].reshape(0,2),
        'Transpose':lambda x:x.reshape(2,2).transpose(1,0),
        'TransposeNegative':lambda x:x.reshape(2,2).transpose(-1,-2),
        'AsTypeF16':lambda x:x.astype(mx.float16),
        'AsTypeBF16':lambda x:x.astype(mx.bfloat16),
        'AsTypeInt32':lambda x:x.astype(mx.int32),
        'SliceForward':lambda x:x[1:4:2],
        'SliceReverse':lambda x:x[::-1],
        'SliceEmpty':lambda x:x[2:2],
        'SliceSingleton':lambda x:x[1:2],
        'SliceClipped':lambda x:x[-99:99:2],
        'SliceNegativeStride':lambda x:x[3:0:-2],
        'Broadcast':lambda x:mx.broadcast_to(x.reshape(1,4),(3,4)),
        'BroadcastDynamic':lambda x:mx.broadcast_arrays(x.reshape(1,4),x.reshape(4,1))[0],
        'BroadcastAxes':lambda x:mx.matmul(x.reshape(1,2,2),mx.ones((3,2,2))),
        'BroadcastScalar':lambda x:mx.broadcast_to(x[0],(2,3)),
        'BroadcastEmpty':lambda x:mx.broadcast_to(x[:0].reshape(0,1),(0,3)),
        'SumKeep':lambda x:x.reshape(2,2).sum(axis=0,keepdims=True),
        'Sum':lambda x:x.sum(), 'Prod':lambda x:x.prod(),
        'Min':lambda x:x.min(), 'Max':lambda x:x.max(),
        'All':lambda x:mx.all(x), 'Any':lambda x:mx.any(x),
        'SumInt8':lambda x:x.astype(mx.int8).sum(),
        'SumBool':lambda x:x.astype(mx.bool_).sum(),
        'ProdU8':lambda x:x.astype(mx.uint8).prod(),
        'SumEmpty':lambda x:x[:0].sum(), 'ProdEmpty':lambda x:x[:0].prod(),
        'AllEmpty':lambda x:mx.all(x[:0]), 'AnyEmpty':lambda x:mx.any(x[:0]),
        'FFTForward':lambda x:mx.fft.fft(x).real,
        'FFTImag':lambda x:mx.fft.fft(x).imag,
        'FFTInverse':lambda x:mx.fft.ifft(x).real,
        'FFTReal':lambda x:mx.fft.rfft(x).real,
        'FFTRealInverse':lambda x:mx.fft.irfft(x,n=6),
        'FFTRealInverseOdd':lambda x:mx.fft.irfft(x,n=7),
        'FFTMulti':lambda x:mx.fft.fftn(x.reshape(2,2),axes=(1,0)).real,
        'FFTReverse':lambda x:mx.fft.fft(x[::-1]).imag,
        'FFTPrime':lambda x:mx.fft.fft(x,n=7).real,
        'FFTNorm':lambda x:mx.fft.fft(x,norm='ortho').real,
        'HadamardBasic':lambda x:mx.hadamard_transform(x),
        'HadamardScale':lambda x:mx.hadamard_transform(x,scale=0.25),
        'HadamardReverse':lambda x:mx.hadamard_transform(x[::-1]),
        'HadamardHalf':lambda x:mx.hadamard_transform(x.astype(mx.float16)),
        'HadamardBFloat':lambda x:mx.hadamard_transform(x.astype(mx.bfloat16)),
        'Hadamard12':lambda x:mx.hadamard_transform(mx.tile(x,3)),
        'Hadamard20':lambda x:mx.hadamard_transform(mx.tile(x,5)),
        'Hadamard28':lambda x:mx.hadamard_transform(mx.tile(x,7)),
        'HadamardBatch':lambda x:mx.hadamard_transform(mx.stack([x,x+1])),
        'Conv1dStride':lambda x:mx.conv1d(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),stride=2,padding=1),
        'Conv1dDilated':lambda x:mx.conv1d(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),dilation=2),
        'ConvInputDilated':lambda x:mx.conv_general(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),input_dilation=2),
        'ConvFlipped':lambda x:mx.conv_general(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),flip=True),
        'ConvAsymmetric':lambda x:mx.conv_general(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),padding=([1],[2])),
        'ConvNegativePadding':lambda x:mx.conv_general(x.reshape(1,4,1),mx.array([[[1.],[2.]]]),padding=([-1],[1])),
        'ConvGroups':lambda x:mx.conv1d(x.reshape(1,2,2),mx.array([[[1.]],[[2.]]]),groups=2),
        'Conv2d':lambda x:mx.conv2d(x.reshape(1,2,2,1),mx.ones((1,2,2,1))),
        'Conv3d':lambda x:mx.conv3d(x.reshape(1,1,2,2,1),mx.ones((1,1,2,2,1))),
        'ConvHalf':lambda x:mx.conv1d(x.astype(mx.float16).reshape(1,4,1),mx.ones((1,2,1),dtype=mx.float16)),
        'ConvBFloat':lambda x:mx.conv1d(x.astype(mx.bfloat16).reshape(1,4,1),mx.ones((1,2,1),dtype=mx.bfloat16)),
        'Conv1d':lambda x:mx.conv1d(x.reshape(1,4,1),mx.array([[[1.],[2.]]])),
        'ViewU32':lambda x:x.view(mx.uint32),
        'ViewU8':lambda x:x.view(mx.uint8),
        'ViewU16':lambda x:x.view(mx.uint16),
        'ViewU64':lambda x:x.view(mx.uint64).view(mx.uint32),
        'ViewRoundtrip':lambda x:x.view(mx.uint8).view(mx.float32),
        'ViewTranspose':lambda x:x.reshape(2,2).T.view(mx.uint8),
        'ViewReverse':lambda x:x[::-1].view(mx.uint16),
        'ViewEmpty':lambda x:x[:0].view(mx.uint8),
        'ViewScalar':lambda x:x[0].view(mx.uint32),
        'ViewBool':lambda x:(x.astype(mx.uint32)&1).view(mx.bool_),
        'ViewBoolRoundtrip':lambda x:(x>2).view(mx.uint8).view(mx.bool_),
        'ViewLowBits':lambda x:(x.astype(mx.uint32)+0x3f800001).view(mx.float32),
        'DependsPadFailure':lambda x:mx.depends([x],[mx.pad(x[0],(),constant_values=9)])[0],
        'DependsSingle':lambda x:mx.depends([x],[x+1])[0],
        'DependsMultiple':lambda x:mx.depends([x,x[:2],x.astype(mx.int32)],[x.sum()]),
        'DependsShared':lambda x:mx.depends([x,x],[x+1]),
        'DependsChain':lambda x:mx.depends(mx.depends([x],[x+1]),[x*2])[0],
        'DependsEmpty':lambda x:mx.depends([x[:0]],[x.sum()])[0],
        'MaskedConstant':lambda x:masked(x,mx.array([True,False,True,False]),mx.array([8.,9.])),
        'MaskedAll':lambda x:masked(x,mx.array([True]*4),x[::-1]),
        'MaskedNone':lambda x:masked(x,mx.array([False]*4),mx.array([],dtype=mx.float32)),
        'MaskedEmpty':lambda x:masked(x[:0],mx.array([],dtype=mx.bool_),mx.array([],dtype=mx.float32)),
        'MaskedScalarTrue':lambda x:masked(x[0],True,8.),
        'MaskedScalarFalse':lambda x:masked(x[0],False,mx.array([],dtype=mx.float32)),
        'MaskedRows':lambda x:masked(x.reshape(2,2),mx.array([True,False]),mx.array([[8.,9.]])),
        'MaskedRowsBroadcast':lambda x:masked(x.reshape(2,2),mx.array([True,False]),mx.array([8.,9.])),
        'MaskedNoncontiguous':lambda x:masked(x,x>2,x[::-1]),
        'MaskedF16':lambda x:masked(x.astype(mx.float16),mx.array([True,False,True,False]),mx.array([8.,9.])),
        'MaskedBool':lambda x:masked(x>2,mx.array([True,False,True,False]),mx.array([True,False])),
        'RuntimeMasked':lambda x:masked(x,x>2,mx.array([8.,9.])),
        'RuntimeMaskedEmpty':lambda x:masked(x,x>4,mx.array([],dtype=mx.float32)),
        'RuntimeMaskedReverse':lambda x:masked(x,(x>2)[::-1],mx.array([8.,9.])),
        'RuntimeMaskBatch':masked_batch,
        'SliceUpdateSet':slice_set,
        'SliceUpdateSum':lambda x:x.at[1:3].add(mx.array([8.,9.])),
        'SliceUpdateProd':lambda x:x.at[1:3].multiply(mx.array([8.,9.])),
        'SliceUpdateMin':lambda x:x.at[1:3].minimum(mx.array([0.,2.])),
        'SliceUpdateMax':lambda x:x.at[1:3].maximum(mx.array([8.,9.])),
        'SliceUpdateReverse':slice_reverse,
        'SliceUpdateEmpty':slice_empty,
        'SliceUpdateMatrix':slice_matrix,
        'SliceUpdateClipped':lambda x:x.at[-99:99:2].add(mx.array([8.,9.])),
        'SliceUpdateNoncontiguous':lambda x:x.at[1:3].add(x[::-1][:2]),
        'NumberMean':lambda x:mx.mean(x),
        'NumberMeanAxis':lambda x:mx.mean(x.reshape(2,2),axis=0),
        'NumberVariance':lambda x:mx.var(x,ddof=1),
        'DynamicSlice':lambda x:mx.slice(x,mx.array(1,dtype=mx.int32),(0,),(2,)),
        'DynamicSliceMatrix':lambda x:mx.slice(x.reshape(2,2),mx.array([1,0],dtype=mx.int32),(0,1),(1,2)),
        'DynamicSliceReverse':lambda x:mx.slice(x[::-1],mx.array([1],dtype=mx.int32),(0,),(2,)),
        'DynamicSliceEmpty':lambda x:mx.slice(x,mx.array([4],dtype=mx.int32),(0,),(0,)),
        'DynamicSliceNoAxes':lambda x:mx.slice(x,mx.array([],dtype=mx.int32),(),(2,)),
        'DynamicUpdate':lambda x:mx.slice_update(x,mx.array([8.,9.]),mx.array(1,dtype=mx.int32),(0,)),
        'DynamicUpdateMatrix':lambda x:mx.slice_update(x.reshape(2,2),mx.array([[8.,9.]]),mx.array([1,0],dtype=mx.int32),(0,1)),
        'DynamicUpdateEmpty':lambda x:mx.slice_update(x,mx.array([],dtype=mx.float32),mx.array([4],dtype=mx.int32),(0,)),
        'RuntimeDynamicSlice':lambda x:mx.slice(x,x[:1].astype(mx.int32),(0,),(2,)),
        'RuntimeDynamicUpdate':lambda x:mx.slice_update(x,mx.array([8.,9.]),x[:1].astype(mx.int32),(0,)),
        'RuntimeDynamicAxes':lambda x:mx.slice(x.reshape(1,4),x[:2].astype(mx.int32)-mx.array([0,2]),(1,0),(1,2)),
        'RuntimeDynamicUpdateAxes':lambda x:mx.slice_update(x.reshape(1,4),mx.array([[8.,9.]]),x[:2].astype(mx.int32)-mx.array([0,2]),(1,0)),
        'PadConstant':lambda x:mx.pad(x,(1,2),constant_values=9),
        'PadMatrix':lambda x:mx.pad(x.reshape(2,2),((1,0),(0,2)),constant_values=-2),
        'PadEmpty':lambda x:mx.pad(x[:0],(1,2),constant_values=9),
        'PadScalar':lambda x:mx.pad(x[0],(),constant_values=9),
        'PadF16':lambda x:mx.pad(x.astype(mx.float16),(2,1),constant_values=0.5),
        'ExpandDims':lambda x:mx.expand_dims(x,(0,2)),
        'Squeeze':lambda x:mx.squeeze(x.reshape(1,4,1),(0,2)),
        'Flatten':lambda x:mx.flatten(x.reshape(2,2)),
        'Unflatten':lambda x:mx.unflatten(x,0,(2,2)),
        'Abs':lambda x:mx.abs(-x),
        'Ceil':lambda x:mx.ceil(x/3), 'Floor':lambda x:mx.floor(x/3),
        'Round':lambda x:mx.round(x/3),
        'ArcCos':lambda x:mx.arccos(x/5), 'ArcCosh':lambda x:mx.arccosh(x+1),
        'ArcSin':lambda x:mx.arcsin(x/5), 'ArcSinh':lambda x:mx.arcsinh(x),
        'ArcTan':lambda x:mx.arctan(x), 'ArcTan2':lambda x:mx.arctan2(x,-x),
        'ArcTanh':lambda x:mx.arctanh(x/5),
        'Cos':lambda x:mx.cos(x), 'Cosh':lambda x:mx.cosh(x),
        'Erf':lambda x:mx.erf(x), 'ErfInv':lambda x:mx.erfinv(x/5),
        'Exp':lambda x:mx.exp(x), 'Expm1':lambda x:mx.expm1(x),
        'Log':lambda x:mx.log(x), 'Log2':lambda x:mx.log2(x),
        'Log10':lambda x:mx.log10(x), 'Log1p':lambda x:mx.log1p(x),
        'LogSumExp':lambda x:mx.logsumexp(x,axis=-1,keepdims=True),
        'LogSumExp2D':lambda x:mx.logsumexp(x.reshape(2,2),axis=-1,keepdims=False),
        'LogSumExpF16':lambda x:mx.logsumexp(x.astype(mx.float16),axis=-1,keepdims=True),
        'LogSumExpBF16':lambda x:mx.logsumexp(x.astype(mx.bfloat16),axis=-1,keepdims=True),
        'Sigmoid':lambda x:mx.sigmoid(x), 'Sin':lambda x:mx.sin(x),
        'Sinh':lambda x:mx.sinh(x), 'Sqrt':lambda x:mx.sqrt(x),
        'Rsqrt':lambda x:mx.rsqrt(x), 'Tan':lambda x:mx.tan(x), 'Tanh':lambda x:mx.tanh(x),
        'LogicalNot':lambda x:mx.logical_not(x>2),
        'Real':lambda x:mx.real(x.astype(mx.complex64)*(1+2j)),
        'Imag':lambda x:mx.imag(x.astype(mx.complex64)*(1+2j)),
        'NaNEqual':lambda x:mx.array_equal(x,x,equal_nan=True),
        'FloorDivide':lambda x:mx.floor_divide(x,3),
        'BitwiseAnd':lambda x:mx.bitwise_and(x.astype(mx.int32),3),
        'BitwiseOr':lambda x:mx.bitwise_or(x.astype(mx.int32),3),
        'BitwiseXor':lambda x:mx.bitwise_xor(x.astype(mx.int32),3),
        'LeftShift':lambda x:mx.left_shift(x.astype(mx.int32),1),
        'RightShift':lambda x:mx.right_shift(x.astype(mx.int32),1),
        'Matmul':lambda x:x.reshape(2,2)@x.reshape(2,2).T,
        'AddMM':lambda x:mx.addmm(x.reshape(2,2),x.reshape(2,2),x.reshape(2,2)),
        'Sort':lambda x:mx.sort(-x), 'ArgSort':lambda x:mx.argsort(-x),
        'Partition':lambda x:mx.partition(-x,2), 'ArgPartition':lambda x:mx.argpartition(-x,2),
        'ArgMin':lambda x:mx.argmin(x), 'ArgMax':lambda x:mx.argmax(x),
        'CumSum':lambda x:mx.cumsum(x), 'CumProd':lambda x:mx.cumprod(x),
        'CumMin':lambda x:mx.cummin(x), 'CumMax':lambda x:mx.cummax(x),
        'CumSumBool':lambda x:mx.cumsum(x>2),
        'CumSumReverseExclusive':lambda x:mx.cumsum(x,reverse=True,inclusive=False),
        'CumSumEmpty':lambda x:mx.cumsum(x[:0]),
        'CumLogAddExp':lambda x:mx.logcumsumexp(x),
        'Softmax':lambda x:mx.softmax(x),
        'SearchSorted':lambda x:mx.searchsorted(x,x+0.5),
        'Full':lambda x:mx.full_like(x,x[0]),
        'Select':lambda x:mx.where(x>2,x,-x),
        'GatherTake':lambda x:mx.take(x,mx.array([3,0,1],dtype=mx.int32)),
        'GatherNegative':lambda x:mx.take(x,mx.array([-1,-4],dtype=mx.int32)),
        'GatherInt64':lambda x:mx.take(x,mx.array([-1,-4],dtype=mx.int64)),
        'GatherUInt64':lambda x:mx.take(x,mx.array([3,0],dtype=mx.uint64)),
        'GatherMatrix':lambda x:mx.take(x.reshape(2,2),mx.array([1,0],dtype=mx.int32),axis=1),
        'GatherEmpty':lambda x:mx.take(x,mx.array([],dtype=mx.int32)),
        'GatherAxis':lambda x:mx.take_along_axis(x.reshape(2,2),mx.array([[1],[0]],dtype=mx.int32),axis=1),
        'GatherAxisNegative':lambda x:mx.take_along_axis(x,mx.array([-1,0],dtype=mx.int32),axis=0),
        'ScatterSet':scatter_set,
        'ScatterAdd':lambda x:x.at[mx.array([0,0],dtype=mx.int32)].add(mx.array([1.,2.])),
        'ScatterProd':lambda x:x.at[mx.array([0,2],dtype=mx.int32)].multiply(mx.array([2.,3.])),
        'ScatterMin':lambda x:x.at[mx.array([0,2],dtype=mx.int32)].minimum(mx.array([0.,2.])),
        'ScatterMax':lambda x:x.at[mx.array([0,2],dtype=mx.int32)].maximum(mx.array([8.,9.])),
        'ScatterAxis':lambda x:mx.put_along_axis(x,mx.array([0,2],dtype=mx.int32),mx.array([8.,9.]),axis=0),
        'ScatterAxisAdd':lambda x:mx.grad(lambda a:mx.sum(mx.take_along_axis(a,mx.array([0,0],dtype=mx.int32),axis=0)**2))(x),
        'RuntimeGather':lambda x:mx.take(x,x.astype(mx.int32)-1),
        'RuntimeGatherI64':lambda x:mx.take(x,x.astype(mx.int64)-1),
        'RuntimeGatherU64':lambda x:mx.take(x,x.astype(mx.uint64)-1),
        'RuntimeGatherNegative':lambda x:mx.take(x,x.astype(mx.int32)-5),
        'RuntimeGatherAxis':lambda x:mx.take_along_axis(x,x.astype(mx.int32)-1,axis=0),
        'RuntimeScatter':lambda x:x.at[x.astype(mx.int32)-1].add(mx.ones((4,))),
        'RuntimeScatterAxis':lambda x:mx.put_along_axis(x,x.astype(mx.int32)-1,mx.ones((4,)),axis=0),
        'RuntimeNested':lambda x:mx.take(x,mx.take(x,x.astype(mx.int32)-1).astype(mx.int32)-1),
        'StridedForward':lambda x:mx.as_strided(x,(2,),(2,),0),
        'StridedReverse':lambda x:mx.as_strided(x,(4,),(-1,),3),
        'StridedZero':lambda x:mx.as_strided(x,(3,),(0,),1),
        'StridedEmpty':lambda x:mx.as_strided(x,(0,),(1,),0),
        'StridedEmptyEnd':lambda x:mx.as_strided(x,(0,),(1,),4),
        'StridedOverlap':lambda x:mx.as_strided(x,(2,2),(1,1),0),
        'StridedNoncontiguous':lambda x:mx.as_strided(x.reshape(2,2).T,(4,),(1,),0),
        'Concat':lambda x:mx.concatenate([x,x],axis=0),
        'ConcatEmpty':lambda x:mx.concatenate([x,x[:0]],axis=0),
        'Split':lambda x:mx.split(x,[1,3]),
        'SplitDuplicate':lambda x:mx.split(x,[2,2]),
    }
    for dtype in ('int8','uint8','int16','uint16','int32','uint32','int64','uint64'):
        functions['DynamicSlice-'+dtype] = lambda x,dtype=dtype:mx.slice(x,mx.array([1],dtype=getattr(mx,dtype)),(0,),(2,))
        functions['DynamicUpdate-'+dtype] = lambda x,dtype=dtype:mx.slice_update(x,mx.array([8.,9.]),mx.array([1],dtype=getattr(mx,dtype)),(0,))
    reductions = {'SumKeep','Sum','Prod','Min','Max','All','Any','SumInt8','SumBool','ProdU8','SumEmpty','ProdEmpty','AllEmpty','AnyEmpty'}
    if args.family != 'all':
        functions = {name:function for name,function in functions.items() if
                     (args.family == 'slice' and name.startswith('Slice')) or
                     (args.family == 'broadcast' and name.startswith('Broadcast')) or
                     (args.family == 'reduction' and name in reductions) or
                     (args.family == 'indexed' and name.startswith(('Gather','Scatter'))) or
                     (args.family == 'runtime' and name.startswith('Runtime')) or
                     (args.family == 'layout' and name.startswith(('Strided','Concat','Split')))}
    args.output.mkdir(parents=True)
    rows = []
    unavailable = []
    for backend, device in [('Cpu',mx.cpu),('Gpu',mx.gpu)]:
        if backend == 'Gpu' and not mx.metal.is_available():
            raise RuntimeError('Metal required')
        with mx.stream(mx.new_stream(device)):
            x = mx.array([1.,2.,3.,4.],dtype=mx.float32)
            for name, function in functions.items():
                path = args.output / f'{backend}-{name}.mlxfn'
                export_function = function
                if name == 'CumLogAddExp':
                    # The independent wheel cannot export this alias (upstream
                    # spells it CumLogaddexp). Export the identical Scan layout,
                    # change only its enum, then verify using Python import/eval.
                    export_function = lambda x: mx.cumsum(x)
                mx.export_function(str(path),export_function,x,shapeless=name in {'BroadcastDynamic','BroadcastAxes','NumberMean','NumberMeanAxis','NumberVariance'})
                if name.startswith('Number'):
                    contents = bytearray(path.read_bytes())
                    # Specialize the independent dynamically traced signature.
                    # Numerical nodes and metadata remain unchanged; checked
                    # import intentionally does not expose shapeless execution.
                    at = 8+len(mx.__version__)+4
                    assert contents[at] == 1 and b'NumberOfElements' in contents
                    contents[at] = 0
                    path.write_bytes(contents)
                if name == 'CumLogAddExp':
                    contents = path.read_bytes()
                    marker = struct.pack('<Q',4)+b'Scan'
                    assert contents.count(marker) == 1
                    at = contents.index(marker)+len(marker)
                    assert struct.unpack_from('<i',contents,at)[0] == 2
                    path.write_bytes(contents[:at]+struct.pack('<i',4)+contents[at+4:])
                if name == 'BroadcastAxes' and b'BroadcastAxes' not in path.read_bytes():
                    raise AssertionError('fixture did not retain the intended BroadcastAxes primitive')
                required={'GatherTake':'Gather','GatherAxis':'GatherAxis','ScatterSet':'Scatter',
                          'ScatterAxis':'ScatterAxis','ScatterAxisAdd':'ScatterAxis',
                          'StridedReverse':'AsStrided','Concat':'Concatenate','Split':'Split',
                          'NumberMean':'NumberOfElements','DynamicSlice':'DynamicSlice','DynamicUpdate':'DynamicSliceUpdate','PadConstant':'Pad','ExpandDims':'ExpandDims','Squeeze':'Squeeze','Flatten':'Flatten','Unflatten':'Unflatten'}.get(name)
                if name.startswith('FFT'): required = 'FFT'
                if name.startswith('Hadamard'): required = 'Hadamard'
                if name.startswith('Conv'): required = 'Convolution'
                if name.startswith('View'): required = 'View'
                if name.startswith('Depends'): required = 'Depends'
                if name.startswith('SliceUpdate'): required = 'SliceUpdate'
                if name.startswith('Masked') or name.startswith('RuntimeMask'): required = 'MaskedScatter'
                if required and required.encode() not in path.read_bytes():
                    raise AssertionError(f'{name} did not retain {required}')
                ys = mx.import_function(str(path))(x)
                try:
                    mx.eval(*ys)
                except RuntimeError as error:
                    if backend == 'Gpu' and name in ('PadScalar','DependsPadFailure') and 'gg0_copyfloat32float32' in str(error):
                        unavailable.append(path.name+'\tgg0_copyfloat32float32')
                        continue
                    raise
                if name == 'CumLogAddExp':
                    oracle = function(x)
                    mx.eval(oracle)
                    assert len(ys) == 1 and ys[0].tolist() == oracle.tolist()
                encoded = ';'.join(str(y.dtype).removeprefix('mlx.core.')+':'+
                                   (','.join(map(str,y.shape)) or '-')+':'+
                                   (','.join(repr(v) for v in y.astype(mx.float32).reshape(-1).tolist()) or '-') for y in ys)
                rows.append('\t'.join([path.name,encoded]))
    data = ('\n'.join(rows)+'\n').encode()
    (args.output/'outputs.tsv').write_bytes(data)
    (args.output/'unavailable.tsv').write_text('\n'.join(unavailable)+('\n' if unavailable else ''))
    (args.output/'provenance.json').write_text(json.dumps({'mlx_version':mx.__version__,'number_shape_specialization':'Header shapeless flag cleared after independent tracing; unchanged nodes evaluated by Python importer','scan_alias_workaround':'CumLogAddExp enum patched in independent CumSum export and verified against Python oracle','cases':len(rows),'unavailable':unavailable,'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs_sha256':hashlib.sha256(data).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.mlxfn')}},indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
