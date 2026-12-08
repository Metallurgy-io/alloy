#!/usr/bin/env python3
"""Independent complex-word FFT references for the checked public importer."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        parser.error('requires a new external output directory')
    import mlx.core as mx
    assert mx.__version__ == '0.32.5' and mx.metal.is_available()
    args.output.mkdir(parents=True)
    functions = {
        'Complex':lambda x:mx.fft.fft(x),
        'Inverse':lambda x:mx.fft.ifft(x),
        'ComplexInput':lambda x:mx.fft.fft(x+1j*x[::-1]),
        'InverseComplexInput':lambda x:mx.fft.ifft(x+1j*x[::-1]),
        'Real':lambda x:mx.fft.rfft(x),
        'InverseReal':lambda x:mx.fft.irfft(x+1j*x[::-1],n=6),
        'InverseOdd':lambda x:mx.fft.irfft(x+1j*x[::-1],n=7),
        'InverseOne':lambda x:mx.fft.irfft(x[:1],n=1),
        'Prime':lambda x:mx.fft.fft(x,n=7),
        'Prime37':lambda x:mx.fft.fft(x,n=37),
        'FourStep':lambda x:mx.fft.fft(x,n=16384),
        'Multi':lambda x:mx.fft.fftn(x.reshape(2,2),axes=(1,0)),
        'MultiReal':lambda x:mx.fft.rfftn(x.reshape(2,2),axes=(1,0)),
        'MultiInverseReal':lambda x:mx.fft.irfftn(x.reshape(2,2),s=(2,3),axes=(1,0)),
        'Reverse':lambda x:mx.fft.fft(x[::-1]),
        'Transpose':lambda x:mx.fft.fftn(mx.stack([x,x*2]).T,axes=(1,0)),
        'Ortho':lambda x:mx.fft.fft(x,norm='ortho'),
        'ForwardNorm':lambda x:mx.fft.ifft(x,norm='forward'),
        'UnitAxis':lambda x:mx.fft.fftn(x.reshape(1,4),axes=(0,1)),
        'EmptyBatch':lambda x:mx.fft.fft(mx.stack([x,x])[:0],axis=1),
    }
    rows = []
    values = [1.,2.,3.,4.]
    input_words = ','.join(f'{struct.unpack("<I",struct.pack("<f",v))[0]:x}' for v in values)
    for backend, device in [('Cpu',mx.cpu),('Gpu',mx.gpu)]:
        with mx.stream(mx.new_stream(device)):
            for name, function in functions.items():
                path = args.output/f'{backend}-FFT{name}.mlxfn'
                source = mx.array(values,dtype=mx.float32)
                mx.export_function(str(path),function,source)
                assert b'FFT' in path.read_bytes()
                result = mx.import_function(str(path))(source)[0]
                oracle = function(source)
                mx.eval(result,oracle)
                dtype = 13 if result.dtype == mx.complex64 else 10
                unsigned = mx.uint64 if dtype == 13 else mx.uint32
                with mx.stream(mx.cpu):
                    expected = result.view(unsigned).reshape(-1).tolist()
                    assert expected == oracle.view(unsigned).reshape(-1).tolist(), path.name
                rows.append('\t'.join([path.name,str(dtype),','.join(map(str,result.shape)) or '-','4',input_words,','.join(f'{v:x}' for v in expected) or '-']))
    data = '\n'.join(rows)+'\n'
    (args.output/'outputs.tsv').write_text(data)
    (args.output/'provenance.json').write_text(json.dumps({'mlx_version':mx.__version__,'cases':len(rows),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs_sha256':hashlib.sha256(data.encode()).hexdigest(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.output.glob('*.mlxfn')}},indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
