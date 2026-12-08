#!/usr/bin/env python3
"""Independent MLX 0.32.5 token-selection and explicit request-key reference."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):parser.error('reference output must be outside checkout')
    import mlx.core as mx
    if importlib.metadata.version('mlx')!='0.32.5' or mx.__version__!='0.32.5':raise RuntimeError('reference requires MLX 0.32.5')
    def sample(logits,key,temperature,top_k,top_p):
        scores=(logits-mx.max(logits))/mx.array(temperature,dtype=mx.float32)
        order=None
        if (top_k is not None and top_k<scores.size) or (top_p is not None and top_p<1.):
            order=mx.argsort(-scores)
            scores=mx.take(scores,order)
            if top_k is not None:
                order=order[:top_k]
                scores=scores[:top_k]
            if top_p is not None and top_p<1.:
                probabilities=mx.exp(scores-mx.logsumexp(scores))
                before=mx.cumsum(probabilities,inclusive=False)
                scores=mx.where(before<mx.array(top_p,dtype=mx.float32),scores,-float('inf'))
        draw,next_key=mx.random.split(key)
        local=mx.random.categorical(scores,axis=0,key=draw)
        sampled=mx.take(order,local) if order is not None else local
        return sampled,next_key
    rows=['# dtype\tseed\tmode\ttemperature\ttop_k\ttop_p\tmask\ttoken\tnext_key']
    with mx.stream(mx.cpu):
        for dtype in [mx.float32,mx.float16,mx.bfloat16]:
            for seed in [0,42,2**64-1]:
                for mask in [False,True]:
                    logits=mx.array([.5,2.,-1.,1.,0.],dtype=dtype).astype(mx.float32)
                    if mask:logits=mx.where(mx.array([True,False,True,True,False]),logits,-float('inf'))
                    token=mx.argmax(logits)
                    key=mx.random.key(seed)
                    mx.eval(token,key)
                    rows.append('\t'.join([str(dtype).removeprefix('mlx.core.'),str(seed),'greedy','1','-','-',str(int(mask)),str(token.item()),','.join(map(str,key.tolist()))]))
                    # Policy is frozen before Rust comparison: center then
                    # temperature-scale in F32, top-k before top-p, smallest
                    # descending prefix whose mass reaches p. p=1 is disabled.
                    for temperature,top_k,top_p in [(1.,None,None),(.7,2,None),(1.,None,.6),(.8,3,.8),(1.,1,None),(1.,None,1.),(1.,9,None)]:
                        sampled,next_key=sample(logits,key,temperature,top_k,top_p)
                        mx.eval(sampled,next_key)
                        rows.append('\t'.join([str(dtype).removeprefix('mlx.core.'),str(seed),'sample',repr(temperature),str(top_k) if top_k is not None else '-',repr(top_p) if top_p is not None else '-',str(int(mask)),str(sampled.item()),','.join(map(str,next_key.tolist()))]))
    sequence=['# event\ttoken\tkey']
    with mx.stream(mx.cpu):
        key=mx.random.key(42)
        logits=mx.array([.5,2.,-1.,1.,0.],dtype=mx.float32)
        checkpoint=None
        for event in ['sample','abort','sample','greedy','invalid','sample','restore','sample']:
            token='-'
            if event=='sample':
                chosen,key=sample(logits,key,.8,3,.8)
                mx.eval(chosen,key)
                token=str(chosen.item())
                if checkpoint is None:checkpoint=key
            elif event=='greedy':
                token=str(mx.argmax(logits).item())
            elif event=='invalid':
                token='ERROR'
            elif event=='restore':
                key=checkpoint
            mx.eval(key)
            sequence.append('\t'.join([event,token,','.join(map(str,key.tolist()))]))
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/'mlx0325-sampling.tsv';path.write_text('\n'.join(rows)+'\n')
    sequence_path=args.output/'mlx0325-sampling-sequence.tsv';sequence_path.write_text('\n'.join(sequence)+'\n')
    provenance={'version':mx.__version__,'backend':'cpu','cases':len(rows)-1,'fixture_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'policy':'F32 centered/temperature-scaled scores; Boolean mask; top-k before exclusive-CDF top-p; p=1 disabled; native tie order; split(draw,next) for committed sampling only; greedy key unchanged; exact integer outputs'}
    provenance['sequence_sha256']=hashlib.sha256(sequence_path.read_bytes()).hexdigest()
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');print(json.dumps(provenance))


if __name__=='__main__':main()
