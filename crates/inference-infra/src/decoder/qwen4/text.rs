//! Single-sequence reference path for the 40-layer MLX text conversion.
//! Host-side reductions favor auditability. The packed projections, recurrent
//! update and selected experts execute on the supplied MLX stream.
use super::*;
const HC: usize = 4 * WIDTH;
const VOCAB: usize = 248320;
const EOS: usize = 248044;
fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
fn silu(v: f32) -> f32 {
    v * sigmoid(v)
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(x: &mut [f32], w: &[f32]) {
    for row in x.chunks_exact_mut(w.len()) {
        let scale = (dot(row, row) / w.len() as f32 + 1e-6).sqrt().recip();
        for (v, a) in row.iter_mut().zip(w) {
            *v *= scale * a
        }
    }
}
struct Layer<'a> {
    store: &'a mut Store,
    s: &'a Stream,
}
impl Layer<'_> {
    fn weights(&mut self, name: &str, dims: &[usize]) -> OperationResult<Vec<f32>> {
        ops::to_vec_f32(&self.store.float(name, dims)?, self.s)
    }
    fn project(&mut self, name: &str, x: &[f32], out: usize) -> OperationResult<Vec<f32>> {
        let a = Array::from_f32_slice(x, &[1, x.len() as i32])?;
        ops::to_vec_f32(
            &self
                .store
                .packed(name, &[out], x.len(), None)?
                .project(&a, self.s)?,
            self.s,
        )
    }
    fn row(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        id: usize,
    ) -> OperationResult<Vec<f32>> {
        let w = self.store.packed(name, &[rows], cols, Some(&[id]))?;
        ops::to_vec_f32(
            &ops::dequantize(&w.words, &w.scales, &w.biases, 64, 4, self.s)?,
            self.s,
        )
    }
    fn mix(&mut self, p: &str, h: &[f32], last: bool) -> OperationResult<(Vec<f32>, Vec<f32>)> {
        let mut y = h.to_vec();
        let w = self.weights(&format!("{p}.hc_norm.weight"), &[HC])?;
        for (v, a) in y
            .as_chunks_mut::<WIDTH>()
            .0
            .iter_mut()
            .zip(w.as_chunks::<WIDTH>().0.iter())
        {
            norm(v, a)
        }
        let down = self.project(
            &format!("{p}.input_mix_weight_down"),
            &y,
            if last { 256 } else { 260 },
        )?;
        let low: Vec<_> = down[..256].iter().map(|v| silu(v / 4.)).collect();
        let gates = self.project(&format!("{p}.input_mix_weight_up"), &low, HC)?;
        let mut out = vec![0.; WIDTH];
        for (i, (v, g)) in y.iter().zip(gates).enumerate() {
            out[i % WIDTH] += v * sigmoid(g) / 4.
        }
        Ok((
            out,
            down[256..].iter().map(|v| 2. * sigmoid(v / 4.)).collect(),
        ))
    }
    fn conv(
        &mut self,
        p: &str,
        x: Vec<f32>,
        history: &mut Vec<Vec<f32>>,
        d: usize,
    ) -> OperationResult<Vec<f32>> {
        let w = self.weights(&format!("{p}.conv1d.weight"), &[HC, 4, 1])?;
        history.push(x);
        let mut y = vec![0.; HC];
        for j in 0..4 {
            if let Some(t) = history.len().checked_sub(1 + j * d) {
                for (i, v) in y.iter_mut().enumerate() {
                    *v += history[t][i] * w[4 * i + 3 - j]
                }
            }
        }
        if history.len() > 3 * d {
            history.remove(0);
        }
        Ok(y.into_iter().map(silu).collect())
    }
    fn linear(&mut self, p: &str, x: &[f32], cache: &mut Cache) -> OperationResult<Vec<f32>> {
        let qkv = self.project(&format!("{p}.in_proj_qkv"), x, HC)?;
        let mut y = self.conv(p, qkv, &mut cache.history, 1)?;
        // The linear heads use L2 normalization with epsilon on the sum.
        for (i, row) in y[..2 * WIDTH]
            .as_chunks_mut::<128>()
            .0
            .iter_mut()
            .enumerate()
        {
            let divisor = (dot(row, row) + 1e-6).sqrt() * if i < 16 { 128f32.sqrt() } else { 1. };
            for v in row {
                *v /= divisor
            }
        }
        let a = self.project(&format!("{p}.in_proj_a"), x, 32)?;
        let mut beta = self.project(&format!("{p}.in_proj_b"), x, 32)?;
        let dt = self.weights(&format!("{p}.dt_bias"), &[32])?;
        let mut decay = self.weights(&format!("{p}.A_log"), &[32])?;
        for i in 0..32 {
            let t = a[i] + dt[i];
            decay[i] = (-decay[i].exp() * (t.max(0.) + (-t.abs()).exp().ln_1p())).exp();
            beta[i] = sigmoid(beta[i]);
        }
        let array = Array::from_f32_slice;
        let (o, state) = ops::gated_delta_update(
            &array(&y[..WIDTH], &[1, 1, 16, 128])?,
            &array(&y[WIDTH..2 * WIDTH], &[1, 1, 16, 128])?,
            &array(&y[2 * WIDTH..], &[1, 1, 32, 128])?,
            &array(&decay, &[1, 1, 32])?,
            &array(&beta, &[1, 1, 32])?,
            cache.state.as_ref(),
            self.s,
        )?;
        let mut out = ops::to_vec_f32(&o, self.s)?;
        cache.state = Some(state);
        norm(
            &mut out,
            &self.weights(&format!("{p}.norm.weight"), &[128])?,
        );
        for (v, z) in out
            .iter_mut()
            .zip(self.project(&format!("{p}.in_proj_z"), x, 4096)?)
        {
            *v *= sigmoid(z)
        }
        self.project(&format!("{p}.out_proj"), &out, WIDTH)
    }
}

// This conversion stores the first sixteen primes after 9,999,999 as separate tables.
const ROWS: [usize; 16] = [
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223,
    10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
];
fn hashes([id, prev, older]: [usize; 3]) -> [usize; 16] {
    let product = |i: u64, t: usize| {
        let mut z = 1234u64.wrapping_add(0x9e3779b97f4a7c15u64.wrapping_mul(i + 2));
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        let r = (z ^ (z >> 31)) % (i64::MAX as u64 / VOCAB as u64 / 2);
        (2 * r + 1) * t as u64
    };
    let pair = product(0, id) ^ product(1, prev);
    let triple = pair ^ product(2, if prev == EOS { EOS } else { older });
    std::array::from_fn(|i| ((if i < 8 { pair } else { triple }) % ROWS[i] as u64) as usize)
}
#[derive(Default)]
struct Cache {
    history: Vec<Vec<f32>>,
    state: Option<Array>,
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    blocks: Vec<Vec<f32>>,
    pending: Vec<f32>,
}
fn rope(x: &mut [f32], pos: usize) {
    for j in 0..32 {
        let (sin, cos) = (pos as f32 * 1e7f32.powf(-(j as f32) / 32.)).sin_cos();
        (x[j], x[j + 32]) = (x[j] * cos - x[j + 32] * sin, x[j + 32] * cos + x[j] * sin);
    }
}
fn shortlist(q: &[f32], blocks: &[Vec<f32>], n: usize) -> Vec<usize> {
    if blocks.len() <= 512 {
        return (0..n).collect();
    }
    let mut scores: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(i, k)| {
            (
                i,
                q.as_chunks::<128>()
                    .0
                    .iter()
                    .map(|r| dot(r, k).max(0.))
                    .sum::<f32>(),
            )
        })
        .collect();
    scores.select_nth_unstable_by(512, |(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
    scores[..512]
        .iter()
        .flat_map(|(i, _)| 4 * i..4 * i + 4)
        .chain(4 * blocks.len()..n)
        .collect()
}
impl Layer<'_> {
    fn ple(
        &mut self,
        h: &mut [f32],
        ids: [usize; 3],
        history: &mut Vec<Vec<f32>>,
    ) -> OperationResult<()> {
        let p = "model.layers.1.ple";
        let mut emb = Vec::with_capacity(WIDTH);
        for (i, id) in hashes(ids).into_iter().enumerate() {
            emb.extend(self.row(
                &format!("{p}.ple_embedding.ngram_embedding.{i}"),
                ROWS[i],
                128,
                id,
            )?);
        }
        let mut key = self.project(&format!("{p}.key_proj"), &emb, HC)?;
        let val = self.project(&format!("{p}.value_proj"), &emb, WIDTH)?;
        let mut query = h.to_vec();
        let mut normalize = |name: &str, x: &mut [f32]| -> OperationResult<()> {
            let w = self.weights(&format!("{p}.norm_{name}.weight"), &[HC])?;
            for (r, a) in x
                .as_chunks_mut::<WIDTH>()
                .0
                .iter_mut()
                .zip(w.as_chunks::<WIDTH>().0.iter())
            {
                norm(r, a)
            }
            Ok(())
        };
        normalize("key", &mut key)?;
        normalize("query", &mut query)?;
        let mut gated = Vec::with_capacity(HC);
        for (a, b) in key
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(query.as_chunks::<WIDTH>().0.iter())
        {
            let v = dot(a, b) / (WIDTH as f32).sqrt();
            let gate = sigmoid(if v == 0. {
                0.
            } else {
                v.abs().max(1e-6).sqrt().copysign(v)
            });
            gated.extend(val.iter().map(|t| t * gate));
        }
        for (t, g) in h.iter_mut().zip(&gated) {
            *t += g
        }
        normalize("conv", &mut gated)?;
        for (t, g) in h.iter_mut().zip(self.conv(p, gated, history, 3)?) {
            *t += g
        }
        Ok(())
    }
    fn full(&mut self, p: &str, x: &[f32], cache: &mut Cache) -> OperationResult<Vec<f32>> {
        let pos = cache.kv.len();
        let mut q = self.project(&format!("{p}.q_proj"), x, HC)?;
        let mut k = self.project(&format!("{p}.k_proj"), x, 512)?;
        let v = self.project(&format!("{p}.v_proj"), x, 512)?;
        norm(
            &mut k,
            &self.weights(&format!("{p}.k_norm.weight"), &[256])?,
        );
        for r in k.as_chunks_mut::<256>().0.iter_mut() {
            rope(r, pos)
        }
        cache.kv.push((k, v));
        let mut idx = self.project(&format!("{p}.indexer.index_qk_proj"), x, 640)?;
        let (queries, key) = idx.split_at_mut(512);
        norm(
            queries,
            &self.weights(&format!("{p}.indexer.q_layernorm.weight"), &[128])?,
        );
        for r in queries.as_chunks_mut::<128>().0.iter_mut() {
            rope(r, pos)
        }
        cache.pending.resize(128, 0.);
        for (a, b) in cache.pending.iter_mut().zip(key) {
            *a += *b / 4.
        }
        if pos % 4 == 3 {
            let mut block = std::mem::take(&mut cache.pending);
            norm(
                &mut block,
                &self.weights(&format!("{p}.indexer.k_layernorm.weight"), &[128])?,
            );
            rope(&mut block, pos - 3);
            cache.blocks.push(block)
        }
        let ids = shortlist(queries, &cache.blocks, pos + 1);
        let w = self.weights(&format!("{p}.q_norm.weight"), &[256])?;
        let mut out = vec![0.; 4096];
        for (i, (head, r)) in q
            .as_chunks_mut::<512>()
            .0
            .iter_mut()
            .zip(out.as_chunks_mut::<256>().0.iter_mut())
            .enumerate()
        {
            let (query, gate) = head.split_at_mut(256);
            norm(query, &w);
            rope(query, pos);
            let offset = i / 8 * 256;
            let scores: Vec<_> = ids
                .iter()
                .map(|&j| dot(query, &cache.kv[j].0[offset..offset + 256]) / 16.)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for (&id, score) in ids.iter().zip(scores) {
                let a = (score - max).exp();
                sum += a;
                for (t, v) in r.iter_mut().zip(&cache.kv[id].1[offset..offset + 256]) {
                    *t += a * v
                }
            }
            for (t, g) in r.iter_mut().zip(gate) {
                *t *= sigmoid(*g) / sum
            }
        }
        self.project(&format!("{p}.o_proj"), &out, WIDTH)
    }
}

/// Unqualified text-only reference. Supply verified shards. A failed step
/// invalidates the sequence so partially advanced state is never reused.
pub struct Decoder {
    store: Store,
    layers: Vec<Cache>,
    history: Vec<Vec<f32>>,
    previous: [usize; 2],
    position: usize,
    limit: usize,
    failed: bool,
}
impl Decoder {
    pub fn new(store: Store, limit: usize) -> OperationResult<Self> {
        if !(1..=1048576).contains(&limit) {
            return Err(OperationError::InvalidInput("invalid Qwen4 context"));
        }
        Ok(Self {
            store,
            layers: (0..40).map(|_| Cache::default()).collect(),
            history: vec![],
            previous: [EOS; 2],
            position: 0,
            limit,
            failed: false,
        })
    }
    pub fn step(&mut self, id: usize, s: &Stream) -> OperationResult<Vec<f32>> {
        if self.failed || id >= VOCAB || self.position >= self.limit {
            return Err(OperationError::InvalidInput("invalid Qwen4 step"));
        }
        self.failed = true;
        let mut l = Layer {
            store: &mut self.store,
            s,
        };
        let mut h = l.row("model.embed_tokens", VOCAB, WIDTH, id)?.repeat(4);
        for (i, c) in self.layers.iter_mut().enumerate() {
            if i == 1 {
                l.ple(
                    &mut h,
                    [id, self.previous[0], self.previous[1]],
                    &mut self.history,
                )?
            }
            let p = format!("model.layers.{i}");
            let (x, g) = l.mix(&format!("{p}.attn_hyper_connection"), &h, false)?;
            let y = if i % 4 == 3 {
                l.full(&format!("{p}.self_attn"), &x, c)?
            } else {
                l.linear(&format!("{p}.linear_attn"), &x, c)?
            };
            inject(&mut h, &y, &g);
            let (x, g) = l.mix(&format!("{p}.mlp_hyper_connection"), &h, false)?;
            let y = l
                .store
                .moe(i, &Array::from_f32_slice(&x, &[1, WIDTH as i32])?, s)?;
            inject(&mut h, &ops::to_vec_f32(&y, s)?, &g);
        }
        let (x, _) = l.mix("model.hyper_connection_mixer", &h, true)?;
        let x = Array::from_f32_slice(&x, &[1, WIDTH as i32])?;
        let mut logits = Vec::with_capacity(VOCAB);
        for start in (0..VOCAB).step_by(8192) {
            let ids: Vec<_> = (start..VOCAB.min(start + 8192)).collect();
            let bank = l.store.packed("lm_head", &[VOCAB], WIDTH, Some(&ids))?;
            logits.extend(ops::to_vec_f32(&bank.project(&x, s)?, s)?);
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(OperationError::InvalidInput("nonfinite Qwen4 logits"));
        }
        self.previous = [id, self.previous[0]];
        self.position += 1;
        self.failed = false;
        Ok(logits)
    }
}
fn inject(h: &mut [f32], y: &[f32], gates: &[f32]) {
    for (chunk, g) in h.as_chunks_mut::<WIDTH>().0.iter_mut().zip(gates) {
        for (a, b) in chunk.iter_mut().zip(y) {
            *a += b * g
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eos_and_sparse_tail() {
        assert_eq!(hashes([10, EOS, 1]), hashes([10, EOS, EOS]));
        assert_ne!(hashes([10, 11, 1]), hashes([10, 11, 2]));
        let mut blocks = vec![vec![1.; 128]; 513];
        blocks[22].fill(-1.);
        let ids = shortlist(&[1.; 512], &blocks, 2055);
        assert_eq!(ids.len(), 2051);
        assert!(!ids.contains(&88));
        assert_eq!(&ids[2048..], &[2052, 2053, 2054]);
    }
    #[test]
    #[ignore = "run tests/qwen4_sample.py first"]
    fn qwen4_projections() {
        use mlx_ffi::{Device, DeviceType};
        let root = std::path::PathBuf::from(std::env::var_os("ALLOY_QWEN4_SAMPLE").unwrap());
        let read = |name: &str| {
            std::fs::read(root.join(name))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect::<Vec<_>>()
        };
        let x = read("input");
        for kind in [DeviceType::Cpu, DeviceType::Gpu] {
            let device = Device::new(kind, 0).unwrap();
            let s = Stream::get_default(&device).unwrap();
            let mut store = Store::open(&[
                &root.join("shard1.safetensors"),
                &root.join("shard3.safetensors"),
            ])
            .unwrap();
            let mut layer = Layer {
                store: &mut store,
                s: &s,
            };
            let check = |name: &str, out: Vec<f32>| {
                let expected = read(name);
                assert_eq!(expected.len(), WIDTH);
                assert_eq!(out.len(), WIDTH);
                let error = expected
                    .iter()
                    .zip(&out)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                println!("{kind:?} {name} max error {error}");
                assert!(out.iter().all(|v| v.is_finite()) && error < 1e-4);
            };
            check(
                "mix",
                layer
                    .mix("model.layers.0.attn_hyper_connection", &x.repeat(4), false)
                    .unwrap()
                    .0,
            );
            check(
                "linear",
                layer
                    .linear("model.layers.0.linear_attn", &x, &mut Cache::default())
                    .unwrap(),
            );
            check(
                "full",
                layer
                    .full("model.layers.3.self_attn", &x, &mut Cache::default())
                    .unwrap(),
            );
        }
    }
}
