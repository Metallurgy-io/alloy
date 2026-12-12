//! Row-addressable access to a verified flat MLX safetensors checkpoint.
//! Keep open handles, not all 29 GiB of the converted text model.
use super::*;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

fn bad() -> OperationError {
    OperationError::InvalidInput("invalid Qwen4 tensor, shard or row range")
}
struct Tensor {
    shard: usize,
    shape: Vec<usize>,
    dtype: String,
    start: u64,
}
pub struct Store {
    files: Vec<File>,
    tensors: BTreeMap<String, Tensor>,
}
impl Store {
    /// File identities must already have passed the caller's manifest check.
    pub fn open(shards: &[&Path]) -> OperationResult<Self> {
        if shards.is_empty() || shards.len() > 64 {
            return Err(bad());
        }
        let mut files = Vec::new();
        let mut tensors = BTreeMap::new();
        for (shard, path) in shards.iter().enumerate() {
            let mut file = File::open(path).map_err(|_| bad())?;
            let len = file.metadata().map_err(|_| bad())?.len();
            let mut prefix = [0; 8];
            file.read_exact(&mut prefix).map_err(|_| bad())?;
            let count = u64::from_le_bytes(prefix);
            if count > 8 * 1024 * 1024 || count + 8 > len {
                return Err(bad());
            }
            let mut data = vec![0; count as usize];
            file.read_exact(&mut data).map_err(|_| bad())?;
            let root: Value = serde_json::from_slice(&data).map_err(|_| bad())?;
            let mut spans = Vec::new();
            for (name, v) in root.as_object().ok_or_else(bad)? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = v["dtype"].as_str().ok_or_else(bad)?;
                let unit = match dtype {
                    "F32" | "U32" => 4usize,
                    "BF16" | "F16" => 2,
                    _ => return Err(bad()),
                };
                let shape: Vec<usize> =
                    serde_json::from_value(v["shape"].clone()).map_err(|_| bad())?;
                if shape.is_empty() || shape.len() > 4 || shape.contains(&0) {
                    return Err(bad());
                }
                let bytes = shape
                    .iter()
                    .try_fold(unit, |n, &d| n.checked_mul(d))
                    .ok_or_else(bad)?;
                let [a, b]: [u64; 2] =
                    serde_json::from_value(v["data_offsets"].clone()).map_err(|_| bad())?;
                if b > len - count - 8 || b.checked_sub(a) != Some(bytes as u64) {
                    return Err(bad());
                }
                spans.push((a, b));
                let info = Tensor {
                    shard,
                    shape,
                    dtype: dtype.to_owned(),
                    start: count + 8 + a,
                };
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(bad());
                }
            }
            spans.sort_unstable();
            if spans.windows(2).any(|w| w[0].1 > w[1].0) {
                return Err(bad());
            }
            files.push(file);
        }
        Ok(Self { files, tensors })
    }
    fn read(
        &mut self,
        key: &str,
        shape: &[usize],
        rows: Option<&[usize]>,
        packed: bool,
    ) -> OperationResult<Array> {
        let t = self.tensors.get(key).ok_or_else(bad)?;
        if shape != t.shape || packed != (t.dtype == "U32") {
            return Err(bad());
        }
        let size = if packed || t.dtype == "F32" { 4 } else { 2 };
        let width = shape[1..].iter().product::<usize>() * size;
        let mut dims = shape.to_vec();
        if let Some(indices) = rows {
            dims[0] = indices.len()
        }
        let length = dims[0].checked_mul(width).ok_or_else(bad)?;
        if length > 64 * 1024 * 1024 || length == 0 {
            return Err(bad());
        }
        let file = &mut self.files[t.shard];
        let mut data = vec![0; length];
        let mut read = |row: usize, buf: &mut [u8]| {
            if row >= shape[0] {
                return Err(bad());
            }
            file.seek(SeekFrom::Start(t.start + (row * width) as u64))
                .map_err(|_| bad())?;
            file.read_exact(buf).map_err(|_| bad())
        };
        if let Some(indices) = rows {
            for (&id, buf) in indices.iter().zip(data.chunks_exact_mut(width)) {
                read(id, buf)?
            }
        } else {
            read(0, &mut data)?
        }
        let dims: Vec<_> = dims.into_iter().map(|n| n as i32).collect();
        if packed {
            let words: Vec<_> = data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect();
            return Ok(Array::from_u32_slice(&words, &dims)?);
        }
        let values: Vec<f32> = if t.dtype == "F32" {
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect()
        } else {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|v| {
                    if t.dtype == "BF16" {
                        half::bf16::from_le_bytes(*v).to_f32()
                    } else {
                        half::f16::from_le_bytes(*v).to_f32()
                    }
                })
                .collect()
        };
        if values.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        Ok(Array::from_f32_slice(&values, &dims)?)
    }
    pub(super) fn float(&mut self, key: &str, shape: &[usize]) -> OperationResult<Array> {
        self.read(key, shape, None, false)
    }
    pub(super) fn packed(
        &mut self,
        name: &str,
        leading: &[usize],
        cols: usize,
        ids: Option<&[usize]>,
    ) -> OperationResult<Packed> {
        let dims = |n| [leading, &[cols / n]].concat();
        Ok(Packed {
            words: self.read(&format!("{name}.weight"), &dims(8), ids, true)?,
            scales: self.read(&format!("{name}.scales"), &dims(64), ids, false)?,
            biases: self.read(&format!("{name}.biases"), &dims(64), ids, false)?,
        })
    }
    fn expert(&mut self, p: &str, ids: Option<&[usize]>) -> OperationResult<Expert> {
        let mut proj = |kind: &str, out, inp| {
            let leading = if ids.is_some() {
                vec![EXPERTS, out]
            } else {
                vec![out]
            };
            self.packed(&format!("{p}.{kind}_proj"), &leading, inp, ids)
        };
        Ok(Expert {
            gate: proj("gate", INNER, WIDTH)?,
            up: proj("up", INNER, WIDTH)?,
            down: proj("down", WIDTH, INNER)?,
        })
    }
    pub fn moe(&mut self, layer: usize, x: &Array, stream: &Stream) -> OperationResult<Array> {
        let p = format!("model.layers.{layer}.mlp");
        let module = MoeLayer {
            router: self.float(&format!("{p}.gate.weight"), &[EXPERTS, WIDTH])?,
            shared: self.expert(&format!("{p}.shared_expert"), None)?,
            shared_gate: self.packed(&format!("{p}.shared_expert_gate"), &[1], WIDTH, None)?,
        };
        module.decode(x, stream, |ids| {
            self.expert(&format!("{p}.switch_mlp"), Some(ids))
        })
    }
}
