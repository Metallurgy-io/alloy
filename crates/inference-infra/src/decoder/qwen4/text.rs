//! Single-sequence reference path for the 40-layer MLX text conversion.
//! Host-side reductions favor auditability. The packed projections, recurrent
//! update and selected experts execute on the supplied MLX stream.
use super::*;
const HC:usize=4*WIDTH;
const VOCAB:usize=248320;
const EOS:usize=248044;
fn sigmoid(v:f32)->f32 {1./(1.+(-v).exp())}
fn silu(v:f32)->f32 {v*sigmoid(v)}
fn dot(a:&[f32],b:&[f32])->f32 {a.iter().zip(b).map(|(x,y)|x*y).sum()}
fn norm(x:&mut [f32],w:&[f32]){
 for row in x.chunks_exact_mut(w.len()){
 let scale=(dot(row,row)/w.len() as f32+1e-6).sqrt().recip();
 for (v,a) in row.iter_mut().zip(w){*v*=scale*a}
 }
}
struct Layer<'a>{store:&'a mut Store,s:&'a Stream}
impl Layer<'_>{
fn weights(&mut self,name:&str,dims:&[usize])->OperationResult<Vec<f32>>{
 ops::to_vec_f32(&self.store.float(name,dims)?,self.s)
}
fn project(&mut self,name:&str,x:&[f32],out:usize)->OperationResult<Vec<f32>>{
 let a=Array::from_f32_slice(x,&[1,x.len() as i32])?;
 ops::to_vec_f32(&self.store.packed(name,&[out],x.len(),None)?.project(&a,self.s)?,self.s)
}
fn row(&mut self,name:&str,rows:usize,cols:usize,id:usize)->OperationResult<Vec<f32>>{
 let w=self.store.packed(name,&[rows],cols,Some(&[id]))?;
 let words=ops::to_vec_u32(&w.words,self.s)?;
 let scales=ops::to_vec_f32(&w.scales,self.s)?;
 let biases=ops::to_vec_f32(&w.biases,self.s)?;
 Ok((0..cols).map(|i|((words[i/8]>>(4*(i%8)))&15) as f32*scales[i/64]+biases[i/64]).collect())
}
fn mix(&mut self,p:&str,h:&[f32],last:bool)->OperationResult<(Vec<f32>,Vec<f32>)>{
 let mut y=h.to_vec();
 let w=self.weights(&format!("{p}.hc_norm.weight"),&[HC])?;
 for (v,a) in y.chunks_exact_mut(WIDTH).zip(w.chunks_exact(WIDTH)){norm(v,a)}
 let down=self.project(&format!("{p}.input_mix_weight_down"),&y,if last{256}else{260})?;
 let low:Vec<_>=down[..256].iter().map(|v|silu(v/4.)).collect();
 let gates=self.project(&format!("{p}.input_mix_weight_up"),&low,HC)?;
 let mut out=vec![0.;WIDTH];
 for (i,(v,g)) in y.iter().zip(gates).enumerate(){out[i%WIDTH]+=v*sigmoid(g)/4.}
 Ok((out,down[256..].iter().map(|v|2.*sigmoid(v/4.)).collect()))
}
fn conv(&mut self,p:&str,x:Vec<f32>,history:&mut Vec<Vec<f32>>,d:usize)->OperationResult<Vec<f32>>{
 let w=self.weights(&format!("{p}.conv1d.weight"),&[HC,4,1])?;
 history.push(x);
 let mut y=vec![0.;HC];
 for j in 0..4{
 if let Some(t)=history.len().checked_sub(1+j*d){
 for (i,v) in y.iter_mut().enumerate(){*v+=history[t][i]*w[4*i+3-j]}
 }}
 if history.len()>3*d{history.remove(0);}
 Ok(y.into_iter().map(silu).collect())
}
fn linear(&mut self,p:&str,x:&[f32],cache:&mut Cache)->OperationResult<Vec<f32>>{
 let qkv=self.project(&format!("{p}.in_proj_qkv"),x,HC)?;
 let mut y=self.conv(p,qkv,&mut cache.history,1)?;
 norm(&mut y[..WIDTH],&[1./128.;128]);
 norm(&mut y[WIDTH..2*WIDTH],&[1./128f32.sqrt();128]);
 let a=self.project(&format!("{p}.in_proj_a"),x,32)?;
 let mut beta=self.project(&format!("{p}.in_proj_b"),x,32)?;
 let dt=self.weights(&format!("{p}.dt_bias"),&[32])?;
 let mut decay=self.weights(&format!("{p}.A_log"),&[32])?;
 for i in 0..32{
 let t=a[i]+dt[i];
 decay[i]=(-decay[i].exp()*(t.max(0.)+(-t.abs()).exp().ln_1p())).exp();
 beta[i]=sigmoid(beta[i]);
 }
 let array=Array::from_f32_slice;
 let (o,state)=ops::gated_delta_update(&array(&y[..WIDTH],&[1,1,16,128])?,&array(&y[WIDTH..2*WIDTH],&[1,1,16,128])?,&array(&y[2*WIDTH..],&[1,1,32,128])?,&array(&decay,&[1,1,32])?,&array(&beta,&[1,1,32])?,cache.state.as_ref(),self.s)?;
 let mut out=ops::to_vec_f32(&o,self.s)?;
 cache.state=Some(state);
 norm(&mut out,&self.weights(&format!("{p}.norm.weight"),&[128])?);
 for (v,z) in out.iter_mut().zip(self.project(&format!("{p}.in_proj_z"),x,4096)?){*v*=sigmoid(z)}
 self.project(&format!("{p}.out_proj"),&out,WIDTH)
}
}
