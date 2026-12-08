//! Small real-checkpoint acceptance entry point. No remote runtime or Python.
use inkling::{Result, model::Model};
use mlx_ffi::{Device, DeviceType, Stream};
use std::{io::Write, path::PathBuf};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(
        args.next()
            .ok_or("usage: generate MODEL_DIRECTORY [PROMPT] [MAX_TOKENS]")?,
    );
    let prompt=args.next().unwrap_or_else(||"<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>What is 2 + 2? Answer briefly.<|end_message|><|message_model|><|content_text|>".into());
    let max_tokens = args
        .next()
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(16usize);
    let tokenizer = tokenizers::Tokenizer::from_file(directory.join("tokenizer.json"))?;
    let tokens = tokenizer.encode(prompt, false)?.get_ids().to_vec();
    let device = Device::new(DeviceType::Gpu, 0)?;
    if !device.is_available()? {
        return Err("Metal is unavailable".into());
    }
    let stream = Stream::new(&device)?;
    let model = Model::load(&directory, &stream)?;
    let mut cache = model.new_cache(
        tokens
            .len()
            .checked_add(max_tokens)
            .ok_or("context overflow")?,
    )?;
    let mut logits = Vec::new();
    for token in tokens {
        logits = model.step(token, &mut cache, &stream)?;
    }
    if logits.is_empty() {
        return Err("empty prompt".into());
    }
    let mut generated = Vec::new();
    for _ in 0..max_tokens {
        let token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or("empty logits")?
            .0 as u32;
        eprintln!("token={token} logit={}", logits[token as usize]);
        if token == model.config().eos_token_id {
            break;
        }
        generated.push(token);
        println!("{}", tokenizer.decode(&generated, true)?);
        std::io::stdout().flush()?;
        logits = model.step(token, &mut cache, &stream)?;
    }
    stream.synchronize()?;
    Ok(())
}
