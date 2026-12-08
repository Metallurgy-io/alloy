use mlx_ffi::{
    Array, DType, Device, DeviceType,
    execution::ExecutionContext,
    ops::{
        self,
        native::Binary,
        sampling::{Mode, Options, Sampler},
    },
};

fn key_words(sampler: &Sampler) -> Vec<u32> {
    sampler.key().array().eval().unwrap();
    sampler.key().array().data_u32().unwrap().to_vec()
}

#[test]
fn request_selection_matches_independent_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-sampling.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let dtype = match f[0] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                _ => unreachable!(),
            };
            let logits = ops::astype(
                &Array::from_f32_slice(&[0.5, 2., -1., 1., 0.], &[5]).unwrap(),
                dtype,
                context.stream(),
            )
            .unwrap();
            let mask = if f[6] == "1" {
                Some(
                    ops::astype(
                        &Array::from_u32_slice(&[1, 0, 1, 1, 0], &[5]).unwrap(),
                        DType::Bool,
                        context.stream(),
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            let mut sampler = Sampler::new(f[1].parse().unwrap()).unwrap();
            let mode = if f[2] == "greedy" {
                Mode::Greedy
            } else {
                Mode::Sampling(Options {
                    temperature: f[3].parse().unwrap(),
                    top_k: if f[4] == "-" {
                        None
                    } else {
                        std::num::NonZeroUsize::new(f[4].parse().unwrap())
                    },
                    top_p: if f[5] == "-" {
                        None
                    } else {
                        Some(f[5].parse().unwrap())
                    },
                })
            };
            let pending = sampler
                .prepare(&logits, mode, mask.as_ref(), &context)
                .unwrap();
            drop((logits, mask));
            assert_eq!(
                pending.commit().unwrap(),
                f[7].parse::<u32>().unwrap(),
                "{kind:?}: {line}"
            );
            assert_eq!(
                key_words(&sampler),
                f[8].split(',')
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            );
            count += 1;
        }
        assert_eq!(count, 144);
    }
}

#[test]
fn preparing_and_aborting_selection_keeps_logits_lazy_and_key_unchanged() {
    let context = ExecutionContext::mlx_default().unwrap();
    let logits = Binary::Add
        .apply(
            &Array::from_f32_slice(&[-1., 2., 0.], &[3]).unwrap(),
            &Array::from_f32(0.).unwrap(),
            context.stream(),
        )
        .unwrap();
    assert!(!logits.is_available().unwrap());
    let mut sampler = Sampler::new(42).unwrap();
    let before = key_words(&sampler);
    let pending = sampler
        .prepare(&logits, Mode::Greedy, None, &context)
        .unwrap();
    assert!(!logits.is_available().unwrap());
    drop(pending);
    assert_eq!(key_words(&sampler), before);
    assert_eq!(
        sampler
            .prepare(&logits, Mode::Greedy, None, &context)
            .unwrap()
            .commit()
            .unwrap(),
        1
    );
}

#[test]
fn invalid_logits_or_no_eligible_token_fail_without_committing_state() {
    let context = ExecutionContext::mlx_default().unwrap();
    let mut sampler = Sampler::new(42).unwrap();
    let initial = key_words(&sampler);
    for values in [
        [f32::NAN, 0.],
        [f32::INFINITY, 0.],
        [f32::NEG_INFINITY, f32::NEG_INFINITY],
    ] {
        let logits = Array::from_f32_slice(&values, &[2]).unwrap();
        assert!(
            sampler
                .prepare(&logits, Mode::Greedy, None, &context)
                .unwrap()
                .commit()
                .is_err()
        );
        assert_eq!(key_words(&sampler), initial);
    }
    let logits = Array::from_f32_slice(&[0., 1.], &[2]).unwrap();
    let mask = ops::astype(
        &Array::from_u32_slice(&[0, 0], &[2]).unwrap(),
        DType::Bool,
        context.stream(),
    )
    .unwrap();
    assert!(
        sampler
            .prepare(&logits, Mode::Greedy, Some(&mask), &context)
            .unwrap()
            .commit()
            .is_err()
    );
    assert_eq!(
        sampler
            .prepare(&logits, Mode::Greedy, None, &context)
            .unwrap()
            .commit()
            .unwrap(),
        1
    );
}

#[test]
fn commit_abort_refusal_and_restore_match_independent_key_sequence() {
    use mlx_ffi::ops::random::RandomKey;
    let options = Mode::Sampling(Options {
        temperature: 0.8,
        top_k: std::num::NonZeroUsize::new(3),
        top_p: Some(0.8),
    });
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let logits = Array::from_f32_slice(&[0.5, 2., -1., 1., 0.], &[5]).unwrap();
        let mut sampler = Sampler::new(42).unwrap();
        let mut checkpoint = None;
        for line in include_str!("fixtures/mlx0325-sampling-sequence.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            match f[0] {
                "sample" => {
                    let observed = sampler
                        .prepare(&logits, options, None, &context)
                        .unwrap()
                        .observe()
                        .unwrap();
                    assert_eq!(observed.token(), f[1].parse::<u32>().unwrap());
                    assert_eq!(observed.commit(), f[1].parse::<u32>().unwrap());
                    if checkpoint.is_none() {
                        checkpoint = Some(key_words(&sampler));
                    }
                }
                "abort" => {
                    drop(sampler.prepare(&logits, options, None, &context).unwrap());
                    let observed = sampler
                        .prepare(&logits, options, None, &context)
                        .unwrap()
                        .observe()
                        .unwrap();
                    drop(observed);
                }
                "greedy" => assert_eq!(
                    sampler
                        .prepare(&logits, Mode::Greedy, None, &context)
                        .unwrap()
                        .commit()
                        .unwrap(),
                    f[1].parse::<u32>().unwrap()
                ),
                "invalid" => {
                    let bad = Array::from_f32_slice(&[f32::NEG_INFINITY; 5], &[5]).unwrap();
                    assert!(
                        sampler
                            .prepare(&bad, options, None, &context)
                            .unwrap()
                            .commit()
                            .is_err()
                    );
                }
                "restore" => {
                    let words = checkpoint.as_ref().unwrap();
                    sampler = Sampler::from_key(
                        RandomKey::from_array(Array::from_u32_slice(words, &[2]).unwrap()).unwrap(),
                    );
                }
                _ => unreachable!(),
            }
            assert_eq!(
                key_words(&sampler),
                f[2].split(',')
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>(),
                "{kind:?}: {line}"
            );
        }
    }
}

#[test]
fn stochastic_preparation_is_lazy_and_invalid_inputs_never_advance_key() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mode = Mode::Sampling(Options {
            temperature: 0.8,
            top_k: std::num::NonZeroUsize::new(2),
            top_p: Some(0.7),
        });
        let mut sampler = Sampler::new(42).unwrap();
        let initial = key_words(&sampler);
        let logits = Binary::Add
            .apply(
                &Array::from_f32_slice(&[0., 1., 2.], &[3]).unwrap(),
                &Array::from_f32(0.).unwrap(),
                context.stream(),
            )
            .unwrap();
        let pending = sampler.prepare(&logits, mode, None, &context).unwrap();
        assert!(!logits.is_available().unwrap());
        drop(pending);
        assert_eq!(key_words(&sampler), initial);
        for options in [
            Options {
                temperature: 0.,
                ..Options::default()
            },
            Options {
                temperature: f32::NAN,
                ..Options::default()
            },
            Options {
                temperature: f32::INFINITY,
                ..Options::default()
            },
            Options {
                top_p: Some(0.),
                ..Options::default()
            },
            Options {
                top_p: Some(1.1),
                ..Options::default()
            },
            Options {
                top_p: Some(f32::NAN),
                ..Options::default()
            },
        ] {
            assert!(
                sampler
                    .prepare(&logits, Mode::Sampling(options), None, &context)
                    .is_err()
            );
            assert_eq!(key_words(&sampler), initial);
        }
        for values in [
            [f32::NAN, 0.],
            [f32::INFINITY, 0.],
            [f32::NEG_INFINITY, f32::NEG_INFINITY],
        ] {
            let invalid = Array::from_f32_slice(&values, &[2]).unwrap();
            assert!(
                sampler
                    .prepare(&invalid, mode, None, &context)
                    .unwrap()
                    .commit()
                    .is_err()
            );
            assert_eq!(key_words(&sampler), initial);
        }
        let mask = ops::astype(
            &Array::from_u32_slice(&[0, 0, 0], &[3]).unwrap(),
            DType::Bool,
            context.stream(),
        )
        .unwrap();
        assert!(
            sampler
                .prepare(&logits, mode, Some(&mask), &context)
                .unwrap()
                .commit()
                .is_err()
        );
        assert_eq!(key_words(&sampler), initial);
        let malformed = Array::from_u32_slice(&[0, 1, 1], &[3]).unwrap();
        assert!(
            sampler
                .prepare(&logits, mode, Some(&malformed), &context)
                .is_err()
        );
        let corrupt = Array::from_f32_slice(&[f32::NAN, 1., 0.], &[3]).unwrap();
        let hide_corruption = ops::astype(
            &Array::from_u32_slice(&[0, 1, 1], &[3]).unwrap(),
            DType::Bool,
            context.stream(),
        )
        .unwrap();
        assert!(
            sampler
                .prepare(&corrupt, mode, Some(&hide_corruption), &context)
                .unwrap()
                .commit()
                .is_err()
        );
        assert_eq!(key_words(&sampler), initial);
        assert!(
            sampler
                .prepare(
                    &Array::from_f32_slice(&[], &[0]).unwrap(),
                    mode,
                    None,
                    &context
                )
                .is_err()
        );
        let token = sampler
            .prepare(&logits, mode, None, &context)
            .unwrap()
            .commit()
            .unwrap();
        assert!(token == 1 || token == 2);
        assert_ne!(key_words(&sampler), initial);
    }
}

#[test]
fn interleaved_requests_keep_independent_rng_and_abort_state() {
    let context = ExecutionContext::mlx_default().unwrap();
    let logits = Array::from_f32_slice(&[0.5, 2., -1., 1., 0.], &[5]).unwrap();
    let mode = Mode::Sampling(Options {
        temperature: 0.8,
        top_k: std::num::NonZeroUsize::new(3),
        top_p: Some(0.8),
    });
    let mut first = Sampler::new(73).unwrap();
    let mut second = Sampler::new(73).unwrap();
    for _ in 0..4 {
        let token = first
            .prepare(&logits, mode, None, &context)
            .unwrap()
            .commit()
            .unwrap();
        drop(
            first
                .prepare(&logits, mode, None, &context)
                .unwrap()
                .observe()
                .unwrap(),
        );
        assert_eq!(
            second
                .prepare(&logits, mode, None, &context)
                .unwrap()
                .commit()
                .unwrap(),
            token
        );
        assert_eq!(key_words(&first), key_words(&second));
    }
}
