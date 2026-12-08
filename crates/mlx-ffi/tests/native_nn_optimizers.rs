//! End-to-end training parity tests for `tree_utils`, `nn`, `optimizers`, and `transforms`.
use mlx_ffi::{
    Array, Closure, Device, DeviceType, Stream, interop,
    nn::{self, Linear, Module},
    optimizers::{self, AdamW, Optimizer, Sgd},
    transforms::value_and_grad,
    tree_utils::ArrayTree,
};

#[test]
fn linear_regression_converges_with_sgd_on_cpu_and_metal() {
    let cpu = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();

    // Target: y = 2.0 * x1 - 3.0 * x2 + 0.5
    let x = Array::from_f32_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 2.0, -1.0], &[4, 2]).unwrap();
    let y = Array::from_f32_slice(&[2.5, -2.5, -0.5, 7.5], &[4, 1]).unwrap();

    let mut kinds = vec![DeviceType::Cpu];
    if Device::new(DeviceType::Gpu, 0)
        .unwrap()
        .is_available()
        .unwrap_or(false)
    {
        kinds.push(DeviceType::Gpu);
    }
    for kind in kinds {
        let stream = Stream::new(&Device::new(kind, 0).unwrap()).unwrap();
        let mut model = Linear::new(
            Array::from_f32_slice(&[0.0, 0.0], &[1, 2]).unwrap(),
            Some(Array::from_f32_slice(&[0.0], &[1]).unwrap()),
        );
        let mut opt = Sgd::new(0.1, 0.9, 0.0);

        let loss_closure = Closure::wrap_fn({
            let x = x.clone();
            let y = y.clone();
            move |inputs: &[Array]| {
                let s = Stream::new(&Device::new(kind, 0).unwrap()).unwrap();
                let layer = Linear::new(inputs[1].clone(), Some(inputs[0].clone()));
                let pred = layer.forward(&x, &s).unwrap();
                vec![nn::mse_loss(&pred, &y, &s).unwrap()]
            }
        })
        .unwrap();
        let loss_fn = value_and_grad(&loss_closure, &[0, 1]).unwrap();

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..100 {
            let params = model.parameters();
            let leaves = params.flatten();
            let diff = loss_fn.apply(&leaves).unwrap();
            diff.values[0].eval().unwrap();
            let loss = interop::copy_to_host::<f32>(&diff.values[0], &cpu).unwrap()[0];
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let grad_tree = params.unflatten(&diff.derivatives).unwrap();
            let updated = opt.update(&params, &grad_tree, &stream).unwrap();
            for arr in updated.flatten() {
                arr.eval().unwrap();
            }
            model.update(&updated).unwrap();
        }
        assert!(
            first_loss > 10.0,
            "expected large initial loss, got {first_loss}"
        );
        assert!(
            last_loss < 1e-3,
            "linear regression did not converge: {last_loss}"
        );
    }
}

#[test]
fn mlp_classifier_converges_with_adamw_and_cosine_schedule() {
    let cpu = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();

    // 4-point XOR-like linearly inseparable classification in 2D.
    let x = Array::from_f32_slice(&[-1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0], &[4, 2]).unwrap();
    let targets = [0_u32, 1, 1, 0];

    let mut kinds = vec![DeviceType::Cpu];
    if Device::new(DeviceType::Gpu, 0)
        .unwrap()
        .is_available()
        .unwrap_or(false)
    {
        kinds.push(DeviceType::Gpu);
    }
    for kind in kinds {
        let stream = Stream::new(&Device::new(kind, 0).unwrap()).unwrap();
        let mut l1 = Linear::new(
            Array::from_f32_slice(&[0.5, -0.4, -0.3, 0.6, 0.2, 0.5, -0.6, -0.2], &[4, 2]).unwrap(),
            Some(Array::from_f32_slice(&[0.1, -0.1, 0.05, -0.05], &[4]).unwrap()),
        );
        let mut l2 = Linear::new(
            Array::from_f32_slice(&[0.4, -0.3, 0.2, 0.5, -0.4, 0.3, -0.2, -0.5], &[2, 4]).unwrap(),
            Some(Array::from_f32_slice(&[0.0, 0.0], &[2]).unwrap()),
        );
        let mut opt = AdamW::new(0.1, (0.9, 0.999), 1e-8, 0.0);

        let loss_closure = Closure::wrap_fn({
            let x = x.clone();
            move |inputs: &[Array]| {
                let s = Stream::new(&Device::new(kind, 0).unwrap()).unwrap();
                let h_layer = Linear::new(inputs[1].clone(), Some(inputs[0].clone()));
                let o_layer = Linear::new(inputs[3].clone(), Some(inputs[2].clone()));
                let h = nn::relu(&h_layer.forward(&x, &s).unwrap(), &s).unwrap();
                let logits = o_layer.forward(&h, &s).unwrap();
                vec![nn::cross_entropy_loss(&logits, &targets, &s).unwrap()]
            }
        })
        .unwrap();
        let loss_fn = value_and_grad(&loss_closure, &[0, 1, 2, 3]).unwrap();

        let mut first_loss = 0.0_f32;
        let mut last_loss = 0.0_f32;
        for step in 0..60 {
            opt.learning_rate = optimizers::cosine_decay(0.1, step, 120);
            let params = ArrayTree::List(vec![l1.parameters(), l2.parameters()]);
            let leaves = params.flatten();
            let diff = loss_fn.apply(&leaves).unwrap();
            diff.values[0].eval().unwrap();
            let loss = interop::copy_to_host::<f32>(&diff.values[0], &cpu).unwrap()[0];
            if step == 0 {
                first_loss = loss;
            }
            last_loss = loss;
            let grad_tree = params.unflatten(&diff.derivatives).unwrap();
            let updated = opt.update(&params, &grad_tree, &stream).unwrap();
            for arr in updated.flatten() {
                arr.eval().unwrap();
            }
            let ArrayTree::List(parts) = updated else {
                unreachable!();
            };
            l1.update(&parts[0]).unwrap();
            l2.update(&parts[1]).unwrap();
        }
        assert!(
            last_loss < first_loss * 0.25 && last_loss < 0.2,
            "MLP did not converge: first={first_loss}, last={last_loss}"
        );
    }
}
