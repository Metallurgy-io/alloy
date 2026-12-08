//! Conformance tests for safe MLX FFT and convolution operations on CPU and Metal.
use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream, interop,
    ops::{
        conv,
        fft::{self, FftNorm},
    },
};

#[test]
fn fft_roundtrip_and_frequencies_match_on_cpu_and_metal() {
    let cpu = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let mut streams = vec![Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap()];
    let gpu_dev = Device::new(DeviceType::Gpu, 0).unwrap();
    if gpu_dev.is_available().unwrap_or(false) {
        streams.push(Stream::new(&gpu_dev).unwrap());
    }

    for stream in &streams {
        let x = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
        let spec = fft::rfft(&x, 4, -1, FftNorm::Backward, stream).unwrap();
        spec.eval().unwrap();
        assert_eq!(spec.dtype(), DType::Complex64);
        assert_eq!(spec.shape(), [3]);

        let back = fft::irfft(&spec, 4, -1, FftNorm::Backward, stream).unwrap();
        back.eval().unwrap();
        let vals = interop::copy_to_host::<f32>(&back, &cpu).unwrap();
        for (a, b) in vals.iter().zip([1.0_f32, 2.0, 3.0, 4.0]) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }

        let freqs = fft::rfftfreq(4, 1.0, stream).unwrap();
        freqs.eval().unwrap();
        assert_eq!(
            interop::copy_to_host::<f32>(&freqs, &cpu).unwrap(),
            vec![0.0, 0.25, 0.5]
        );

        let full = fft::fft(&x, 4, -1, FftNorm::Ortho, stream).unwrap();
        let shifted = fft::fftshift(&full, &[-1], stream).unwrap();
        let unshifted = fft::ifftshift(&shifted, &[-1], stream).unwrap();
        let inv = fft::ifft(&unshifted, 4, -1, FftNorm::Ortho, stream).unwrap();
        inv.eval().unwrap();
        let cvals = interop::copy_to_host::<[f32; 2]>(&inv, &cpu).unwrap();
        for ([re, im], b) in cvals.iter().zip([1.0_f32, 2.0, 3.0, 4.0]) {
            assert!((re - b).abs() < 1e-5 && im.abs() < 1e-5);
        }
    }
}

#[test]
fn conv1d_conv2d_and_transpose_match_reference_on_cpu_and_metal() {
    let cpu = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let mut streams = vec![Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap()];
    let gpu_dev = Device::new(DeviceType::Gpu, 0).unwrap();
    if gpu_dev.is_available().unwrap_or(false) {
        streams.push(Stream::new(&gpu_dev).unwrap());
    }

    for stream in &streams {
        let x1 = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 4, 1]).unwrap();
        let w1 = Array::from_f32_slice(&[1.0, 2.0], &[1, 2, 1]).unwrap();
        let y1 = conv::conv1d(&x1, &w1, 1, 0, 1, 1, stream).unwrap();
        y1.eval().unwrap();
        assert_eq!(y1.shape(), [1, 3, 1]);
        assert_eq!(
            interop::copy_to_host::<f32>(&y1, &cpu).unwrap(),
            vec![5.0, 8.0, 11.0]
        );

        let t1 = conv::conv_transpose1d(&y1, &w1, 1, 0, 1, 0, 1, stream).unwrap();
        t1.eval().unwrap();
        assert_eq!(t1.shape(), [1, 4, 1]);

        let x2 = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2, 1]).unwrap();
        let w2 = Array::from_f32_slice(&[1.0, 1.0, 1.0, 1.0], &[1, 2, 2, 1]).unwrap();
        let y2 = conv::conv2d(&x2, &w2, [1, 1], [0, 0], [1, 1], 1, stream).unwrap();
        y2.eval().unwrap();
        assert_eq!(interop::copy_to_host::<f32>(&y2, &cpu).unwrap(), vec![10.0]);

        assert!(conv::conv1d(&x1, &w1, 0, 0, 1, 1, stream).is_err());
    }
}
