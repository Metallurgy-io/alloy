//! Conformance tests for MLX distributed capability queries, groups, and collectives.
use mlx_ffi::{Array, DType, Device, DeviceType, Stream, distributed, interop};

#[test]
fn distributed_availability_and_strict_failure_are_observable() {
    let _any = distributed::is_available(c"any").expect("any backend query");
    let _ring = distributed::is_available(c"ring").expect("ring backend query");
    let _mpi = distributed::is_available(c"mpi").expect("mpi backend query");
    let nccl = distributed::is_available(c"nccl").expect("nccl backend query");
    let _jaccl = distributed::is_available(c"jaccl").expect("jaccl backend query");
    assert!(!distributed::is_available(c"nonexistent-backend").expect("unknown backend query"));

    if !nccl {
        assert!(
            distributed::Group::init(true, Some(c"nccl")).is_err(),
            "strict init of unavailable backend must fail"
        );
    }
    distributed::clear_backends().expect("clear_backends");
}

#[test]
fn single_rank_group_collectives_preserve_values_on_cpu_and_metal() {
    let group = distributed::Group::init(false, None).expect("non-strict default group");
    assert_eq!(group.rank().expect("rank"), 0);
    assert_eq!(group.size().expect("size"), 1);

    assert!(
        group.split(0, 0).is_err(),
        "splitting a single-rank empty group must return a native error"
    );

    let cpu = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let mut streams = vec![Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap()];
    let gpu_dev = Device::new(DeviceType::Gpu, 0).unwrap();
    if gpu_dev.is_available().unwrap_or(false) {
        streams.push(Stream::new(&gpu_dev).unwrap());
    }

    for stream in &streams {
        let input = Array::from_f32_slice(&[1.5, -2.0, 3.25, 4.0], &[2, 2]).unwrap();
        let expected = vec![1.5_f32, -2.0, 3.25, 4.0];

        for out in [
            distributed::all_gather(&input, &group, stream).unwrap(),
            distributed::all_max(&input, &group, stream).unwrap(),
            distributed::all_min(&input, &group, stream).unwrap(),
            distributed::all_sum(&input, &group, stream).unwrap(),
            distributed::sum_scatter(&input, &group, stream).unwrap(),
        ] {
            out.eval().unwrap();
            assert_eq!(out.shape(), [2, 2]);
            let actual = interop::copy_to_host::<f32>(&out, &cpu).unwrap();
            assert_eq!(actual, expected);
        }

        assert!(distributed::send(&input, 1, &group, stream).is_err());
        assert!(distributed::recv(&[2, 2], DType::Float32, 1, &group, stream).is_err());
        assert!(distributed::recv_like(&input, 1, &group, stream).is_err());
    }
}
