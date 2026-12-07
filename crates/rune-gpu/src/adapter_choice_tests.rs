use super::{
    AdapterChoice, RankedAdapter, backend_rank, best_index, high_power_rank, low_power_rank,
    power_rank,
};

#[test]
fn the_environment_names_each_backend_and_ignores_apple_values() {
    for raw in ["gl", "GL", " gles ", "opengl", "EGL"] {
        assert_eq!(AdapterChoice::parse(raw), Some(AdapterChoice::Gl), "{raw:?}");
    }
    for raw in ["vulkan", "Vulkan", "vk"] {
        assert_eq!(AdapterChoice::parse(raw), Some(AdapterChoice::Vulkan), "{raw:?}");
    }
    for raw in ["cpu", "CPU", "software"] {
        assert_eq!(AdapterChoice::parse(raw), Some(AdapterChoice::Cpu), "{raw:?}");
    }
    for raw in ["auto", "wgpu"] {
        assert_eq!(AdapterChoice::parse(raw), Some(AdapterChoice::Automatic), "{raw:?}");
    }
    for raw in ["metal", "dx12", "bogus", "0", "1", ""] {
        assert_eq!(AdapterChoice::parse(raw), None, "{raw:?}");
    }
}

#[test]
fn explicit_choices_accept_only_their_backend() {
    let cases = [
        (AdapterChoice::Automatic, wgpu::Backend::Vulkan, true),
        (AdapterChoice::Automatic, wgpu::Backend::Gl, true),
        (AdapterChoice::Automatic, wgpu::Backend::Dx12, true),
        (AdapterChoice::Automatic, wgpu::Backend::Noop, false),
        (AdapterChoice::Vulkan, wgpu::Backend::Vulkan, true),
        (AdapterChoice::Vulkan, wgpu::Backend::Gl, false),
        (AdapterChoice::Gl, wgpu::Backend::Gl, true),
        (AdapterChoice::Gl, wgpu::Backend::Vulkan, false),
        (AdapterChoice::Cpu, wgpu::Backend::Vulkan, false),
        (AdapterChoice::Cpu, wgpu::Backend::Gl, false),
    ];
    for (choice, backend, expected) in cases {
        assert_eq!(choice.accepts(backend), expected, "{choice:?} and {backend:?}");
    }
    assert_eq!(AdapterChoice::Automatic.backends(), wgpu::Backends::all());
    assert_eq!(AdapterChoice::Vulkan.backends(), wgpu::Backends::VULKAN);
    assert_eq!(AdapterChoice::Gl.backends(), wgpu::Backends::GL);
    assert_eq!(AdapterChoice::Cpu.backends(), wgpu::Backends::empty());
    assert!(!AdapterChoice::Automatic.is_explicit());
    assert!(AdapterChoice::Vulkan.is_explicit());
    assert!(AdapterChoice::Gl.is_explicit());
    assert!(AdapterChoice::Cpu.is_explicit());
}

#[test]
fn backend_order_puts_vulkan_before_gl_before_everything_else() {
    assert!(backend_rank(wgpu::Backend::Vulkan) < backend_rank(wgpu::Backend::Gl));
    assert!(backend_rank(wgpu::Backend::Gl) < backend_rank(wgpu::Backend::Dx12));
    assert!(backend_rank(wgpu::Backend::Gl) < backend_rank(wgpu::Backend::Metal));
}

#[test]
fn low_power_starts_at_integrated_and_high_power_at_discrete() {
    use wgpu::DeviceType::*;
    let mut low = [Cpu, DiscreteGpu, Other, IntegratedGpu, VirtualGpu];
    low.sort_by_key(|device| low_power_rank(*device));
    assert_eq!(low, [IntegratedGpu, DiscreteGpu, VirtualGpu, Other, Cpu]);

    let mut high = [Cpu, DiscreteGpu, Other, IntegratedGpu, VirtualGpu];
    high.sort_by_key(|device| high_power_rank(*device));
    assert_eq!(high, [DiscreteGpu, IntegratedGpu, VirtualGpu, Other, Cpu]);

    assert_eq!(power_rank(IntegratedGpu, wgpu::PowerPreference::LowPower), 0);
    assert_eq!(power_rank(IntegratedGpu, wgpu::PowerPreference::HighPerformance), 1);
    assert_eq!(power_rank(IntegratedGpu, wgpu::PowerPreference::None), 0);
}

#[test]
fn automatic_selection_puts_a_discrete_vulkan_gpu_before_an_integrated_gl_gpu() {
    use wgpu::DeviceType::*;
    let adapters = [
        RankedAdapter::new(wgpu::Backend::Gl, IntegratedGpu, true),
        RankedAdapter::new(wgpu::Backend::Vulkan, DiscreteGpu, true),
    ];
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &adapters),
        Some(1),
        "RUNE_GPU_BACKEND auto prefers hardware Vulkan over hardware GL",
    );
}

#[test]
fn automatic_selection_takes_gl_when_no_hardware_vulkan_exists() {
    use wgpu::DeviceType::*;
    let adapters = [
        RankedAdapter::new(wgpu::Backend::Vulkan, Cpu, true),
        RankedAdapter::new(wgpu::Backend::Gl, IntegratedGpu, true),
    ];
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &adapters),
        Some(1),
        "lavapipe must not hide a hardware GL adapter",
    );
}

#[test]
fn a_software_adapter_is_last_and_explicit_choices_stay_on_their_backend() {
    use wgpu::DeviceType::*;
    let adapters = [
        RankedAdapter::new(wgpu::Backend::Vulkan, Cpu, true),
        RankedAdapter::new(wgpu::Backend::Gl, IntegratedGpu, true),
        RankedAdapter::new(wgpu::Backend::Vulkan, DiscreteGpu, true),
    ];
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &adapters),
        Some(2),
    );
    assert_eq!(
        best_index(AdapterChoice::Gl, wgpu::PowerPreference::LowPower, &adapters),
        Some(1),
        "RUNE_GPU_BACKEND=gl never picks a Vulkan adapter",
    );
    assert_eq!(
        best_index(AdapterChoice::Vulkan, wgpu::PowerPreference::LowPower, &adapters),
        Some(2),
        "RUNE_GPU_BACKEND=vulkan never picks a GL adapter",
    );
    assert_eq!(
        best_index(AdapterChoice::Vulkan, wgpu::PowerPreference::LowPower, &adapters[..1]),
        Some(0),
        "an explicit choice may use its backend's software adapter",
    );
    assert_eq!(best_index(AdapterChoice::Cpu, wgpu::PowerPreference::LowPower, &adapters), None);
}

#[test]
fn an_adapter_that_cannot_present_is_never_selected() {
    use wgpu::DeviceType::*;
    let adapters = [
        RankedAdapter::new(wgpu::Backend::Vulkan, DiscreteGpu, false),
        RankedAdapter::new(wgpu::Backend::Gl, IntegratedGpu, true),
    ];
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &adapters),
        Some(1),
    );
    let unusable = [RankedAdapter::new(wgpu::Backend::Gl, IntegratedGpu, false)];
    assert_eq!(best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &unusable), None);
}

#[test]
fn explicit_power_preference_orders_devices_inside_the_same_backend() {
    use wgpu::DeviceType::*;
    let adapters = [
        RankedAdapter::new(wgpu::Backend::Vulkan, IntegratedGpu, true),
        RankedAdapter::new(wgpu::Backend::Vulkan, DiscreteGpu, true),
    ];
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::LowPower, &adapters),
        Some(0),
    );
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::HighPerformance, &adapters),
        Some(1),
    );
    assert_eq!(
        best_index(AdapterChoice::Automatic, wgpu::PowerPreference::None, &adapters),
        Some(0),
        "no preference keeps enumeration order",
    );
}
