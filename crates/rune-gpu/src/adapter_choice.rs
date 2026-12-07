//! Explicit wgpu backend choice for adapter selection (`RUNE_GPU_BACKEND`).
//!
//! Rune's automatic pick already prefers a hardware adapter over a software one, but wgpu orders
//! equal-power adapters by the backend it enumerated them from. On Linux the order is Vulkan,
//! Metal, DX12, then GL, so a GL adapter can win over a Vulkan one on a hybrid machine when
//! `PowerPreference::LowPower` ranks an integrated GL GPU above a discrete Vulkan one. Rune's
//! policy makes the order explicit: a hardware Vulkan adapter first, then a hardware GL/GLES
//! adapter, and a software adapter only when nothing else exists (and `CpuFirst` still keeps
//! opaque windows on `CpuPainter` on software-only hosts).
//!
//! `RUNE_GPU_BACKEND` overrides the automatic order for measurements and support:
//!
//! - `vulkan` (`vk`): only Vulkan adapters.
//! - `gl`, `gles`, `opengl`, `egl`: only GL/GLES adapters, software included when asked for.
//! - `cpu`, `software`: no GPU adapter; Rune's CPU painter draws.
//! - `auto`, `wgpu`: automatic order (the default).
//!
//! `metal`/`wgpu` keep their Apple meaning in [`crate::backend`]; `metal` is not an adapter
//! choice here.

/// The backend family `RUNE_GPU_BACKEND` asks adapter selection to use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AdapterChoice {
    /// Automatic: hardware Vulkan first, then hardware GL/GLES, then whatever wgpu offers.
    #[default]
    Automatic,
    /// Only a Vulkan adapter.
    Vulkan,
    /// Only a GL/GLES adapter.
    Gl,
    /// No GPU adapter: the CPU painter.
    Cpu,
}

impl AdapterChoice {
    /// Parses a `RUNE_GPU_BACKEND` value. `None` for values this policy does not own (including
    /// the Apple `metal`/`wgpu` values and unknown strings), so callers keep their current
    /// behaviour.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "vulkan" | "vk" => Some(Self::Vulkan),
            "gl" | "gles" | "opengl" | "egl" => Some(Self::Gl),
            "cpu" | "software" => Some(Self::Cpu),
            "auto" | "wgpu" => Some(Self::Automatic),
            _ => None,
        }
    }

    /// The choice named by `RUNE_GPU_BACKEND`, or [`Self::Automatic`] when unset or unknown.
    pub fn from_env() -> Self {
        rune_core::env::var("RUNE_GPU_BACKEND")
            .as_deref()
            .and_then(Self::parse)
            .unwrap_or_default()
    }

    /// Whether this choice names a backend (not automatic selection).
    pub const fn is_explicit(self) -> bool {
        !matches!(self, Self::Automatic)
    }

    /// Whether `backend` is an adapter family this choice accepts.
    pub const fn accepts(self, backend: wgpu::Backend) -> bool {
        match self {
            Self::Automatic => !matches!(backend, wgpu::Backend::Noop),
            Self::Vulkan => matches!(backend, wgpu::Backend::Vulkan),
            Self::Gl => matches!(backend, wgpu::Backend::Gl),
            Self::Cpu => false,
        }
    }

    /// The wgpu backend mask to enumerate for this choice.
    pub const fn backends(self) -> wgpu::Backends {
        match self {
            Self::Automatic => wgpu::Backends::all(),
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Gl => wgpu::Backends::GL,
            Self::Cpu => wgpu::Backends::empty(),
        }
    }

    /// The `RUNE_GPU_BACKEND` spelling for logs and errors.
    pub const fn describe(self) -> &'static str {
        match self {
            Self::Automatic => "auto",
            Self::Vulkan => "vulkan",
            Self::Gl => "gl",
            Self::Cpu => "cpu",
        }
    }
}

/// Order of backend families in automatic selection: a hardware Vulkan adapter before a hardware
/// GL/GLES adapter, then everything else.
pub const fn backend_rank(backend: wgpu::Backend) -> u8 {
    match backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Gl => 1,
        _ => 2,
    }
}

/// `PowerPreference::LowPower`'s device order, with software last.
pub const fn low_power_rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::IntegratedGpu => 0,
        wgpu::DeviceType::DiscreteGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

/// `PowerPreference::HighPerformance`'s device order, with software last.
pub const fn high_power_rank(device_type: wgpu::DeviceType) -> u8 {
    match device_type {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Other => 3,
        wgpu::DeviceType::Cpu => 4,
    }
}

/// The device rank for `power`: integrated-first for `LowPower`, discrete-first for
/// `HighPerformance`, and no ordering for `None` (adapters keep wgpu's enumeration order).
pub const fn power_rank(device_type: wgpu::DeviceType, power: wgpu::PowerPreference) -> u8 {
    match power {
        wgpu::PowerPreference::LowPower => low_power_rank(device_type),
        wgpu::PowerPreference::HighPerformance => high_power_rank(device_type),
        wgpu::PowerPreference::None => 0,
    }
}

/// The facts about one enumerated adapter that adapter selection ranks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankedAdapter {
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    /// Whether the adapter can present to the surface (when there is one).
    pub usable: bool,
}

impl RankedAdapter {
    pub fn new(backend: wgpu::Backend, device_type: wgpu::DeviceType, usable: bool) -> Self {
        Self { backend, device_type, usable }
    }
}

/// The index of the best adapter for `choice` and `power`, or `None` when no adapter is usable.
///
/// Hardware adapters come before software ones; among hardware, the backend order is Vulkan, GL,
/// then anything else; within a backend, `power` orders device types; ties keep enumeration order.
/// An explicit `Gl` or `Vulkan` choice drops the other backend, while `Cpu` accepts no adapter.
pub fn best_index(choice: AdapterChoice, power: wgpu::PowerPreference, adapters: &[RankedAdapter]) -> Option<usize> {
    if matches!(choice, AdapterChoice::Cpu) {
        return None;
    }
    adapters
        .iter()
        .enumerate()
        .filter(|(_, adapter)| adapter.usable && choice.accepts(adapter.backend))
        .min_by_key(|(index, adapter)| {
            (
                adapter.device_type == wgpu::DeviceType::Cpu,
                backend_rank(adapter.backend),
                power_rank(adapter.device_type, power),
                *index,
            )
        })
        .map(|(index, _)| index)
}

#[cfg(test)]
#[path = "adapter_choice_tests.rs"]
mod tests;
