//! Adapter ranking and lookup used by [`crate::pick`]: backend-order rules, name/PCI/display
//! matching, and the enumerated request that respects `RUNE_GPU_BACKEND`.

use crate::adapter_choice::{AdapterChoice, RankedAdapter, backend_rank, best_index};
use crate::fallback::same_pci;

/// The wgpu backends to enumerate for `choice`: every default backend for automatic selection,
/// and only the named one for an explicit `RUNE_GPU_BACKEND`.
pub(crate) fn enumerate_backends(choice: AdapterChoice) -> wgpu::Backends {
    if matches!(choice, AdapterChoice::Automatic) {
        crate::backend::default_wgpu_backends()
    } else {
        choice.backends()
    }
}

/// The best adapter for an explicit host power preference, or wgpu's own `request_adapter` when
/// enumeration finds none under automatic selection (so its "no GPU adapter" detail survives).
/// `RUNE_GPU_BACKEND`'s explicit backend keeps the candidate list on that backend.
pub(crate) fn request(instance: &wgpu::Instance, surface: Option<&wgpu::Surface<'_>>, power_preference: wgpu::PowerPreference, choice: AdapterChoice) -> Result<wgpu::Adapter, String> {
    let mut adapters = pollster::block_on(instance.enumerate_adapters(enumerate_backends(choice)));
    let ranked: Vec<RankedAdapter> = adapters
        .iter()
        .map(|adapter| {
            let info = adapter.get_info();
            RankedAdapter::new(info.backend, info.device_type, surface.is_none_or(|s| adapter.is_surface_supported(s)))
        })
        .collect();
    if let Some(index) = best_index(choice, power_preference, &ranked) {
        return Ok(adapters.swap_remove(index));
    }
    if matches!(choice, AdapterChoice::Automatic) {
        return pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            force_fallback_adapter: false,
            compatible_surface: surface,
            apply_limit_buckets: false,
        }))
        .map_err(|error| format!("no GPU adapter: {error}"));
    }
    Err(format!(
        "no GPU adapter: RUNE_GPU_BACKEND={} has no usable adapter",
        choice.describe()
    ))
}

/// The first usable adapter whose name contains `name`, ignoring case: hardware before software,
/// Vulkan before GL.
pub(crate) fn by_name(name: &str, adapters: &[(wgpu::AdapterInfo, bool)]) -> Option<usize> {
    let name = name.to_lowercase();
    adapters
        .iter()
        .enumerate()
        .filter(|(_, (info, usable))| *usable && info.name.to_lowercase().contains(&name))
        .min_by_key(|(index, (info, _))| (info.device_type == wgpu::DeviceType::Cpu, backend_rank(info.backend), *index))
        .map(|(index, _)| index)
}

/// The usable adapter on PCI device `pci`, hardware before software and Vulkan before GL.
pub(crate) fn by_pci(pci: &str, adapters: &[(wgpu::AdapterInfo, bool)]) -> Option<usize> {
    let on = |(info, usable): &(wgpu::AdapterInfo, bool)| *usable && same_pci(pci, &info.device_pci_bus_id);
    adapters
        .iter()
        .enumerate()
        .filter(|(_, adapter)| on(adapter))
        .min_by_key(|(index, (info, _))| (info.device_type == wgpu::DeviceType::Cpu, backend_rank(info.backend), *index))
        .map(|(index, _)| index)
}

/// The usable hardware adapter for the first of `displays` (PCI vendor and device IDs, the
/// primary display's first) that has one, Vulkan before GL on the same display.
pub(crate) fn by_display(displays: &[(u32, u32)], adapters: &[(wgpu::AdapterInfo, bool)]) -> Option<usize> {
    displays.iter().find_map(|ids| {
        adapters
            .iter()
            .enumerate()
            .filter(|(_, (info, usable))| *usable && info.device_type != wgpu::DeviceType::Cpu && (info.vendor, info.device) == *ids)
            .min_by_key(|(index, (info, _))| (backend_rank(info.backend), crate::fallback::power_rank(info.device_type), *index))
            .map(|(index, _)| index)
    })
}
