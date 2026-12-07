//! `El::cache` on the CPU painter: a settled subtree is rasterized once into a pixel band of its
//! own and composited while an ancestor's `live_offset` or `live_scale` moves or scales it,
//! instead of repainting every primitive. A content change (the cache's signature), a layout
//! change, a move beyond one octave of the cached scale, or a budget that no longer holds it
//! makes the band again.
//!
//! The band is premultiplied BGRA in the target's encoding, exactly what a layer composited over
//! a transparent window would leave, so sampling it at rest is a copy. It is kept by node under a
//! byte budget; a band whose subtree is not drawn this frame stops claiming residency but keeps
//! its pixels for when it settles, and bands no runtime holds are evicted least-recently-used
//! when another needs the room. The GPU renderer has the same cache (`render/layers.rs`); this is
//! its CPU painter counterpart for windows without a device.

use std::collections::{HashMap, HashSet};

use super::bin::Bins;
use super::raster::{self, Exec};
use super::{Scene, Target};
use crate::render::{Instance, Kind, NO_CLIP, unpack_u64_f32};

/// Default byte budget for CPU cache bands (32 MiB).
pub(super) const DEFAULT_BUDGET: u64 = 32 * 1024 * 1024;
/// The longest side a band may have, as `render::MAX_CACHE_DIM` is for GPU targets.
const MAX_DIM: u32 = 4096;
/// How far the drawn scale may differ from the cached one before the band is made again.
const SCALE_REACH: f32 = 2.0;

/// One cached subtree's pixels.
#[derive(Default)]
pub(super) struct Image {
    /// The cache signature the band was painted from.
    pub(super) signature: u64,
    /// The window rect `rect[0..2] + rect[2..4]` the band covers, at the scale it was painted.
    pub(super) rect: [f32; 4],
    pub(super) width: u32,
    pub(super) height: u32,
    /// Premultiplied BGRA, `width * height * 4` bytes, rows tightly packed.
    pub(super) pixels: Vec<u8>,
    /// The frame this band was last painted or composited on, for eviction.
    used: u64,
}

impl Image {
    fn bytes(&self) -> u64 {
        self.pixels.len() as u64
    }

    /// The premultiplied BGRA at window point `(x, y)` of a marker whose current device rect is
    /// `now` (`[x0, y0, w, h]`), bilinearly between the band's texels and clamped at its edges.
    #[inline]
    pub(super) fn sample(&self, now: [f32; 4], x: f32, y: f32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || now[2] <= 0.0 || now[3] <= 0.0 {
            return [0.0; 4];
        }
        let fx = (x - now[0]) * self.width as f32 / now[2] - 0.5;
        let fy = (y - now[1]) * self.height as f32 / now[3] - 0.5;
        let x0 = fx.floor();
        let y0 = fy.floor();
        let tx = fx - x0;
        let ty = fy - y0;
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (w, h) = (self.width as i64, self.height as i64);
        let texel = |ix: i64, iy: i64| {
            let ix = ix.clamp(0, w - 1);
            let iy = iy.clamp(0, h - 1);
            let at = (iy as usize * self.width as usize + ix as usize) * 4;
            let p = &self.pixels[at..at + 4];
            // BGRA bytes to premultiplied RGBA in 0..=1.
            [f32::from(p[2]) / 255.0, f32::from(p[1]) / 255.0, f32::from(p[0]) / 255.0, f32::from(p[3]) / 255.0]
        };
        let (a, b, c, d) = (texel(x0, y0), texel(x0 + 1, y0), texel(x0, y0 + 1), texel(x0 + 1, y0 + 1));
        let lerp = |k: usize| {
            let top = a[k] + (b[k] - a[k]) * tx;
            let bottom = c[k] + (d[k] - c[k]) * tx;
            top + (bottom - top) * ty
        };
        [lerp(0), lerp(1), lerp(2), lerp(3)]
    }
}

/// Which cache markers composite a kept band this frame, and which must be painted into one.
#[derive(Default)]
pub(super) struct Plan {
    /// Marker instance index -> the band that stands for its contents.
    pub(super) samples: HashMap<u32, Sample>,
    pub(super) recaptures: Vec<Recapture>,
}

impl Plan {
    /// The samples borrowed against this frame's caches, for `raster::run`.
    pub(super) fn view<'a>(&'a self, caches: &'a LayerCaches) -> Samples<'a> {
        Samples { caches, map: &self.samples }
    }
}

pub(super) struct Sample {
    /// Slot in [`LayerCaches`]' images.
    pub(super) slot: usize,
    /// The layer's end instance: everything before it belongs to the band.
    pub(super) end: u32,
}

/// A frame's samples with the bands they name, for the tile raster.
pub(super) struct Samples<'a> {
    caches: &'a LayerCaches,
    map: &'a HashMap<u32, Sample>,
}

impl<'a> Samples<'a> {
    /// The band standing in for instance `n`, when that marker composites from one.
    #[inline]
    pub(super) fn get(&self, n: u32) -> Option<(&'a Sample, &'a Image)> {
        let sample = self.map.get(&n)?;
        Some((sample, &self.caches[sample.slot]))
    }
}

/// A settled cache marker whose band must be painted again after this frame's raster.
pub(super) struct Recapture {
    /// The marker instance index and the scope's end instance index.
    pub(super) at: u32,
    pub(super) end: u32,
    pub(super) node: u64,
    pub(super) signature: u64,
    /// The window rect the band covers.
    pub(super) rect: [f32; 4],
    pub(super) width: u32,
    pub(super) height: u32,
}

/// The bands this painter keeps, by `El::cache` node.
#[derive(Default)]
pub(super) struct LayerCaches {
    slots: Vec<Image>,
    free: Vec<usize>,
    by_node: HashMap<u64, usize>,
    /// The cache nodes the frame being planned still draws.
    live: HashSet<u64>,
    /// Each node's band signature, for the runtime's `resident_caches`: a node listed here draws
    /// only its marker and end, so the painter must stand in for its contents.
    resident: HashMap<u64, u64>,
    bytes: u64,
    budget: u64,
    stamp: u64,
}

impl LayerCaches {
    pub(super) fn new() -> Self {
        Self { budget: DEFAULT_BUDGET, ..Self::default() }
    }

    pub(super) fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
        self.trim(0);
    }

    pub(super) fn budget(&self) -> u64 {
        self.budget
    }

    pub(super) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(super) fn entries(&self) -> usize {
        self.by_node.len()
    }

    /// Writes every band this painter keeps into the runtime's `resident_caches`, so the runtime
    /// emits only a cache marker for those subtrees and this painter composites the band instead
    /// of painting the contents. Called by a host after `paint` with the window's runtime. The map
    /// is synchronised, not appended to: a band this painter no longer holds must stop eliding its
    /// subtree, or that subtree would draw nothing.
    pub(super) fn apply_caches(&self, resident: &mut HashMap<u64, u64>) {
        resident.clear();
        resident.extend(self.resident.iter().map(|(&node, &signature)| (node, signature)));
    }

    /// Reads this frame's cache markers and decides, for each, whether to composite a kept band
    /// or paint its contents into a new one. `bins` must hold this frame's layer plans.
    pub(super) fn plan(&mut self, scene: &Scene<'_>, bins: &Bins) -> Plan {
        self.stamp += 1;
        // A subtree this frame does not draw (an animating cache has no marker while it moves)
        // stops claiming residency; its band stays for when it settles.
        self.live.clear();
        for instance in scene.instances {
            if instance.kind() == Some(Kind::Layer) && instance.params[3] == 1.0 {
                self.live.insert(unpack_u64_f32(instance.radii));
            }
        }
        self.retire_absent();
        let mut plan = Plan::default();
        for (index, instance) in scene.instances.iter().enumerate() {
            if instance.kind() != Some(Kind::Layer) || instance.params[3] != 1.0 {
                continue;
            }
            let Some(&scope) = bins.scope.get(&(index as u32)) else { continue };
            let layer = &bins.layers[scope as usize];
            if layer.show != super::bin::Show::Render {
                continue;
            }
            // A marker without contents is a band the runtime already elided (a previous frame
            // published residency); it composites from a band when this painter kept one.
            let has_children = layer.end > index as u32 + 1;
            let node = unpack_u64_f32(instance.radii);
            let signature = unpack_u64_f32(instance.uv);
            let rect = [instance.rect[0], instance.rect[1], instance.rect[2], instance.rect[3]];
            if let Some(slot) = self.by_node.get(&node).copied() {
                let image = &self.slots[slot];
                // A marker whose contents the runtime elided has nothing else to draw, so its band
                // stands in even past its comfortable scale. With the contents still emitted, a
                // move beyond one octave paints them exactly and makes a new band instead.
                if image.signature == signature && (!has_children || reachable(image.rect, rect)) {
                    self.slots[slot].used = self.stamp;
                    // A sampled band must stay resident: an elided marker has no contents to paint
                    // otherwise, and a painted one keeps the runtime from emitting them.
                    self.resident.insert(node, signature);
                    plan.samples.insert(index as u32, Sample { slot, end: layer.end });
                    continue;
                }
            }
            if !has_children {
                continue;
            }
            let (width, height) = band_size(rect);
            if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
                continue;
            }
            let needed = u64::from(width) * u64::from(height) * 4;
            // Only ask for a band this painter has room for now. Asking every frame for one that
            // is refused would rasterize the subtree for nothing.
            let old = self.by_node.get(&node).map_or(0, |slot| self.slots[*slot].bytes());
            if needed > self.budget {
                continue;
            }
            if self.bytes - old + needed > self.budget {
                self.reclaim(needed.saturating_sub(old), Some(node));
                if self.bytes - old + needed > self.budget {
                    continue;
                }
            }
            plan.recaptures.push(Recapture { at: index as u32, end: layer.end, node, signature, rect, width, height });
        }
        plan
    }

    /// Paints every band this frame asked for, off the window's own raster, and stores it.
    pub(super) fn capture(&mut self, scene: &Scene<'_>, recaptures: &[Recapture], exec: &dyn Exec) {
        for spec in recaptures {
            let start = spec.at as usize + 1;
            let end = (spec.end as usize).min(scene.instances.len());
            if start >= end {
                continue;
            }
            // The band holds the subtree in its own coordinates, so a band painted at one place
            // can be composited at another.
            let mut children: Vec<Instance> = scene.instances[start..end].to_vec();
            for instance in &mut children {
                instance.translate(-spec.rect[0], -spec.rect[1]);
            }
            // A plus-lighter cache accumulates its contents while they paint, not when the band is
            // composited; the window still sees a source-over composite.
            let additive = scene.instances[spec.at as usize].params[0] == crate::render::instance::shader_consts::LAYER_ADDITIVE_PARAM;
            let mut wrapped;
            let items: &[Instance] = if additive {
                wrapped = Vec::with_capacity(children.len() + 2);
                wrapped.push(Instance::begin_layer([0.0, 0.0, spec.width as f32, spec.height as f32], NO_CLIP,
                    crate::render::LayerSpec { blend: crate::render::Blend::PlusLighter, ..Default::default() }));
                wrapped.append(&mut children);
                wrapped.push(Instance::end_layer());
                &wrapped
            } else {
                &children
            };
            let part = scene.part(items, (spec.width, spec.height));
            if part.blocking_needs_gpu().is_some() {
                continue;
            }
            let bins = Bins::of(&part);
            let mut pixels = vec![0u8; spec.width as usize * spec.height as usize * 4];
            if bins.len() > 0 {
                let tiles: Vec<u32> = (0..bins.tile_count() as u32).collect();
                let mut target = Target::new(&mut pixels, spec.width, spec.height);
                let _ = raster::run(&part, &bins, &mut target, &tiles, exec, exec, None);
            }
            self.insert(spec.node, Image {
                signature: spec.signature,
                rect: spec.rect,
                width: spec.width,
                height: spec.height,
                pixels,
                used: self.stamp,
            });
        }
    }

    fn insert(&mut self, node: u64, image: Image) {
        let (bytes, signature) = (image.bytes(), image.signature);
        match self.by_node.get(&node).copied() {
            Some(slot) => {
                let old = self.slots[slot].bytes();
                if self.bytes - old + bytes > self.budget {
                    self.reclaim(bytes.saturating_sub(old), Some(node));
                }
                if self.bytes - old + bytes > self.budget {
                    return;
                }
                self.bytes = self.bytes.saturating_sub(old);
                self.slots[slot] = image;
            }
            None => {
                // A subtree that doesn't fit paints live until a band no longer in use goes.
                if self.bytes + bytes > self.budget {
                    self.reclaim(bytes, Some(node));
                }
                if self.bytes + bytes > self.budget {
                    return;
                }
                let slot = match self.free.pop() {
                    Some(slot) => slot,
                    None => {
                        self.slots.push(Image::default());
                        self.slots.len() - 1
                    }
                };
                self.slots[slot] = image;
                self.by_node.insert(node, slot);
            }
        }
        self.bytes += bytes;
        self.resident.insert(node, signature);
    }

    /// Stops claiming the bands of subtrees this frame does not draw (an animating cache has no
    /// marker while it moves), keeping their pixels for when it settles. Memory comes back through
    /// `reclaim` when another band needs it.
    fn retire_absent(&mut self) {
        let live = std::mem::take(&mut self.live);
        self.resident.retain(|node, _| live.contains(node));
        self.live = live;
    }

    /// Evicts least-recently-used bands that no runtime holds until `room` more bytes fit the
    /// budget, never the band of `keep` itself.
    fn reclaim(&mut self, room: u64, keep: Option<u64>) {
        while self.bytes + room > self.budget {
            let Some((&node, &slot)) = self.by_node.iter()
                .filter(|(node, _)| !self.resident.contains_key(*node) && Some(**node) != keep)
                .min_by_key(|(_, slot)| self.slots[**slot].used)
            else {
                break;
            };
            let image = std::mem::take(&mut self.slots[slot]);
            self.bytes = self.bytes.saturating_sub(image.bytes());
            self.free.push(slot);
            self.by_node.remove(&node);
        }
    }

    /// Evicts the least recently painted bands that no runtime holds (`resident`) until `room`
    /// more bytes fit `budget`. A band the runtime elides stays: dropping it would draw nothing.
    fn trim(&mut self, room: u64) {
        self.reclaim(room, None);
    }
}

impl std::ops::Index<usize> for LayerCaches {
    type Output = Image;

    fn index(&self, slot: usize) -> &Image {
        &self.slots[slot]
    }
}

/// The device-pixel size of a band covering `rect` (the marker's window rect).
fn band_size(rect: [f32; 4]) -> (u32, u32) {
    if !rect[2].is_finite() || !rect[3].is_finite() || rect[2] <= 0.0 || rect[3] <= 0.0 {
        return (0, 0);
    }
    (rect[2].ceil() as u32, rect[3].ceil() as u32)
}

/// Whether `now` may be composited from a band painted at `then`: at most one octave away on each
/// axis, so a strong zoom paints the exact layer again instead of stretching the band.
fn reachable(then: [f32; 4], now: [f32; 4]) -> bool {
    if then[2] <= 0.0 || then[3] <= 0.0 || now[2] <= 0.0 || now[3] <= 0.0 {
        return false;
    }
    let (kx, ky) = (now[2] / then[2], now[3] / then[3]);
    (1.0 / SCALE_REACH..=SCALE_REACH).contains(&kx) && (1.0 / SCALE_REACH..=SCALE_REACH).contains(&ky)
}
