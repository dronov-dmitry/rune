//! `El::cache` on the CPU painter: the band a settled subtree keeps and composites while an
//! ancestor moves or scales it, its invalidation by signature, and its byte budget.

use super::{CpuPainter, Scene, Target};
use crate::pixels::ImageAtlas;
use crate::render::{Instance, LayerSpec, NO_CLIP, pack_u64_f32};
use crate::text::Atlas;

const SIZE: (u32, u32) = (96, 64);
const NODE: u64 = 7;
const SIG: u64 = 11;

fn rect(bounds: [f32; 4], fill: [f32; 4]) -> Instance {
    Instance {
        rect: bounds,
        radii: [0.0; 4],
        fill,
        border: [0.0; 4],
        params: [0.0, crate::render::KIND_RECT, 0.0, 1.0],
        uv: [0.0; 4],
        clip: NO_CLIP,
        fade: [0; 4],
    }
}

/// A cached layer with two children, as the runtime emits one while its children are still in
/// the instance list.
fn cached(dx: f32, dy: f32, signature: u64, color: [f32; 4]) -> Vec<Instance> {
    let mut open = Instance::begin_layer(
        [16.0 + dx, 12.0 + dy, 48.0, 32.0],
        NO_CLIP,
        LayerSpec::default(),
    );
    open.params[3] = 1.0;
    open.radii = pack_u64_f32(NODE);
    open.uv = pack_u64_f32(signature);
    vec![
        open,
        rect([20.0 + dx, 16.0 + dy, 24.0, 16.0], [0.0, 0.0, 1.0, 1.0]),
        rect([28.0 + dx, 22.0 + dy, 8.0, 8.0], color),
        Instance::end_layer(),
    ]
}

/// The same drawing with no cache marker, which the cached frames must match.
fn uncached(dx: f32, dy: f32, color: [f32; 4]) -> Vec<Instance> {
    let mut open = Instance::begin_layer(
        [16.0 + dx, 12.0 + dy, 48.0, 32.0],
        NO_CLIP,
        LayerSpec::default(),
    );
    open.params[3] = 0.0;
    vec![
        open,
        rect([20.0 + dx, 16.0 + dy, 24.0, 16.0], [0.0, 0.0, 1.0, 1.0]),
        rect([28.0 + dx, 22.0 + dy, 8.0, 8.0], color),
        Instance::end_layer(),
    ]
}

fn paint_into(painter: &mut CpuPainter, instances: &[Instance], buf: &mut [u8]) {
    let atlas = Atlas::new();
    let images = ImageAtlas::default();
    let scene = Scene::new(instances, &atlas, &images, SIZE, [0.0; 4]).srgb_blend(true);
    painter
        .paint(&scene, &mut Target::new(buf, SIZE.0, SIZE.1))
        .expect("CPU paint succeeds");
}

fn max_diff(a: &[u8], b: &[u8]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.abs_diff(*y))
        .max()
        .unwrap_or(0)
}

fn px(buf: &[u8], x: u32, y: u32) -> &[u8] {
    &buf[((y * SIZE.0 + x) * 4) as usize..][..4]
}

#[test]
fn a_cached_layer_composites_a_kept_band_across_a_pan() {
    let mut painter = CpuPainter::new(1);
    let mut first = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG, [1.0, 0.0, 0.0, 1.0]),
        &mut first,
    );
    assert_eq!(painter.cache_entries(), 1, "the settled layer keeps a band");
    assert!(painter.cache_bytes() > 0);

    // Panning by whole pixels composites the band; the pixels must stay the same as a frame
    // that paints the subtree.
    for (dx, dy) in [(9.0, 5.0), (-6.0, 11.0), (0.0, 0.0)] {
        let mut want = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
        paint_into(
            &mut CpuPainter::new(1),
            &uncached(dx, dy, [1.0, 0.0, 0.0, 1.0]),
            &mut want,
        );

        painter.forget();
        let mut got = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
        paint_into(
            &mut painter,
            &cached(dx, dy, SIG, [1.0, 0.0, 0.0, 1.0]),
            &mut got,
        );
        assert_eq!(
            painter.cache_entries(),
            1,
            "a pan keeps the band at {dx:?},{dy:?}"
        );
        assert!(
            max_diff(&got, &want) <= 1,
            "cached pan differs from an uncached frame at {dx:?},{dy:?}: {}",
            max_diff(&got, &want)
        );
        // The moved inner square is lit where the cached band put it.
        let (x, y) = ((28.0 + dx) as u32, (22.0 + dy) as u32);
        assert!(
            px(&got, x, y)[2] > 200 && px(&got, x, y)[1] < 40,
            "the band's red square is at its panned place at {dx:?},{dy:?}"
        );
    }
}

#[test]
fn an_elided_marker_composites_its_band_without_children() {
    let mut painter = CpuPainter::new(1);
    let mut buf = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG, [1.0, 0.0, 0.0, 1.0]),
        &mut buf,
    );
    let mut resident = std::collections::HashMap::new();
    painter.apply_caches(&mut resident);
    assert_eq!(
        resident.get(&NODE),
        Some(&SIG),
        "the captured band is published to the runtime"
    );

    // What a runtime emits once it elides the cached subtree: the marker and its end only.
    let mut open = Instance::begin_layer(
        [16.0 + 5.0, 12.0 + 3.0, 48.0, 32.0],
        NO_CLIP,
        LayerSpec::default(),
    );
    open.params[3] = 1.0;
    open.radii = pack_u64_f32(NODE);
    open.uv = pack_u64_f32(SIG);
    let elided = [open, Instance::end_layer()];

    painter.forget();
    let mut got = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(&mut painter, &elided, &mut got);
    let mut want = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut CpuPainter::new(1),
        &uncached(5.0, 3.0, [1.0, 0.0, 0.0, 1.0]),
        &mut want,
    );
    assert!(
        max_diff(&got, &want) <= 1,
        "an elided marker draws from its band: {}",
        max_diff(&got, &want)
    );
    assert!(
        px(&got, 33, 25)[2] > 200,
        "the band's red square is at the panned place"
    );
}

#[test]
fn a_changed_signature_repaints_the_subtree() {
    let mut painter = CpuPainter::new(1);
    let mut buf = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG, [1.0, 0.0, 0.0, 1.0]),
        &mut buf,
    );
    assert_eq!(painter.cache_entries(), 1);

    painter.forget();
    buf.fill(0);
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG + 1, [0.0, 1.0, 0.0, 1.0]),
        &mut buf,
    );
    let p = px(&buf, 32, 26);
    assert!(
        p[1] > 200 && p[0] < 40,
        "a new signature draws the new green child: {p:?}"
    );
    assert_eq!(
        painter.cache_entries(),
        1,
        "the band is replaced, not multiplied"
    );
}

#[test]
fn a_band_that_does_not_fit_the_budget_paints_live() {
    let mut painter = CpuPainter::new(1);
    painter.set_cache_budget(8);
    assert_eq!(painter.cache_budget(), 8);
    let mut buf = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG, [1.0, 0.0, 0.0, 1.0]),
        &mut buf,
    );
    assert_eq!(
        painter.cache_entries(),
        0,
        "an over-budget band is not kept"
    );
    assert!(
        px(&buf, 32, 26)[2] > 200,
        "the frame still paints the subtree"
    );
}

#[test]
fn a_strong_zoom_paints_the_exact_layer_again() {
    let mut painter = CpuPainter::new(1);
    let mut buf = vec![0u8; (SIZE.0 * SIZE.1 * 4) as usize];
    paint_into(
        &mut painter,
        &cached(0.0, 0.0, SIG, [1.0, 0.0, 0.0, 1.0]),
        &mut buf,
    );

    // 2.4x the cached scale is past one octave: the exact subtree draws and a new band is made.
    let k = 2.4;
    let scaled = |dx: f32, dy: f32, color: [f32; 4]| {
        let mut open = Instance::begin_layer(
            [16.0, 12.0, 48.0 * k, 32.0 * k],
            NO_CLIP,
            LayerSpec::default(),
        );
        open.params[3] = 1.0;
        open.radii = pack_u64_f32(NODE);
        open.uv = pack_u64_f32(SIG);
        vec![
            open,
            rect(
                [20.0 * k + dx, 16.0 * k + dy, 24.0 * k, 16.0 * k],
                [0.0, 0.0, 1.0, 1.0],
            ),
            rect([28.0 * k + dx, 22.0 * k + dy, 8.0 * k, 8.0 * k], color),
            Instance::end_layer(),
        ]
    };
    painter.forget();
    buf.fill(0);
    paint_into(
        &mut painter,
        &scaled(0.0, 0.0, [1.0, 0.0, 0.0, 1.0]),
        &mut buf,
    );
    assert_eq!(
        painter.cache_entries(),
        1,
        "the band is made again at the new scale"
    );
    let (x, y) = ((28.0 * k + 4.0) as u32, (22.0 * k + 4.0) as u32);
    assert!(
        px(&buf, x, y)[2] > 200,
        "the exact layer draws at the zoomed place"
    );
}
