//! Headless CPU-painter benchmark for `El::cache()` on a dense plan: a grid of wall segments
//! under a live camera pan and zoom, painted without a GPU device.
//!
//! cargo run --profile perf -p rune --example cache_pan_zoom_cpu
//! target/perf/examples/cache_pan_zoom_cpu [--walls 4000] [--frames 60] [--threads 4]
//!
//! Prints `METRIC mode=.. case=.. metric=.. median=.. p95=.. n=..` per measurement. `build_ms`
//! is the runtime's frame (instances and damage), `paint_ms` the CPU painter into the window
//! buffer, and `total_ms` their sum: what one camera event costs.

use rune::render::cpu_boot::{CpuPainter, Scene, Target};
use rune::{Color, Cx, El, Env, LineCap, Live, Runtime, Shape, el};

const VIEW: (f32, f32) = (1280.0, 800.0);
const PLAN: (f32, f32) = (1600.0, 1000.0);
const BG: Color = Color {
    r: 0.04,
    g: 0.05,
    b: 0.06,
    a: 1.0,
};
const WALL: Color = Color {
    r: 0.82,
    g: 0.84,
    b: 0.88,
    a: 1.0,
};

struct State {
    cached: bool,
    pan: Live<[f32; 2]>,
    zoom: Live<f32>,
    shape: Shape,
}

impl State {
    fn new(cached: bool, walls: usize) -> Self {
        // A dense plan: walls on a near-square grid, each a stroked segment.
        let mut shape = Shape::with_capacity(walls);
        let cols = (walls as f64).sqrt().ceil().max(1.0) as usize;
        let (dw, dh) = (PLAN.0 / cols as f32, PLAN.1 / cols as f32);
        for i in 0..walls {
            let (cx, cy) = (
                (i % cols) as f32 * dw + dw * 0.1,
                (i / cols) as f32 * dh + dh * 0.1,
            );
            let (dx, dy) = if i % 2 == 0 {
                (dw * 0.8, 0.0)
            } else {
                (0.0, dh * 0.8)
            };
            shape = shape.line([cx, cy], [cx + dx, cy + dy], 1.0, LineCap::Butt, WALL);
        }
        State {
            cached,
            pan: Live::new([0.0, 0.0]),
            zoom: Live::new(1.0),
            shape,
        }
    }
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let mut plan = el().key("plan").size(PLAN.0, PLAN.1).shape(s.shape.clone());
    if s.cached {
        plan = plan.cache();
    }
    el().size(VIEW.0, VIEW.1).fill(BG).child(
        el().key("camera")
            .size(VIEW.0, VIEW.1)
            .absolute(0.0, 0.0)
            .clip_rounded(0.0)
            .live_offset(&s.pan)
            .live_scale(&s.zoom)
            .child(plan),
    )
}

/// Paints the runtime's current frame on the CPU and publishes its cache bands, as a window's
/// CPU frame does, returning (`build_ms` excluded) the paint time.
fn paint(rt: &mut Runtime<State>, painter: &mut CpuPainter, buf: &mut [u8], size: (u32, u32)) {
    painter.fill_masks(&mut rt.text.atlas);
    {
        let scene = Scene::new(
            &rt.instances,
            &rt.text.atlas,
            &rt.images,
            size,
            rt.clear_color(),
        )
        .srgb_blend(rt.srgb_blend())
        .fade_stops(rt.fade_stops())
        .native_surfaces(!rt.surfaces.is_empty())
        .compositor(false)
        .font_smoothing(rt.font_smoothing());
        painter
            .paint(&scene, &mut Target::new(buf, size.0, size.1))
            .expect("a CPU frame paints");
    }
    painter.apply_caches(&mut rt.text.atlas.resident_caches);
}

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn sample(
    cached: bool,
    case: &str,
    walls: usize,
    frames: usize,
    threads: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let size = (VIEW.0 as u32, VIEW.1 as u32);
    let state = State::new(cached, walls);
    let pan = state.pan.clone();
    let zoom = state.zoom.clone();
    let mut rt = Runtime::new(state, view, VIEW, Env::new(true, 1.0));
    let mut painter = CpuPainter::new(threads);
    let mut buf = vec![0u8; size.0 as usize * size.1 as usize * 4];

    // Warm: built and painted once, then settle so the plan's band exists before measuring.
    rt.frame(0.0);
    for _ in 0..8 {
        let _ = rt.frame(1.0 / 120.0);
        paint(&mut rt, &mut painter, &mut buf, size);
    }
    assert_eq!(pan.get(), [0.0, 0.0]);

    let (mut build, mut painted, mut total) = (
        Vec::with_capacity(frames),
        Vec::with_capacity(frames),
        Vec::with_capacity(frames),
    );
    for f in 0..frames {
        let t = (f + 1) as f32 / frames as f32;
        match case {
            "pan" => {
                pan.set([-PLAN.0 * 0.25 * t, -PLAN.1 * 0.2 * t]);
            }
            _ => {
                pan.set([-PLAN.0 * 0.15 * t, -PLAN.1 * 0.1 * t]);
                zoom.set(1.0 + 0.5 * t);
            }
        }
        let b0 = rune::time::now();
        rt.frame(1.0 / 120.0);
        let b = b0.elapsed().as_secs_f64() * 1000.0;
        let p0 = rune::time::now();
        paint(&mut rt, &mut painter, &mut buf, size);
        let p = p0.elapsed().as_secs_f64() * 1000.0;
        build.push(b);
        painted.push(p);
        total.push(b + p);
    }
    (build, painted, total)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let walls: usize = value("--walls").map_or(4000, |s| s.parse().expect("--walls N"));
    let frames: usize = value("--frames").map_or(60, |s| s.parse().expect("--frames N"));
    let threads: usize = value("--threads").map_or_else(
        || std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
        |s| s.parse().expect("--threads N"),
    );
    if cfg!(debug_assertions) {
        eprintln!("cache_pan_zoom_cpu: debug build; time a --profile perf build");
    }
    println!("walls={walls} threads={threads} frames={frames}");
    for (mode, cached) in [("uncached", false), ("cached", true)] {
        for case in ["pan", "pan_zoom"] {
            let (build, painted, total) = sample(cached, case, walls, frames, threads);
            for (name, mut v) in [
                ("build_ms", build),
                ("paint_ms", painted),
                ("total_ms", total),
            ] {
                let med = percentile(&mut v, 0.50);
                let p95 = percentile(&mut v, 0.95);
                let n = v.len();
                println!(
                    "METRIC mode={mode} case={case} metric={name} median={med:.3} p95={p95:.3} n={n}"
                );
            }
        }
    }
}
