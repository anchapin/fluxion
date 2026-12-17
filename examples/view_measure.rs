//! Measurement harness for the `fluxion view` TUI (Issue #4896).
//!
//! Run: `cargo run --example view_measure [path-to-output.json]`
//! Defaults to the committed 4-zone fixture. Prints load time,
//! headless first-frame time (ratatui TestBackend, labeled as such),
//! RSS after load, and the per-step scrub cost across a full-year
//! sweep of headless re-renders.

use std::path::PathBuf;
use std::time::Instant;

use fluxion::cli::view::{render_to_buffer, App, Palette, ViewData};

fn rss_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: f64 = rest
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse()
                .unwrap_or(0.0);
            return kb / 1024.0;
        }
    }
    0.0
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/view/multizone-denver.json")
        });

    let start = Instant::now();
    let data = ViewData::load(&path)?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let rss_after_load = rss_mb();

    let mut app = App::new(
        data,
        Palette::TrueColor,
        path.file_name().unwrap().to_string_lossy().into_owned(),
    );

    // Headless first frame (TestBackend): measures render compute, not
    // a real terminal's time to first frame.
    let start = Instant::now();
    let _ = render_to_buffer(&app, 100, 30)?;
    let first_frame_ms = start.elapsed().as_secs_f64() * 1e3;

    // Full-year scrub sweep: one headless re-render per hour step.
    let hours = app.data.hours;
    let start = Instant::now();
    for hour in 0..hours {
        app.scrub_to(hour);
        let _ = render_to_buffer(&app, 100, 30)?;
    }
    let sweep = start.elapsed();
    let per_step_us = sweep.as_secs_f64() * 1e6 / hours as f64;
    let rss_after_sweep = rss_mb();

    println!("fixture: {}", path.display());
    println!("hours: {} zones: {}", app.data.hours, app.data.zones);
    println!("load + parse: {load_ms:.1} ms");
    println!("first frame (headless TestBackend): {first_frame_ms:.1} ms");
    println!(
        "scrub sweep: {} steps in {:.2} s ({per_step_us:.1} us/step)",
        hours,
        sweep.as_secs_f64()
    );
    println!("RSS after load: {rss_after_load:.1} MB");
    println!("RSS after sweep: {rss_after_sweep:.1} MB");
    Ok(())
}
