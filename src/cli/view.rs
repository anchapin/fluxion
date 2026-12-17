//! Interactive terminal viewer for simulation output JSON (Issue #4896).
//!
//! `fluxion view <output.json>` opens a read-only ratatui TUI over a
//! [`SimulationOutput`] file (for example the `fluxion_out_results.json`
//! written by a direct-simulation run): a zone grid colored by hourly
//! zone temperature on a data-driven scale, an hourly end-use chart,
//! and keyboard scrubbing across the run's hours.
//!
//! Two hard-won facts from the pixelgui Phase 0 spike (Issue #4894,
//! PR #4895) are baked into the loader:
//!
//! 1. `hourly_zone_temperatures` is documented in
//!    [`crate::api::schema::SimulationOutput`] as zone-major
//!    `[num_zones][8760]`, but the CLI writer actually writes it
//!    timestep-major `[8760][num_zones]`. The loader detects the
//!    orientation from the shape (cross-checked against the hourly
//!    end-use series length when present) and transposes losslessly
//!    when the payload really is zone-major.
//! 2. Zone temperatures in a controlled run span a narrow band (the
//!    reference fixture runs 19.55 to 24.54 °C), so the color scale is
//!    anchored on the run's own min/max, never a fixed comfort band.
//!
//! The viewer never writes to the file it opens and touches no
//! physics, solver, or schema code.

use std::io::IsTerminal;
use std::path::Path;
use std::time::Instant;

use anyhow::{anyhow, bail, Result};
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use ratatui::backend::Backend;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::symbols::Marker;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Axis, Block, Borders, Chart, Dataset, GraphType, Paragraph};
use ratatui::{Frame, Terminal};

use crate::api::schema::SimulationOutput;

/// Which way the `hourly_zone_temperatures` matrix was laid out in the
/// source JSON, as detected by [`detect_orientation`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// `[num_hours][num_zones]` — what the CLI writer actually emits.
    TimestepMajor,
    /// `[num_zones][num_hours]` — the layout the schema doc describes.
    ZoneMajor,
}

/// Color depth the viewer renders for. Truecolor terminals get the
/// raw RGB ramp; anything else gets the same ramp quantized to the
/// xterm 256-color cube so colors stay ordered and distinct instead of
/// relying on the terminal's own approximation of 24-bit escapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Palette {
    TrueColor,
    Ansi256,
}

impl Palette {
    /// Pick a palette from the environment (`COLORTERM`).
    pub fn from_env() -> Self {
        match std::env::var("COLORTERM") {
            Ok(v) if v.contains("truecolor") || v.contains("24bit") => Palette::TrueColor,
            _ => Palette::Ansi256,
        }
    }

    /// Map an RGB triple into this palette.
    pub fn map(&self, rgb: (u8, u8, u8)) -> Color {
        match self {
            Palette::TrueColor => Color::Rgb(rgb.0, rgb.1, rgb.2),
            Palette::Ansi256 => quantize_to_256(rgb),
        }
    }
}

/// Quantize an RGB triple to the nearest xterm 256-palette cube entry.
pub fn quantize_to_256((r, g, b): (u8, u8, u8)) -> Color {
    fn cube(v: u8) -> u8 {
        ((v as u16 * 5 + 127) / 255) as u8
    }
    Color::Indexed(16 + 36 * cube(r) + 6 * cube(g) + cube(b))
}

/// Color ramp stops (normalized position, RGB) for the temperature
/// scale: blue through cyan and yellow to red.
const RAMP: [(f64, (u8, u8, u8)); 5] = [
    (0.00, (49, 54, 149)),
    (0.30, (50, 160, 200)),
    (0.55, (255, 255, 160)),
    (0.75, (253, 174, 97)),
    (1.00, (215, 48, 39)),
];

/// Interpolate the ramp at `t` (clamped to `[0, 1]`).
pub fn ramp_rgb(t: f64) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    for window in RAMP.windows(2) {
        let (t0, c0) = window[0];
        let (t1, c1) = window[1];
        if t <= t1 {
            let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
            let mix = |a: u8, b: u8| -> u8 { (a as f64 + (b as f64 - a as f64) * f).round() as u8 };
            return (mix(c0.0, c1.0), mix(c0.1, c1.1), mix(c0.2, c1.2));
        }
    }
    RAMP[RAMP.len() - 1].1
}

/// Normalized position of `temp` within `[min, max]`; a degenerate
/// (constant) range maps to the ramp midpoint.
pub fn normalize(temp: f64, min: f64, max: f64) -> f64 {
    if max > min {
        (temp - min) / (max - min)
    } else {
        0.5
    }
}

/// Pick a readable foreground (black or white) for text drawn on the
/// given background color, by relative luminance.
fn contrast_fg(rgb: (u8, u8, u8)) -> Color {
    let lum = (0.2126 * rgb.0 as f64 + 0.7152 * rgb.1 as f64 + 0.0722 * rgb.2 as f64) / 255.0;
    if lum > 0.55 {
        Color::Black
    } else {
        Color::White
    }
}

/// Everything the TUI needs, normalized out of a [`SimulationOutput`].
#[derive(Debug, Clone)]
pub struct ViewData {
    /// Number of hourly timesteps.
    pub hours: usize,
    /// Number of zones.
    pub zones: usize,
    /// Zone temperatures, normalized to `[hour][zone]`.
    pub zone_temps: Vec<Vec<f64>>,
    /// Orientation detected in the source payload.
    pub orientation: Orientation,
    /// Coldest zone temperature in the run (color scale anchor).
    pub temp_min: f64,
    /// Warmest zone temperature in the run (color scale anchor).
    pub temp_max: f64,
    /// Hourly heating end use (kWh), when the run recorded metering.
    pub heating_kwh: Option<Vec<f64>>,
    /// Hourly cooling end use (kWh), when the run recorded metering.
    pub cooling_kwh: Option<Vec<f64>>,
    /// Annual heating energy (kWh) from the output summary.
    pub heating_total: f64,
    /// Annual cooling energy (kWh) from the output summary.
    pub cooling_total: f64,
    /// Energy use intensity from the output summary.
    pub eui: f64,
    /// Solver that actually executed, when the output records it.
    pub effective_solver: Option<String>,
}

/// Decide the orientation of a raw `hourly_zone_temperatures` matrix.
///
/// `hours_hint` is the length of a known per-hour series from the same
/// payload (e.g. `hourly_heating_kwh`); when it matches exactly one
/// dimension it settles the question. Otherwise the shape heuristic
/// applies: a run has far more hours than zones, so the longer axis is
/// time. A square matrix is genuinely ambiguous from shape alone and
/// is read as timestep-major, the layout the CLI writer emits.
pub fn detect_orientation(rows: usize, cols: usize, hours_hint: Option<usize>) -> Orientation {
    if let Some(hint) = hours_hint {
        if rows == hint && cols != hint {
            return Orientation::TimestepMajor;
        }
        if cols == hint && rows != hint {
            return Orientation::ZoneMajor;
        }
    }
    if cols > rows {
        Orientation::ZoneMajor
    } else {
        Orientation::TimestepMajor
    }
}

/// Transpose a rectangular matrix. Lossless: values are copied, never
/// recomputed.
pub fn transpose(matrix: &[Vec<f64>]) -> Vec<Vec<f64>> {
    if matrix.is_empty() {
        return Vec::new();
    }
    let cols = matrix[0].len();
    let mut out = vec![Vec::with_capacity(matrix.len()); cols];
    for row in matrix {
        for (j, &value) in row.iter().enumerate() {
            out[j].push(value);
        }
    }
    out
}

impl ViewData {
    /// Load and normalize a [`SimulationOutput`] from a JSON file.
    /// Read-only: the file is never modified.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
        let output: SimulationOutput = serde_json::from_str(&text).map_err(|e| {
            anyhow!(
                "cannot parse {} as simulation output JSON: {e}",
                path.display()
            )
        })?;
        Self::from_output(&output)
    }

    /// Normalize an already-parsed [`SimulationOutput`].
    pub fn from_output(output: &SimulationOutput) -> Result<Self> {
        let raw = output
            .hourly_zone_temperatures
            .as_ref()
            .ok_or_else(|| anyhow!("output has no hourly_zone_temperatures to view"))?;
        if raw.is_empty() || raw[0].is_empty() {
            bail!("hourly_zone_temperatures is empty");
        }
        let cols = raw[0].len();
        if raw.iter().any(|row| row.len() != cols) {
            bail!("hourly_zone_temperatures is ragged (row lengths differ)");
        }
        let hint = output
            .hourly_heating_kwh
            .as_ref()
            .map(|v| v.len())
            .or_else(|| output.hourly_cooling_kwh.as_ref().map(|v| v.len()));
        let orientation = detect_orientation(raw.len(), cols, hint);
        let zone_temps = match orientation {
            Orientation::TimestepMajor => raw.clone(),
            Orientation::ZoneMajor => transpose(raw),
        };
        let hours = zone_temps.len();
        let zones = zone_temps[0].len();
        let (mut temp_min, mut temp_max) = (f64::INFINITY, f64::NEG_INFINITY);
        for row in &zone_temps {
            for &value in row {
                if value.is_finite() {
                    temp_min = temp_min.min(value);
                    temp_max = temp_max.max(value);
                }
            }
        }
        if !temp_min.is_finite() {
            bail!("hourly_zone_temperatures contains no finite values");
        }
        Ok(ViewData {
            hours,
            zones,
            zone_temps,
            orientation,
            temp_min,
            temp_max,
            heating_kwh: output.hourly_heating_kwh.clone(),
            cooling_kwh: output.hourly_cooling_kwh.clone(),
            heating_total: output.heating_energy,
            cooling_total: output.cooling_energy,
            eui: output.eui,
            effective_solver: output.effective_solver.clone(),
        })
    }

    /// Zone temperature at (`hour`, `zone`).
    pub fn temp_at(&self, hour: usize, zone: usize) -> f64 {
        self.zone_temps[hour][zone]
    }

    /// Peak hourly end use across both series (chart y bound); 1.0
    /// when no series was recorded.
    pub fn end_use_peak(&self) -> f64 {
        let mut peak = 0.0f64;
        for series in [&self.heating_kwh, &self.cooling_kwh].into_iter().flatten() {
            for &value in series.iter() {
                if value.is_finite() {
                    peak = peak.max(value);
                }
            }
        }
        if peak > 0.0 {
            peak
        } else {
            1.0
        }
    }

    /// Whether any hourly end-use series was recorded.
    pub fn has_end_use(&self) -> bool {
        self.heating_kwh.is_some() || self.cooling_kwh.is_some()
    }
}

/// Interactive viewer state: the loaded data plus the scrub position.
#[derive(Debug)]
pub struct App {
    /// Loaded run data.
    pub data: ViewData,
    /// Currently displayed hour index (`0..hours`).
    pub hour: usize,
    /// Rendering palette.
    pub palette: Palette,
    /// Display name of the source file.
    pub source_name: String,
}

impl App {
    /// New viewer starting at hour 0.
    pub fn new(data: ViewData, palette: Palette, source_name: String) -> Self {
        App {
            data,
            hour: 0,
            palette,
            source_name,
        }
    }

    /// Move the scrub position by `delta` hours, clamped to the run.
    pub fn scrub_by(&mut self, delta: isize) {
        let target = self.hour as isize + delta;
        self.hour = target.clamp(0, self.data.hours.saturating_sub(1) as isize) as usize;
    }

    /// Move the scrub position to an absolute hour, clamped.
    pub fn scrub_to(&mut self, hour: usize) {
        self.hour = hour.min(self.data.hours.saturating_sub(1));
    }

    /// Handle one key event. Returns `true` when the viewer should quit.
    pub fn handle_key(&mut self, key: KeyEvent) -> bool {
        if key.kind != KeyEventKind::Press {
            return false;
        }
        let day = 24isize;
        match key.code {
            KeyCode::Char('q') | KeyCode::Esc => return true,
            KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => return true,
            KeyCode::Left if key.modifiers.contains(KeyModifiers::SHIFT) => self.scrub_by(-day),
            KeyCode::Right if key.modifiers.contains(KeyModifiers::SHIFT) => self.scrub_by(day),
            KeyCode::Left => self.scrub_by(-1),
            KeyCode::Right => self.scrub_by(1),
            KeyCode::PageUp => self.scrub_by(-day),
            KeyCode::PageDown => self.scrub_by(day),
            KeyCode::Home => self.scrub_to(0),
            KeyCode::End => self.scrub_to(self.data.hours.saturating_sub(1)),
            _ => {}
        }
        false
    }

    /// Color for one zone temperature under this app's palette.
    pub fn color_for(&self, temp: f64) -> Color {
        let rgb = ramp_rgb(normalize(temp, self.data.temp_min, self.data.temp_max));
        self.palette.map(rgb)
    }
}

/// Day-of-year and hour-of-day for an hour index (hour 0 is Jan 1, 00:00).
pub fn day_and_hour(hour: usize) -> (usize, usize) {
    (hour / 24 + 1, hour % 24)
}

/// Render the whole viewer into `frame`. Pure with respect to `app`:
/// the same state always produces the same frame, which is what makes
/// the TestBackend snapshot tests meaningful.
pub fn render(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),  // title + status
            Constraint::Min(8),     // zone grid
            Constraint::Length(2),  // legend
            Constraint::Length(12), // chart
            Constraint::Length(1),  // help
        ])
        .split(area);

    render_header(frame, app, rows[0]);
    render_zone_grid(frame, app, rows[1]);
    render_legend(frame, app, rows[2]);
    render_chart(frame, app, rows[3]);

    let help = Paragraph::new(
        "Left/Right: hour   Shift+Left/Right or PgUp/PgDn: day   Home/End: year bounds   q: quit",
    )
    .style(Style::default().fg(Color::DarkGray));
    frame.render_widget(help, rows[4]);
}

fn render_header(frame: &mut Frame, app: &App, area: Rect) {
    let data = &app.data;
    let (day, hod) = day_and_hour(app.hour);
    let mut title_text = format!("  {}", app.source_name);
    if let Some(solver) = &data.effective_solver {
        title_text.push_str(&format!(" | Solver: {solver}"));
    }
    let title = Line::from(vec![
        Span::styled(
            "fluxion view",
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw(title_text),
    ]);
    let status = format!(
        "Hour {} of {} | Day {}, {:02}:00 | Zones: {} | Heating {:.1} kWh | Cooling {:.1} kWh | EUI {:.1}",
        app.hour,
        data.hours - 1,
        day,
        hod,
        data.zones,
        data.heating_total,
        data.cooling_total,
        data.eui,
    );
    let header = Paragraph::new(vec![title, Line::from(status)]);
    frame.render_widget(header, area);
}

fn render_zone_grid(frame: &mut Frame, app: &App, area: Rect) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Zones (deg C) ");
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let zones = app.data.zones;
    let cols = zones.clamp(1, 4);
    let rows_n = zones.div_ceil(cols);
    let row_areas = Layout::default()
        .direction(Direction::Vertical)
        .constraints(vec![Constraint::Ratio(1, rows_n as u32); rows_n])
        .split(inner);
    for row in 0..rows_n {
        let col_areas = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(vec![Constraint::Ratio(1, cols as u32); cols])
            .split(row_areas[row]);
        for col in 0..cols {
            let zone = row * cols + col;
            if zone >= zones {
                break;
            }
            let temp = app.data.temp_at(app.hour, zone);
            let rgb = ramp_rgb(normalize(temp, app.data.temp_min, app.data.temp_max));
            let bg = app.palette.map(rgb);
            let cell = Paragraph::new(vec![
                Line::from(Span::styled(
                    format!("Zone {}", zone + 1),
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                Line::from(format!("{temp:.2} C")),
            ])
            .style(Style::default().bg(bg).fg(contrast_fg(rgb)));
            frame.render_widget(cell, col_areas[col]);
        }
    }
}

fn render_legend(frame: &mut Frame, app: &App, area: Rect) {
    const STEPS: usize = 24;
    let mut spans = vec![Span::raw(format!(" {:.2} C ", app.data.temp_min))];
    for i in 0..STEPS {
        let t = i as f64 / (STEPS - 1) as f64;
        spans.push(Span::styled(
            "  ",
            Style::default().bg(app.palette.map(ramp_rgb(t))),
        ));
    }
    spans.push(Span::raw(format!(" {:.2} C", app.data.temp_max)));
    let lines = vec![
        Line::from(spans),
        Line::from(" zone temperature scale (run min to max)"),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_chart(frame: &mut Frame, app: &App, area: Rect) {
    let data = &app.data;
    if !data.has_end_use() {
        let block = Block::default()
            .borders(Borders::ALL)
            .title(" Hourly end use (kWh) ");
        let msg = Paragraph::new(
            "Hourly end-use series not recorded in this output (no hourly_heating_kwh / hourly_cooling_kwh).",
        )
        .block(block);
        frame.render_widget(msg, area);
        return;
    }
    let peak = data.end_use_peak();
    // Dataset borrows its points, so the point vectors are built here
    // and kept alive in this scope for the whole draw.
    let to_points = |series: &Vec<f64>| -> Vec<(f64, f64)> {
        series
            .iter()
            .enumerate()
            .map(|(h, &v)| (h as f64, v))
            .collect()
    };
    let heating_points = data.heating_kwh.as_ref().map(to_points);
    let cooling_points = data.cooling_kwh.as_ref().map(to_points);
    let marker_points = vec![(app.hour as f64, 0.0), (app.hour as f64, peak)];
    let mut datasets = Vec::new();
    if let Some(points) = &heating_points {
        datasets.push(
            Dataset::default()
                .name("Heating")
                .data(points)
                .graph_type(GraphType::Line)
                .style(Style::default().fg(Color::Red))
                .marker(Marker::Braille),
        );
    }
    if let Some(points) = &cooling_points {
        datasets.push(
            Dataset::default()
                .name("Cooling")
                .data(points)
                .graph_type(GraphType::Line)
                .style(Style::default().fg(Color::Blue))
                .marker(Marker::Braille),
        );
    }
    datasets.push(
        Dataset::default()
            .name("Hour")
            .data(&marker_points)
            .graph_type(GraphType::Line)
            .style(Style::default().fg(Color::Yellow))
            .marker(Marker::Braille),
    );
    let last = (data.hours - 1) as f64;
    let x_labels: Vec<String> = [0.0, 0.25, 0.5, 0.75, 1.0]
        .iter()
        .map(|f| format!("{:.0}", last * f))
        .collect();
    let chart = Chart::new(datasets)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Hourly end use (kWh): Heating red, Cooling blue, Hour yellow "),
        )
        .x_axis(Axis::default().bounds([0.0, last]).labels(x_labels))
        .y_axis(Axis::default().bounds([0.0, peak]).labels([
            "0".to_string(),
            format!("{:.0}", peak / 2.0),
            format!("{peak:.0}"),
        ]));
    frame.render_widget(chart, area);
}

/// Entry point for `fluxion view <path>`: load the output JSON and run
/// the interactive loop until the user quits.
pub fn run(path: &Path) -> Result<()> {
    if !std::io::stdout().is_terminal() {
        bail!("fluxion view needs an interactive terminal (stdout is not a TTY)");
    }
    let data = ViewData::load(path)?;
    let source_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let mut app = App::new(data, Palette::from_env(), source_name);
    let mut terminal = ratatui::init();
    let result = event_loop(&mut terminal, &mut app);
    ratatui::restore();
    result
}

fn event_loop<B: Backend>(terminal: &mut Terminal<B>, app: &mut App) -> Result<()>
where
    B::Error: Into<anyhow::Error>,
{
    loop {
        terminal
            .draw(|frame| render(frame, app))
            .map_err(Into::into)?;
        if let Event::Key(key) = event::read()? {
            if app.handle_key(key) {
                return Ok(());
            }
        }
    }
}

/// Headless render helper used by the snapshot tests and the bench:
/// draw `app` once into a `width` x `height` buffer.
pub fn render_to_buffer(app: &App, width: u16, height: u16) -> Result<Buffer> {
    let backend = ratatui::backend::TestBackend::new(width, height);
    let mut terminal = Terminal::new(backend).map_err(|e| anyhow!("{e}"))?;
    terminal
        .draw(|frame| render(frame, app))
        .map_err(|e| anyhow!("{e}"))?;
    Ok(terminal.backend().buffer().clone())
}

/// Timing helper: how long one headless first frame takes for `app`
/// (load excluded). Used by the measurement test.
pub fn first_frame_time(app: &App) -> std::time::Duration {
    let start = Instant::now();
    let _ = render_to_buffer(app, 100, 30);
    start.elapsed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossterm::event::KeyEventKind;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn key_mod(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
        KeyEvent::new(code, modifiers)
    }

    /// Small synthetic output: 48 hours, 2 zones, zone-major layout,
    /// with end-use series present.
    fn synthetic_zone_major() -> SimulationOutput {
        let mut out = SimulationOutput {
            eui: 100.0,
            heating_energy: 500.0,
            cooling_energy: 50.0,
            ..Default::default()
        };
        // Zone-major: [2 zones][48 hours]; zone 0 warms 20 -> 21,
        // zone 1 cools 24 -> 23.
        let zone0: Vec<f64> = (0..48).map(|h| 20.0 + h as f64 / 47.0).collect();
        let zone1: Vec<f64> = (0..48).map(|h| 24.0 - h as f64 / 47.0).collect();
        out.hourly_zone_temperatures = Some(vec![zone0, zone1]);
        out.hourly_heating_kwh = Some((0..48).map(|h| (h % 24) as f64 * 0.5).collect());
        out.hourly_cooling_kwh = Some(vec![0.25; 48]);
        out
    }

    #[test]
    fn orientation_detection_prefers_hint() {
        // 8760 x 4 with a per-hour hint of 8760: timestep-major.
        assert_eq!(
            detect_orientation(8760, 4, Some(8760)),
            Orientation::TimestepMajor
        );
        // 4 x 8760 with the same hint: zone-major.
        assert_eq!(
            detect_orientation(4, 8760, Some(8760)),
            Orientation::ZoneMajor
        );
        // No hint: the longer axis is time.
        assert_eq!(
            detect_orientation(8760, 4, None),
            Orientation::TimestepMajor
        );
        assert_eq!(detect_orientation(4, 8760, None), Orientation::ZoneMajor);
        // Square stays timestep-major (the CLI writer's layout).
        assert_eq!(detect_orientation(24, 24, None), Orientation::TimestepMajor);
    }

    #[test]
    fn transpose_is_lossless() {
        let m = vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        let t = transpose(&m);
        assert_eq!(t, vec![vec![1.0, 4.0], vec![2.0, 5.0], vec![3.0, 6.0]]);
        assert_eq!(transpose(&t), m);
    }

    #[test]
    fn loader_normalizes_zone_major_payload() {
        let out = synthetic_zone_major();
        let data = ViewData::from_output(&out).unwrap();
        assert_eq!(data.orientation, Orientation::ZoneMajor);
        assert_eq!(data.hours, 48);
        assert_eq!(data.zones, 2);
        // After normalization, [hour][zone] matches the source series.
        assert_eq!(data.temp_at(0, 0), 20.0);
        assert_eq!(data.temp_at(47, 0), 21.0);
        assert_eq!(data.temp_at(0, 1), 24.0);
        assert_eq!(data.temp_at(47, 1), 23.0);
        assert_eq!(data.temp_min, 20.0);
        assert_eq!(data.temp_max, 24.0);
    }

    #[test]
    fn loader_accepts_timestep_major_payload() {
        let mut out = synthetic_zone_major();
        let zones = out.hourly_zone_temperatures.take().unwrap();
        out.hourly_zone_temperatures = Some(transpose(&zones));
        let data = ViewData::from_output(&out).unwrap();
        assert_eq!(data.orientation, Orientation::TimestepMajor);
        assert_eq!(data.temp_at(47, 0), 21.0);
        assert_eq!(data.temp_at(47, 1), 23.0);
    }

    #[test]
    fn loader_rejects_missing_or_ragged_temperatures() {
        let mut out = SimulationOutput::default();
        assert!(ViewData::from_output(&out).is_err());
        out.hourly_zone_temperatures = Some(vec![vec![1.0, 2.0], vec![3.0]]);
        assert!(ViewData::from_output(&out).is_err());
    }

    #[test]
    fn ramp_endpoints_and_midpoint() {
        assert_eq!(ramp_rgb(0.0), (49, 54, 149));
        assert_eq!(ramp_rgb(1.0), (215, 48, 39));
        // Clamping outside [0, 1].
        assert_eq!(ramp_rgb(-3.0), ramp_rgb(0.0));
        assert_eq!(ramp_rgb(7.5), ramp_rgb(1.0));
        // Degenerate range normalizes to the midpoint.
        assert_eq!(normalize(21.0, 21.0, 21.0), 0.5);
    }

    #[test]
    fn quantize_to_256_stays_in_cube() {
        match quantize_to_256((49, 54, 149)) {
            Color::Indexed(i) => assert!((16..=231).contains(&i)),
            other => panic!("expected Indexed, got {other:?}"),
        }
        assert_eq!(quantize_to_256((0, 0, 0)), Color::Indexed(16));
        assert_eq!(quantize_to_256((255, 255, 255)), Color::Indexed(231));
    }

    #[test]
    fn scrub_clamps_and_jumps() {
        let data = ViewData::from_output(&synthetic_zone_major()).unwrap();
        let mut app = App::new(data, Palette::TrueColor, "synthetic.json".to_string());
        assert_eq!(app.hour, 0);
        app.handle_key(key(KeyCode::Right));
        assert_eq!(app.hour, 1);
        app.handle_key(key(KeyCode::Left));
        app.handle_key(key(KeyCode::Left));
        assert_eq!(app.hour, 0, "scrub clamps at hour 0");
        app.handle_key(key(KeyCode::PageDown));
        assert_eq!(app.hour, 24, "PageDown jumps a day");
        app.handle_key(key_mod(KeyCode::Right, KeyModifiers::SHIFT));
        assert_eq!(
            app.hour, 47,
            "Shift+Right jumps a day and clamps at the end"
        );
        app.handle_key(key(KeyCode::Home));
        assert_eq!(app.hour, 0);
        app.handle_key(key(KeyCode::End));
        assert_eq!(app.hour, 47);
        assert!(app.handle_key(key(KeyCode::Char('q'))), "q quits");
        // Release events are ignored (no double-stepping).
        let mut release = key(KeyCode::Right);
        release.kind = KeyEventKind::Release;
        let before = app.hour;
        assert!(!app.handle_key(release));
        assert_eq!(app.hour, before);
    }

    #[test]
    fn day_and_hour_math() {
        assert_eq!(day_and_hour(0), (1, 0));
        assert_eq!(day_and_hour(4380), (183, 12));
        assert_eq!(day_and_hour(8759), (365, 23));
    }

    /// Path to the committed 4-zone fixture: a genuine CLI run of a
    /// 4-zone model (derived from examples/minimal.flux) against
    /// Denver TMY weather, the same recipe as the #4894 spike fixture.
    fn fixture_path() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/view/multizone-denver.json")
    }

    #[test]
    fn fixture_loads_and_sampled_values_match_raw_json() {
        let path = fixture_path();
        let raw: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let data = ViewData::load(&path).unwrap();
        assert_eq!(data.orientation, Orientation::TimestepMajor);
        assert_eq!(data.hours, 8760);
        assert_eq!(data.zones, 4);
        // Sampled cells must equal the raw JSON exactly (the loader
        // copies values; it never recomputes them). Samples: first
        // hour first zone, a mid-year hour, and the final hour.
        let raw_temps = raw["hourly_zone_temperatures"].as_array().unwrap();
        for (hour, zone) in [(0usize, 0usize), (4000, 2), (8759, 3), (4380, 1)] {
            let expected = raw_temps[hour][zone].as_f64().unwrap();
            assert_eq!(
                data.temp_at(hour, zone),
                expected,
                "cell [{hour}][{zone}] must match the fixture JSON exactly"
            );
        }
        assert_eq!(data.heating_total, raw["heating_energy"].as_f64().unwrap());
        assert!(data.has_end_use(), "fixture run recorded hourly end use");
        assert!(
            data.temp_max > data.temp_min,
            "controlled zones still vary across the year"
        );
    }

    fn buffer_lines(buffer: &Buffer) -> Vec<String> {
        let area = buffer.area;
        (0..area.height)
            .map(|y| {
                let line: String = (0..area.width).map(|x| buffer[(x, y)].symbol()).collect();
                line.trim_end().to_string()
            })
            .collect()
    }

    fn snapshot_at(hour: usize) -> Vec<String> {
        let data = ViewData::load(&fixture_path()).unwrap();
        let mut app = App::new(
            data,
            Palette::TrueColor,
            "multizone-denver.json".to_string(),
        );
        app.scrub_to(hour);
        let buffer = render_to_buffer(&app, 100, 30).unwrap();
        buffer_lines(&buffer)
    }

    #[test]
    fn snapshot_hour_0() {
        let lines = snapshot_at(0);
        assert_eq!(lines, SNAPSHOT_HOUR_0);
        assert!(lines[1].contains("Hour 0 of 8759"));
    }

    #[test]
    fn snapshot_mid_year() {
        let lines = snapshot_at(4380);
        assert_eq!(lines, SNAPSHOT_MID_YEAR);
        assert!(lines[1].contains("Hour 4380 of 8759"));
    }

    #[test]
    fn snapshot_last_hour() {
        let lines = snapshot_at(8759);
        assert_eq!(lines, SNAPSHOT_LAST_HOUR);
        assert!(lines[1].contains("Hour 8759 of 8759"));
    }

    const SNAPSHOT_HOUR_0: &[&str] = &[
    "fluxion view  multizone-denver.json | Solver: 5r1c",
    "Hour 0 of 8759 | Day 1, 00:00 | Zones: 4 | Heating 37301.8 kWh | Cooling 3092.3 kWh | EUI 177.2",
    "┌ Zones (deg C) ───────────────────────────────────────────────────────────────────────────────────┐",
    "│Zone 1                   Zone 2                  Zone 3                   Zone 4                  │",
    "│20.00 C                  20.00 C                 20.00 C                  20.00 C                 │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    " 19.55 C                                                  24.54 C",
    " zone temperature scale (run min to max)",
    "┌ Hourly end use (kWh): Heating red, Cooling blue, Hour yellow ────────────────────────────────────┐",
    "│21│⡇⡇   ⢀   ⢀                                                                                     │",
    "│  │⡇⡇   ⣿   ⢸                                                                              ⢰      │",
    "│  │⡇⡇ ⢀⡄⣿   ⣿⡇ ⣤   ⢀⡄                                                                      ⣾ ⣄    │",
    "│  │⡇⣷⡀⢸⡇⣿⣰⣿⣧⣿⡇⢰⣿⣿⡆⢸⣾⣇      ⡀ ⢀                                                   ⣤⣤⡄ ⣸ ⣸⢀⣤⣶⣿⣿⣿  ⢰⣾│",
    "│11│⡇⢿⣷⣿⣷⢿⣿⣿⣿⣿⣿⣾⢿⣿⣿⣸⣿⣿⡄⣰⣧⣧  ⣷ ⢸⡆   ⢀                                       ⡄   ⢀⢀⡄⣿⣿⡇⣦⣿⣾⣿⣿⣿⣿⡟⣿⣿⣿⣧⣼⣿│",
    "│  │⡇⢸⣿⣿⢹⠘⣿⡿⣿⢻⣿⣿⠘⡟⣿⣿⣿⢿⣿⣿⣿⣿⣿⣤⣿⣇⣿⣿⢠⡆⢀⣿⢰⡀⣄      ⢸⡆    ⣤    ⣀⢰⡄⡀   ⡀  ⢀⢀    ⡇⢸⣄⣿⣰⣷⣦⣼⣾⣧⣿⢿⣿⣿⣿⣿⡏⡿⣿⠹⠃⠋⠈⣿⣿⣿⢻│",
    "│  │⡇⠘⢻⣿⢸ ⣿⠃⠙ ⠘⣿ ⠃⡿⡟⡿⠸⣿⣿⣿⢻⣿⣿⢻⣿⣿⣿⣿⣷⣾⣿⣿⣿⣿⡀⣤⣧⢠⡄⣀⡀⢀⡀⣀⣴⣾⣿⡀⣿⢰⣾⣿⣿⣿⣧⣿⢰⣾⣿ ⣴⣾⣼⣷⡄⡄⣀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠈⣿⡿ ⠿⡇⡇⣿    ⠘⢻⡟ │",
    "│0 │⡇⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣄⣆⣀⣀⣀⣀⣄⣴⣇⣀⣄⣀⣠⣿⣿⣼⣄⣷⣿⣇⣼⣇⣿⣿⣿⣿⣧⣿⣿⣿⣿⣿⣿⣿⣿⣼⣿⣿⣾⣿⣿⣿⣿⣷⣇⣿⣸⣾⣼⣠⣆⣀⣠⣄⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀│",
    "│  └───────────────────────────────────────────────────────────────────────────────────────────────│",
    "│  0                           2190               4380               6569                      8759│",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    "Left/Right: hour   Shift+Left/Right or PgUp/PgDn: day   Home/End: year bounds   q: quit",
];
    const SNAPSHOT_MID_YEAR: &[&str] = &[
    "fluxion view  multizone-denver.json | Solver: 5r1c",
    "Hour 4380 of 8759 | Day 183, 12:00 | Zones: 4 | Heating 37301.8 kWh | Cooling 3092.3 kWh | EUI 177.2",
    "┌ Zones (deg C) ───────────────────────────────────────────────────────────────────────────────────┐",
    "│Zone 1                   Zone 2                  Zone 3                   Zone 4                  │",
    "│24.00 C                  24.00 C                 24.00 C                  24.00 C                 │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    " 19.55 C                                                  24.54 C",
    " zone temperature scale (run min to max)",
    "┌ Hourly end use (kWh): Heating red, Cooling blue, Hour yellow ────────────────────────────────────┐",
    "│21│⢀⡇   ⢀   ⢀                                     ⢸                                               │",
    "│  │⢸⡇   ⣿   ⢸                                     ⢸                                        ⢰      │",
    "│  │⢸⡇ ⢀⡄⣿   ⣿⡇ ⣤   ⢀⡄                             ⢸                                        ⣾ ⣄    │",
    "│  │⢸⣷⡀⢸⡇⣿⣰⣿⣧⣿⡇⢰⣿⣿⡆⢸⣾⣇      ⡀ ⢀                    ⢸                              ⣤⣤⡄ ⣸ ⣸⢀⣤⣶⣿⣿⣿  ⢰⣾│",
    "│11│⢸⢿⣷⣿⣷⢿⣿⣿⣿⣿⣿⣾⢿⣿⣿⣸⣿⣿⡄⣰⣧⣧  ⣷ ⢸⡆   ⢀               ⢸                       ⡄   ⢀⢀⡄⣿⣿⡇⣦⣿⣾⣿⣿⣿⣿⡟⣿⣿⣿⣧⣼⣿│",
    "│  │⡇⢸⣿⣿⢹⠘⣿⡿⣿⢻⣿⣿⠘⡟⣿⣿⣿⢿⣿⣿⣿⣿⣿⣤⣿⣇⣿⣿⢠⡆⢀⣿⢰⡀⣄      ⢸⡆    ⢸    ⣀⢰⡄⡀   ⡀  ⢀⢀    ⡇⢸⣄⣿⣰⣷⣦⣼⣾⣧⣿⢿⣿⣿⣿⣿⡏⡿⣿⠹⠃⠋⠈⣿⣿⣿⢻│",
    "│  │⡇⠘⢻⣿⢸ ⣿⠃⠙ ⠘⣿ ⠃⡿⡟⡿⠸⣿⣿⣿⢻⣿⣿⢻⣿⣿⣿⣿⣷⣾⣿⣿⣿⣿⡀⣤⣧⢠⡄⣀⡀⢀⡀⣀⣴⣾⢸⡀⣿⢰⣾⣿⣿⣿⣧⣿⢰⣾⣿ ⣴⣾⣼⣷⡄⡄⣀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠈⣿⡿ ⠿⡇⡇⣿    ⠘⢻⡟ │",
    "│0 │⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣄⣆⣀⣀⣀⣀⣄⣴⣇⣀⣄⣀⣠⣿⣿⣼⣄⣷⣿⣇⣼⣇⣿⣿⣿⢸⣧⣿⣿⣿⣿⣿⣿⣿⣿⣼⣿⣿⣾⣿⣿⣿⣿⣷⣇⣿⣸⣾⣼⣠⣆⣀⣠⣄⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀│",
    "│  └───────────────────────────────────────────────────────────────────────────────────────────────│",
    "│  0                           2190               4380               6569                      8759│",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    "Left/Right: hour   Shift+Left/Right or PgUp/PgDn: day   Home/End: year bounds   q: quit",
];
    const SNAPSHOT_LAST_HOUR: &[&str] = &[
    "fluxion view  multizone-denver.json | Solver: 5r1c",
    "Hour 8759 of 8759 | Day 365, 23:00 | Zones: 4 | Heating 37301.8 kWh | Cooling 3092.3 kWh | EUI 177.2",
    "┌ Zones (deg C) ───────────────────────────────────────────────────────────────────────────────────┐",
    "│Zone 1                   Zone 2                  Zone 3                   Zone 4                  │",
    "│20.00 C                  20.00 C                 20.00 C                  20.00 C                 │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "│                                                                                                  │",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    " 19.55 C                                                  24.54 C",
    " zone temperature scale (run min to max)",
    "┌ Hourly end use (kWh): Heating red, Cooling blue, Hour yellow ────────────────────────────────────┐",
    "│21│⢀⡇   ⢀   ⢀                                                                                    ⢸│",
    "│  │⢸⡇   ⣿   ⢸                                                                              ⢰     ⢸│",
    "│  │⢸⡇ ⢀⡄⣿   ⣿⡇ ⣤   ⢀⡄                                                                      ⣾ ⣄   ⢸│",
    "│  │⢸⣷⡀⢸⡇⣿⣰⣿⣧⣿⡇⢰⣿⣿⡆⢸⣾⣇      ⡀ ⢀                                                   ⣤⣤⡄ ⣸ ⣸⢀⣤⣶⣿⣿⣿  ⢰⢸│",
    "│11│⢸⢿⣷⣿⣷⢿⣿⣿⣿⣿⣿⣾⢿⣿⣿⣸⣿⣿⡄⣰⣧⣧  ⣷ ⢸⡆   ⢀                                       ⡄   ⢀⢀⡄⣿⣿⡇⣦⣿⣾⣿⣿⣿⣿⡟⣿⣿⣿⣧⣼⢸│",
    "│  │⡇⢸⣿⣿⢹⠘⣿⡿⣿⢻⣿⣿⠘⡟⣿⣿⣿⢿⣿⣿⣿⣿⣿⣤⣿⣇⣿⣿⢠⡆⢀⣿⢰⡀⣄      ⢸⡆    ⣤    ⣀⢰⡄⡀   ⡀  ⢀⢀    ⡇⢸⣄⣿⣰⣷⣦⣼⣾⣧⣿⢿⣿⣿⣿⣿⡏⡿⣿⠹⠃⠋⠈⣿⣿⣿⢸│",
    "│  │⡇⠘⢻⣿⢸ ⣿⠃⠙ ⠘⣿ ⠃⡿⡟⡿⠸⣿⣿⣿⢻⣿⣿⢻⣿⣿⣿⣿⣷⣾⣿⣿⣿⣿⡀⣤⣧⢠⡄⣀⡀⢀⡀⣀⣴⣾⣿⡀⣿⢰⣾⣿⣿⣿⣧⣿⢰⣾⣿ ⣴⣾⣼⣷⡄⡄⣀⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⠈⣿⡿ ⠿⡇⡇⣿    ⠘⢻⡟⢸│",
    "│0 │⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣄⣆⣀⣀⣀⣀⣄⣴⣇⣀⣄⣀⣠⣿⣿⣼⣄⣷⣿⣇⣼⣇⣿⣿⣿⣿⣧⣿⣿⣿⣿⣿⣿⣿⣿⣼⣿⣿⣾⣿⣿⣿⣿⣷⣇⣿⣸⣾⣼⣠⣆⣀⣠⣄⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⣀⢸│",
    "│  └───────────────────────────────────────────────────────────────────────────────────────────────│",
    "│  0                           2190               4380               6569                      8759│",
    "└──────────────────────────────────────────────────────────────────────────────────────────────────┘",
    "Left/Right: hour   Shift+Left/Right or PgUp/PgDn: day   Home/End: year bounds   q: quit",
];
}
