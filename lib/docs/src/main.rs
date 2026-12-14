use plotters::prelude::*;
use lib::model::vieira::*;
use std::{env, path::PathBuf};

/// Renders a composite grid of scatter plots for every window in `WINDOW11X11`.
///
/// - `n`: axis bound so each subplot spans `[-n, n]` on both X and Y.
/// - `cols`: number of columns in the composite grid (rows are computed automatically).
/// - `out_path`: output file path (e.g. `"windows_composite.png"`).
/// - `omni`: index of the $5 \times 5$ omnidirectional window $\Omega$ (drawn last, captioned
///   "Omni" in red), or `None` when the set has no such window (premask).
pub fn plot_windows_with<NW, IW>(
    n: i8,
    cols: usize,
    out_path: &str,
    omni: Option<usize>,
    mut num_windows: NW,
    mut iter_win: IW,
) -> Result<(), Box<dyn std::error::Error>>
where
    NW: FnMut() -> usize,
    IW: FnMut(usize, &mut dyn FnMut(i32, i32)),
{
    let total_windows = num_windows();
    if total_windows == 0 {
        return Ok(());
    }

    let cols = cols.max(1);
    let rows = (total_windows + cols - 1) / cols;

    let cell_px: u32 = 240;
    let width = (cols as u32) * cell_px;
    let height = (rows as u32) * cell_px;

    let root = BitMapBackend::new(out_path, (width, height)).into_drawing_area();
    root.fill(&WHITE)?;

    let areas = root.split_evenly((rows, cols));

    let bound = n as i32;
    let tick_count = (2 * bound + 1).max(2) as usize;
    let mut points: Vec<Point<i8>> = Vec::new();

    for (win_idx, area) in areas.iter().enumerate() {
        if win_idx >= total_windows {
            area.fill(&WHITE)?;
            continue;
        }

        points.clear();
        iter_win(win_idx, &mut |x, y| {
            points.push((x as i8, y as i8));
        });

        let is_omni = omni == Some(win_idx);
        let color = if is_omni { RED } else { BLUE };
        let mut chart = ChartBuilder::on(area)
            .caption(
                if is_omni { format!("Omni (Win {win_idx})") } else { format!("Win {win_idx}") },
                ("sans-serif", 14).into_font(),
            )
            .margin(8)
            .x_label_area_size(24)
            .y_label_area_size(28)
            .build_cartesian_2d(-bound..bound, -bound..bound)?;

        chart
            .configure_mesh()
            .x_labels(tick_count)
            .y_labels(tick_count)
            .x_label_formatter(&|v| v.to_string())
            .y_label_formatter(&|v| v.to_string())
            .bold_line_style(BLACK.mix(0.25))
            .light_line_style(BLACK.mix(0.10))
            .max_light_lines(3)
            .draw()?;

        chart.draw_series(
            points
                .iter()
                .map(|&(x, y)| Circle::new((x as i32, y as i32), 3, color.filled())),
        )?;
    }

    root.present()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {

    let path: String = env::var("ASSETS_PREFIX").unwrap_or_else(|_| "./".to_string());

    // For an 11x11 window centered around 0, n is typically 5 (spanning -5..=5)
    // 1. Using WINDOW11X11
    plot_windows_with(
        5,
        5,
        &PathBuf::from(&path).join("window11x11.png").to_string_lossy(),
        Some(WINDOW11X11.omni()),
        // $m$ directional windows + $\Omega$ at index $m$
        || WINDOW11X11.num_windows() + 1,
        |win_idx, push| {
            WINDOW11X11.iter_win(win_idx, |x, y| push(x as i32, y as i32));
        },
    )?;

    plot_windows_with(
        5,
        5,
        &PathBuf::from(&path).join("window11x11_pre.png").to_string_lossy(),
        None,
        || WINDOW11X11.pre.num_windows(),
        |win_idx, push| {
            WINDOW11X11.pre.iter_win(win_idx, |x, y| push(x as i32, y as i32));
        },
    )?;

    plot_windows_with(
        4,
        4,
        &PathBuf::from(&path).join("window9x9.png").to_string_lossy(),
        Some(WINDOW9X9.omni()),
        // $m$ directional windows + $\Omega$ at index $m$
        || WINDOW9X9.num_windows() + 1,
        |win_idx, push| {
            WINDOW9X9.iter_win(win_idx, |x, y| push(x as i32, y as i32));
        },
    )?;

    plot_windows_with(
        4,
        4,
        &PathBuf::from(&path).join("window9x9_pre.png").to_string_lossy(),
        None,
        || WINDOW9X9.pre.num_windows(),
        |win_idx, push| {
            WINDOW9X9.pre.iter_win(win_idx, |x, y| push(x as i32, y as i32));
        },
    )?;
    Ok(())
}