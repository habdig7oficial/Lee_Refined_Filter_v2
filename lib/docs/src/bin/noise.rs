//! Lee (1994) vs Gierull (2021) phase-noise models: plots, a CSV of the tables and the numbers of
//! `noise_models.md` (`ASSETS_PREFIX=target/doc cargo run --release -p docs --bin noise`).

use lib::noise::{table::{cdf, kl_distance}, Gierull, Lee, NoiseTable, PhaseModel};
use plotters::prelude::*;
use std::{env, f64::consts::PI, fmt::Write as _, path::PathBuf, time::Instant};

type Res = Result<(), Box<dyn std::error::Error>>;

const PALETTE: [RGBColor; 5] = [RGBColor(31, 119, 180), RGBColor(255, 127, 14), RGBColor(44, 160, 44), RGBColor(214, 39, 40), RGBColor(148, 103, 189)];

fn out(name: &str) -> String {
    let dir = env::var("ASSETS_PREFIX").unwrap_or_else(|_| "./".into());
    PathBuf::from(dir).join(name).to_string_lossy().into_owned()
}

/// Shapes of one model's pdf: left, several $L$ at $\vert\rho\vert = 0.7$; right, several
/// $\vert\rho\vert$ at $L = 8$. Written to `noise_<file>_shapes.png`.
fn plot_shapes(file: &str, title: &str, looks: &[(String, Box<dyn PhaseModel>)], at_l8: &dyn PhaseModel) -> Res {
    let path = out(&format!("noise_{file}_shapes.png"));
    let root = BitMapBackend::new(&path, (1300, 520)).into_drawing_area();
    root.fill(&WHITE)?;
    let root = root.titled(title, ("sans-serif", 22))?;
    let (left, right) = root.split_horizontally(650);
    let xs: Vec<f64> = (0..=600).map(|i| -PI + 2.0 * PI * i as f64 / 600.0).collect();

    let mut ch = ChartBuilder::on(&left)
        .caption("|rho| = 0.7, varying L", ("sans-serif", 17))
        .margin(10).x_label_area_size(34).y_label_area_size(44)
        .build_cartesian_2d(-PI..PI, 0.0..2.2)?;
    ch.configure_mesh().x_desc("psi (rad)").y_desc("f(psi)").draw()?;
    for (c, (label, m)) in looks.iter().enumerate() {
        let col = PALETTE[c % 5];
        ch.draw_series(LineSeries::new(xs.iter().map(|&x| (x, m.pdf(x, 0.7))), col.stroke_width(2)))?
            .label(label.clone()).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
    }
    ch.configure_series_labels().background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;

    let mut ch = ChartBuilder::on(&right)
        .caption("L = 8, varying |rho|", ("sans-serif", 17))
        .margin(10).x_label_area_size(34).y_label_area_size(44)
        .build_cartesian_2d(-PI..PI, 0.0..7.0)?;
    ch.configure_mesh().x_desc("psi (rad)").y_desc("f(psi)").draw()?;
    for (c, rho) in [0.0, 0.3, 0.6, 0.8, 0.95].into_iter().enumerate() {
        let col = PALETTE[c];
        ch.draw_series(LineSeries::new(xs.iter().map(|&x| (x, at_l8.pdf(x, rho))), col.stroke_width(2)))?
            .label(format!("|rho| = {rho}")).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
    }
    ch.configure_series_labels().background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    root.present()?;
    Ok(())
}

/// Cumulative distribution $F(\psi)$ of one model, same panels as [`plot_shapes`]. The dashed
/// lines at $F = \frac{1 \mp \xi}{2}$ ($\xi = 0.9$) cross each curve at $\mp\psi_\xi$. Written to
/// `noise_<file>_cdf.png`.
fn plot_cdf(file: &str, title: &str, looks: &[(String, Box<dyn PhaseModel>)], at_l8: &dyn PhaseModel) -> Res {
    let path = out(&format!("noise_{file}_cdf.png"));
    let root = BitMapBackend::new(&path, (1300, 520)).into_drawing_area();
    root.fill(&WHITE)?;
    let root = root.titled(title, ("sans-serif", 22))?;
    let (left, right) = root.split_horizontally(650);
    let xs: Vec<f64> = (0..=300).map(|i| -PI + 2.0 * PI * i as f64 / 300.0).collect();
    let xi = 0.9;
    let panels: [(&DrawingArea<BitMapBackend, plotters::coord::Shift>, &str, Vec<(String, &dyn PhaseModel, f64)>); 2] = [
        (&left, "|rho| = 0.7, varying L", looks.iter().map(|(l, m)| (l.clone(), m.as_ref(), 0.7)).collect()),
        (&right, "L = 8, varying |rho|", [0.0, 0.3, 0.6, 0.8, 0.95].into_iter().map(|r| (format!("|rho| = {r}"), at_l8, r)).collect()),
    ];
    for (area, caption, curves) in panels {
        let mut ch = ChartBuilder::on(area)
            .caption(caption, ("sans-serif", 17))
            .margin(10).x_label_area_size(34).y_label_area_size(44)
            .build_cartesian_2d(-PI..PI, 0.0..1.0)?;
        ch.configure_mesh().x_desc("psi (rad)").y_desc("F(psi)").draw()?;
        for (c, (label, m, rho)) in curves.into_iter().enumerate() {
            let col = PALETTE[c % 5];
            ch.draw_series(LineSeries::new(xs.iter().map(|&x| (x, cdf(m, rho, x))), col.stroke_width(2)))?
                .label(label).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
        }
        for level in [(1.0 - xi) / 2.0, (1.0 + xi) / 2.0] {
            ch.draw_series(DashedLineSeries::new([(-PI, level), (PI, level)], 8, 5, BLACK.mix(0.6).stroke_width(1)))?;
        }
        ch.draw_series(std::iter::once(PathElement::new([(-PI, 0.95), (-PI, 0.95)], BLACK)))?
            .label("F = (1 -/+ xi)/2, xi = 0.9").legend(|(x, y)| PathElement::new([(x, y), (x + 18, y)], BLACK.mix(0.6)));
        ch.configure_series_labels().position(SeriesLabelPosition::UpperLeft).background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    }
    root.present()?;
    Ok(())
}

/// Paper Fig. 3 setting: $\vert\rho\vert = 0.7$, Lee at $L = 3.49, 5.49, 7.49, 9.49$ (solid) vs
/// Gierull at $L = 3, 5, 7, 9$ (dashed).
fn plot_pdfs() -> Res {
    let path = out("noise_pdf_compare.png");
    let root = BitMapBackend::new(&path, (900, 560)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut ch = ChartBuilder::on(&root)
        .caption("Phase pdf, |rho| = 0.7: Lee L+0.49 (solid) vs Gierull L (dashed)", ("sans-serif", 20))
        .margin(12).x_label_area_size(36).y_label_area_size(48)
        .build_cartesian_2d(-PI..PI, 0.0..1.8)?;
    ch.configure_mesh().x_desc("psi (rad)").y_desc("f(psi)").draw()?;
    for (c, l) in [3u32, 5, 7, 9].into_iter().enumerate() {
        let (lee, g) = (Lee::new(l as f64 + 0.49), Gierull::new(l));
        let xs: Vec<f64> = (0..=400).map(|i| -PI + 2.0 * PI * i as f64 / 400.0).collect();
        let col = PALETTE[c];
        ch.draw_series(LineSeries::new(xs.iter().map(|&x| (x, lee.pdf(x, 0.7))), col.stroke_width(2)))?
            .label(format!("L = {l} / {}.49", l)).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
        ch.draw_series(DashedLineSeries::new(xs.iter().map(|&x| (x, g.pdf(x, 0.7))), 6, 4, col.stroke_width(1)))?;
    }
    ch.configure_series_labels().background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    root.present()?;
    Ok(())
}

/// $\psi_\xi(\vert\rho\vert)$ ($\xi = 0.9$) for integer $L$: Lee (lines) and Gierull (markers) coincide.
fn plot_psi_xi(tables: &[(u32, NoiseTable, NoiseTable)]) -> Res {
    let path = out("noise_psi_xi.png");
    let root = BitMapBackend::new(&path, (900, 560)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut ch = ChartBuilder::on(&root)
        .caption("Phase limit psi_xi (xi = 0.9): Lee (lines), Gierull (dots)", ("sans-serif", 20))
        .margin(12).x_label_area_size(36).y_label_area_size(48)
        .build_cartesian_2d(0.0..1.0, 0.0..3.0)?;
    ch.configure_mesh().x_desc("|rho|").y_desc("psi_xi (rad)").draw()?;
    for (c, (l, lee, g)) in tables.iter().enumerate() {
        let col = PALETTE[c % 5];
        let rs: Vec<f64> = (0..=200).map(|i| 0.999 * i as f64 / 200.0).collect();
        ch.draw_series(LineSeries::new(rs.iter().map(|&r| (r, lee.psi_xi(r))), col.stroke_width(2)))?
            .label(format!("L = {l}")).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
        ch.draw_series(rs.iter().step_by(10).map(|&r| Circle::new((r, g.psi_xi(r)), 3, col.filled())))?;
    }
    ch.configure_series_labels().background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    root.present()?;
    Ok(())
}

/// What the filter sees when $L$ is not an integer: $\psi_\xi$(Lee, $L + 0.49$) $-$ $\psi_\xi$(Gierull, $L$).
fn plot_noninteger(rows: &[(f64, u32, NoiseTable, NoiseTable)]) -> Res {
    let path = out("noise_noninteger_diff.png");
    let root = BitMapBackend::new(&path, (900, 560)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut ch = ChartBuilder::on(&root)
        .caption("psi_xi(Lee, L+0.49) - psi_xi(Gierull, L), xi = 0.9", ("sans-serif", 20))
        .margin(12).x_label_area_size(36).y_label_area_size(60)
        .build_cartesian_2d(0.0..1.0, -0.15..0.01)?;
    ch.configure_mesh().x_desc("|rho|").y_desc("difference (rad)").draw()?;
    for (c, (lf, l, lee, g)) in rows.iter().enumerate() {
        let col = PALETTE[c % 5];
        ch.draw_series(LineSeries::new((0..=200).map(|i| 0.999 * i as f64 / 200.0).map(|r| (r, lee.psi_xi(r) - g.psi_xi(r))), col.stroke_width(2)))?
            .label(format!("L = {lf} vs {l}")).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
    }
    ch.configure_series_labels().position(SeriesLabelPosition::LowerLeft).background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    root.present()?;
    Ok(())
}

/// KL distance $d_{KL}(\text{Lee}_{L+0.49}, \text{Gierull}_L)$ vs $L$ (log-log) for three coherences.
fn plot_kl(kl: &[(f64, Vec<(u32, f64)>)]) -> Res {
    let path = out("noise_kl.png");
    let root = BitMapBackend::new(&path, (900, 560)).into_drawing_area();
    root.fill(&WHITE)?;
    let mut ch = ChartBuilder::on(&root)
        .caption("KL distance Lee(L+0.49) vs Gierull(L)", ("sans-serif", 20))
        .margin(12).x_label_area_size(36).y_label_area_size(60)
        .build_cartesian_2d((2.0..1200.0).log_scale(), (1e-9..1e-1).log_scale())?;
    ch.configure_mesh().x_desc("L").y_desc("d_KL").y_label_formatter(&|v| format!("{v:.0e}")).draw()?;
    for (c, (rho, pts)) in kl.iter().enumerate() {
        let col = PALETTE[c];
        ch.draw_series(LineSeries::new(pts.iter().map(|&(l, d)| (l as f64, d)), col.stroke_width(2)))?
            .label(format!("|rho| = {rho}")).legend(move |(x, y)| PathElement::new([(x, y), (x + 18, y)], col.stroke_width(2)));
        ch.draw_series(pts.iter().map(|&(l, d)| Circle::new((l as f64, d), 3, col.filled())))?;
    }
    // the paper's Table 2 (|rho| = 0.7)
    let paper = [(3.0, 0.0054), (10.0, 0.0006), (20.0, 0.0002), (50.0, 2.4e-5), (100.0, 5.8e-6), (170.0, 2.1e-6)];
    ch.draw_series(paper.iter().map(|&p| Cross::new(p, 6, BLACK.stroke_width(2))))?
        .label("paper Table 2").legend(|(x, y)| Cross::new((x + 9, y), 5, BLACK.stroke_width(2)));
    ch.configure_series_labels().background_style(WHITE.mix(0.8)).border_style(BLACK).draw()?;
    root.present()?;
    Ok(())
}

fn main() -> Res {
    let mut report = String::new();
    let xi = 0.9;
    let rs: Vec<f64> = (0..=999).map(|i| 0.999 * i as f64 / 999.0).collect();

    // integer L: same function
    let mut tables = Vec::new();
    writeln!(report, "## Integer L (same function)\n\n| L | max |Δψ_ξ| (rad) | max rel. |Δσ_v²| | build Lee (ms) | build Gierull (ms) |\n|---|---|---|---|---|")?;
    for l in [2u32, 4, 8, 16, 32] {
        let t0 = Instant::now();
        let lee = NoiseTable::build(&Lee::new(l as f64), xi, false);
        let tl = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let g = NoiseTable::build(&Gierull::new(l), xi, false);
        let tg = t0.elapsed().as_secs_f64() * 1e3;
        let dp = rs.iter().map(|&r| (lee.psi_xi(r) - g.psi_xi(r)).abs()).fold(0.0, f64::max);
        let ds = rs.iter().map(|&r| ((lee.sigma_v2(r) - g.sigma_v2(r)) / lee.sigma_v2(r)).abs()).fold(0.0, f64::max);
        writeln!(report, "| {l} | {dp:.1e} | {ds:.1e} | {tl:.1} | {tg:.1} |")?;
        tables.push((l, lee, g));
    }

    // non-integer L: Lee at L + 0.49, Gierull at the nearest integer
    let mut rows = Vec::new();
    writeln!(report, "\n## Non-integer L (Lee at L + 0.49, Gierull at round(L))\n\n| L (Lee / Gierull) | max |Δψ_ξ| (rad) | at |ρ| | max rel. |Δσ_v²| |\n|---|---|---|---|")?;
    for l in [3u32, 5, 8, 16, 32] {
        let lf = l as f64 + 0.49;
        let lee = NoiseTable::build(&Lee::new(lf), xi, false);
        let g = NoiseTable::build(&Gierull::new(l), xi, false);
        let (rmax, dp) = rs.iter().map(|&r| (r, (lee.psi_xi(r) - g.psi_xi(r)).abs())).fold((0.0, 0.0), |m, x| if x.1 > m.1 { x } else { m });
        let ds = rs.iter().map(|&r| ((lee.sigma_v2(r) - g.sigma_v2(r)) / lee.sigma_v2(r)).abs()).fold(0.0, f64::max);
        writeln!(report, "| {lf} / {l} | {dp:.4} | {rmax:.3} | {:.1} % |", 100.0 * ds)?;
        rows.push((lf, l, lee, g));
    }

    // KL vs L
    let mut kl = Vec::new();
    writeln!(report, "\n## KL distance d_KL(Lee L+0.49, Gierull L)\n\n| L | |ρ| = 0.3 | |ρ| = 0.7 | |ρ| = 0.9 |\n|---|---|---|---|")?;
    let ls = [3u32, 5, 10, 20, 50, 100, 170, 300, 500, 1000];
    for rho in [0.3, 0.7, 0.9] {
        kl.push((rho, ls.iter().map(|&l| (l, kl_distance(&Lee::new(l as f64 + 0.49), &Gierull::new(l), rho))).collect::<Vec<_>>()));
    }
    for (i, l) in ls.iter().enumerate() {
        writeln!(report, "| {l} | {:.3e} | {:.3e} | {:.3e} |", kl[0].1[i].1, kl[1].1[i].1, kl[2].1[i].1)?;
    }

    // stability: Gierull's tail noise
    writeln!(report, "\n## Tail accuracy (β < 0): |Gierull − Lee| and the true tail\n\n| |ρ| | L | max |Gierull − Lee| | max true tail (Lee) | min Gierull |\n|---|---|---|---|---|")?;
    for (rho, l) in [(0.7, 16u32), (0.9, 16), (0.95, 32), (0.99, 64), (0.99, 500)] {
        let (lee, g) = (Lee::new(l as f64), Gierull::new(l));
        let tail: Vec<f64> = (0..=2000).map(|i| PI * i as f64 / 2000.0).filter(|&x| x.cos() < 0.0).collect();
        let err = tail.iter().map(|&x| (g.pdf(x, rho) - lee.pdf(x, rho)).abs()).fold(0.0, f64::max);
        let true_max = tail.iter().map(|&x| lee.pdf(x, rho)).fold(0.0, f64::max);
        let gmin = tail.iter().map(|&x| g.pdf(x, rho)).fold(f64::INFINITY, f64::min);
        writeln!(report, "| {rho} | {l} | {err:.1e} | {true_max:.1e} | {gmin:.1e} |")?;
    }

    // CSV of the integer-L tables
    let mut csv = String::from("model,looks,rho,psi_xi,sigma_v2\n");
    for (l, lee, g) in &tables {
        for &r in rs.iter().step_by(10) {
            writeln!(csv, "lee,{l},{r},{},{}", lee.psi_xi(r), lee.sigma_v2(r))?;
            writeln!(csv, "gierull,{l},{r},{},{}", g.psi_xi(r), g.sigma_v2(r))?;
        }
    }
    std::fs::write(out("noise_tables.csv"), csv)?;

    let lee_looks: Vec<(String, Box<dyn PhaseModel>)> = [1.0, 1.5, 3.49, 8.0, 16.0]
        .into_iter().map(|l| (format!("L = {l}"), Box::new(Lee::new(l)) as Box<dyn PhaseModel>)).collect();
    plot_shapes("lee", "Lee et al. (1994) phase pdf (any real L)", &lee_looks, &Lee::new(8.0))?;
    let gierull_looks: Vec<(String, Box<dyn PhaseModel>)> = [2u32, 3, 4, 8, 16]
        .into_iter().map(|l| (format!("L = {l}"), Box::new(Gierull::new(l)) as Box<dyn PhaseModel>)).collect();
    plot_shapes("gierull", "Gierull (2021) phase pdf (integer L >= 2)", &gierull_looks, &Gierull::new(8))?;
    plot_cdf("lee", "Lee et al. (1994) cumulative distribution F(psi)", &lee_looks, &Lee::new(8.0))?;
    plot_cdf("gierull", "Gierull (2021) cumulative distribution F(psi)", &gierull_looks, &Gierull::new(8))?;
    plot_pdfs()?;
    plot_psi_xi(&tables)?;
    plot_noninteger(&rows)?;
    plot_kl(&kl)?;
    println!("{report}");
    Ok(())
}
