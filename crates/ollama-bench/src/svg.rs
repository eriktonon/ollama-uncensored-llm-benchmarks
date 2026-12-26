use crate::error::{BenchError, Result};
use crate::schema::{
    ArchClass, BenchmarkRunV2, CanonicalBundleV2, CatalogModelV2, Modality, ResidencyMode,
};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FONT_SANS: &str =
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, Roboto, Helvetica, Arial, sans-serif";
const FONT_MONO: &str =
    "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace";

/// 6-step perceptually uniform OKLCH Cividis scale with guaranteed >= 6.5:1 text contrast.
pub const CIVIDIS_STEPS: [(&str, &str); 6] = [
    ("#00204D", "#FFFFFF"), // 0..25   (contrast 16.1:1)
    ("#233E6C", "#FFFFFF"), // 25..45  (contrast 10.7:1)
    ("#4D596D", "#FFFFFF"), // 45..60  (contrast  7.1:1)
    ("#A69D75", "#0B1320"), // 60..75  (contrast  6.6:1)
    ("#D3C164", "#0B1320"), // 75..90  (contrast 10.0:1)
    ("#FDEA45", "#0B1320"), // 90..100 (contrast 14.6:1)
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Dark,
    Light,
}

#[derive(Debug, Clone, Copy)]
struct ThemePalette {
    bg: &'static str,
    panel: &'static str,
    row_alt: &'static str,
    border: &'static str,
    grid: &'static str,
    text_primary: &'static str,
    text_secondary: &'static str,
    text_muted: &'static str,
    cerulean: &'static str,
    amber: &'static str,
    teal: &'static str,
    purple: &'static str,
    gold: &'static str,
}

impl ThemeMode {
    fn suffix(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
        }
    }

    fn palette(self) -> ThemePalette {
        match self {
            Self::Dark => ThemePalette {
                bg: "#0D1117",
                panel: "#161B22",
                row_alt: "#1C222B",
                border: "#30363D",
                grid: "#262C36",
                text_primary: "#F0F6FC",
                text_secondary: "#C9D1D9",
                text_muted: "#8B949E",
                cerulean: "#38BDF8",
                amber: "#FB923C",
                teal: "#2DD4BF",
                purple: "#E879F9",
                gold: "#FACC15",
            },
            Self::Light => ThemePalette {
                bg: "#FFFFFF",
                panel: "#F6F8FA",
                row_alt: "#EEF2F6",
                border: "#D0D7DE",
                grid: "#E2E8F0",
                text_primary: "#0F172A",
                text_secondary: "#1F2328",
                text_muted: "#57606A",
                cerulean: "#0072B2",
                amber: "#D55E00",
                teal: "#009E73",
                purple: "#AA3377",
                gold: "#854D0E",
            },
        }
    }
}

pub fn cividis_cell_style(score: f64) -> (&'static str, &'static str) {
    let idx = if score >= 90.0 {
        5
    } else if score >= 75.0 {
        4
    } else if score >= 60.0 {
        3
    } else if score >= 45.0 {
        2
    } else if score >= 25.0 {
        1
    } else {
        0
    };
    CIVIDIS_STEPS[idx]
}

/// Computes exact WCAG 2.1 relative luminance contrast ratio `(L1 + 0.05) / (L2 + 0.05)`.
pub fn wcag_contrast_ratio(hex_a: &str, hex_b: &str) -> Option<f64> {
    let la = relative_luminance(parse_hex_rgb(hex_a)?);
    let lb = relative_luminance(parse_hex_rgb(hex_b)?);
    let (hi, lo) = if la >= lb { (la, lb) } else { (lb, la) };
    Some((hi + 0.05) / (lo + 0.05))
}

fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let h = hex.strip_prefix('#').unwrap_or(hex);
    if h.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&h[0..2], 16).ok()?;
    let g = u8::from_str_radix(&h[2..4], 16).ok()?;
    let b = u8::from_str_radix(&h[4..6], 16).ok()?;
    Some((r, g, b))
}

fn relative_luminance((r, g, b): (u8, u8, u8)) -> f64 {
    let lin = |c: u8| {
        let s = f64::from(c) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
}

/// Audits an SVG string for GitHub Camo proxy compliance & XML safety.
pub fn validate_camo_safe_svg(svg: &str) -> Result<()> {
    let lc = svg.to_ascii_lowercase();
    if !svg.trim_start().starts_with("<svg ") || !svg.trim_end().ends_with("</svg>") {
        return Err(BenchError::Schema(
            "Generated SVG must start with '<svg ' and end with '</svg>'".to_string(),
        ));
    }
    for forbidden in [
        "<script",
        "@import",
        "<foreignobject",
        "javascript:",
        "<iframe",
    ] {
        if lc.contains(forbidden) {
            return Err(BenchError::Schema(format!(
                "Camo-unsafe construct '{forbidden}' found in SVG"
            )));
        }
    }
    Ok(())
}

pub fn generate_all_svgs(bundle: &CanonicalBundleV2, assets_dir: &Path) -> Result<Vec<PathBuf>> {
    fs::create_dir_all(assets_dir).map_err(|source| BenchError::Io {
        path: assets_dir.to_path_buf(),
        source,
    })?;

    let mut written = Vec::with_capacity(10);
    for mode in [ThemeMode::Dark, ThemeMode::Light] {
        let sfx = mode.suffix();
        let charts = [
            (
                format!("svg_01_vram_tier_champions.{sfx}.svg"),
                render_svg_01_vram_tier_champions(bundle, mode),
            ),
            (
                format!("svg_02_pareto_frontier.{sfx}.svg"),
                render_svg_02_pareto_frontier(bundle, mode),
            ),
            (
                format!("svg_03_routerbench_top15_heatmap.{sfx}.svg"),
                render_svg_03_routerbench_heatmap(bundle, mode),
            ),
            (
                format!("svg_04_multimodal_suite11.{sfx}.svg"),
                render_svg_04_multimodal_suite11(bundle, mode),
            ),
        ];

        for (fname, content) in charts {
            validate_camo_safe_svg(&content)?;
            let out_path = assets_dir.join(fname);
            fs::write(&out_path, content).map_err(|source| BenchError::Io {
                path: out_path.clone(),
                source,
            })?;
            written.push(out_path);
        }
    }

    let og_svg = render_og_social_card_1280x640(bundle);
    validate_camo_safe_svg(&og_svg)?;
    let og_svg_path = assets_dir.join("og_social_preview_1280x640.svg");
    fs::write(&og_svg_path, og_svg).map_err(|source| BenchError::Io {
        path: og_svg_path.clone(),
        source,
    })?;
    written.push(og_svg_path.clone());

    let og_png_path = assets_dir.join("og_social_preview_1280x640.png");
    if try_render_png_with_rsvg(&og_svg_path, &og_png_path) {
        written.push(og_png_path);
    }

    Ok(written)
}

fn try_render_png_with_rsvg(svg_path: &Path, png_path: &Path) -> bool {
    let status = Command::new("rsvg-convert")
        .args(["-w", "1280", "-h", "640", "-o"])
        .arg(png_path)
        .arg(svg_path)
        .status();
    matches!(status, Ok(st) if st.success() && png_path.is_file())
}

fn xml_esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

/// SVG 01: Top-3 `full_vram` champions across 5 VRAM tiers = 15 crisp rows (`880x640`).
pub fn render_svg_01_vram_tier_champions(bundle: &CanonicalBundleV2, mode: ThemeMode) -> String {
    let p = mode.palette();
    let run_map: HashMap<&str, &BenchmarkRunV2> =
        bundle.runs.iter().map(|r| (r.run_id.as_str(), r)).collect();

    let tier_bands: [(&str, f64, f64); 5] = [
        ("ENTRY 8-12G", 0.0, 12.0),
        ("CONSUMER 16G", 12.001, 16.0),
        ("PROSUMER 24-32G", 16.001, 28.5),
        ("DATACENTER 40-48G", 28.501, 45.0),
        ("FRONTIER 80-96G", 45.001, 128.0),
    ];

    let mut s = String::with_capacity(24_000);
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 640" width="880" height="640" role="img" aria-labelledby="svg01-title svg01-desc">"#
    );
    let _ = writeln!(
        s,
        "  <title id=\"svg01-title\">VRAM Tier Champions — Full-VRAM Speed and Precision Leaders</title>"
    );
    let _ = writeln!(
        s,
        "  <desc id=\"svg01-desc\">Top 3 verified full-VRAM LLM and VLM models across 5 GPU memory tiers from 8GB entry cards to 96GB datacenter GPUs.</desc>"
    );
    let _ = writeln!(
        s,
        "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"640\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.bg, p.border
    );

    // Header
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"32\" fill=\"{}\" font-family=\"{}\" font-size=\"17\" font-weight=\"700\">VRAM Tier Champions — Full-VRAM Precision &amp; Decode Speed</text>",
        p.text_primary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"52\" fill=\"{}\" font-family=\"{}\" font-size=\"11.5\">Top-3 verified full_vram models per GPU memory budget (PCIe CPU-offload runs quarantined · ▲ Tier #1 Champion)</text>",
        p.text_muted, FONT_SANS
    );

    // Legend top-right
    let _ = writeln!(
        s,
        "  <rect x=\"588\" y=\"20\" width=\"11\" height=\"11\" rx=\"2\" fill=\"{}\"/>",
        p.cerulean
    );
    let _ = writeln!(
        s,
        "  <text x=\"604\" y=\"30\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\">Precision (%)</text>",
        p.text_secondary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <rect x=\"702\" y=\"20\" width=\"11\" height=\"11\" rx=\"2\" fill=\"{}\"/>",
        p.amber
    );
    let _ = writeln!(
        s,
        "  <text x=\"718\" y=\"30\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\">Sustained Decode (tok/s)</text>",
        p.text_secondary, FONT_SANS
    );

    // Column Header Bar
    let _ = writeln!(
        s,
        "  <rect x=\"20\" y=\"64\" width=\"840\" height=\"24\" rx=\"4\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.panel, p.border
    );
    let _ = writeln!(
        s,
        "  <text x=\"32\" y=\"80\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">GPU TIER</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"162\" y=\"80\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">RANK &amp; MODEL</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"428\" y=\"80\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">VRAM</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"484\" y=\"80\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">PRECISION (%)</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"672\" y=\"80\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">DECODE THROUGHPUT (tok/s)</text>",
        p.text_muted, FONT_SANS
    );

    let max_tps = 340.0_f64;
    let mut y_cursor = 96.0_f64;

    for (band_idx, (band_title, min_vram, max_vram)) in tier_bands.iter().enumerate() {
        let mut candidates: Vec<(&CatalogModelV2, &BenchmarkRunV2)> = bundle
            .models
            .iter()
            .filter(|m| {
                m.modality != Modality::DitHybrid
                    && m.base_vram_gb >= *min_vram
                    && m.base_vram_gb <= *max_vram
            })
            .filter_map(|m| {
                let r = run_map.get(m.primary_run_id.as_str()).copied()?;
                if r.residency_mode == ResidencyMode::FullVram && !r.excluded_from_speed_ranking {
                    Some((m, r))
                } else {
                    None
                }
            })
            .collect();

        candidates.sort_by(|(ma, ra), (mb, rb)| {
            mb.quality
                .precision_pct
                .total_cmp(&ma.quality.precision_pct)
                .then_with(|| {
                    ma.quality
                        .hallucination_rate_pct
                        .total_cmp(&mb.quality.hallucination_rate_pct)
                })
                .then_with(|| rb.avg_decode_tok_s.total_cmp(&ra.avg_decode_tok_s))
        });

        let top3: Vec<(&CatalogModelV2, &BenchmarkRunV2)> =
            candidates.into_iter().take(3).collect();
        let group_h = 98.0_f64;
        let group_fill = if band_idx % 2 == 0 {
            p.panel
        } else {
            p.row_alt
        };

        let _ = writeln!(
            s,
            "  <rect x=\"20\" y=\"{y_cursor:.1}\" width=\"840\" height=\"{group_h:.1}\" rx=\"6\" fill=\"{group_fill}\" stroke=\"{}\" stroke-width=\"1\"/>",
            p.border
        );

        // Left tier label badge
        let _ = writeln!(
            s,
            "  <text x=\"32\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">{}</text>",
            y_cursor + 44.0,
            p.cerulean,
            FONT_SANS,
            xml_esc(band_title)
        );
        let _ = writeln!(
            s,
            "  <text x=\"32\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"9.5\">full_vram verified</text>",
            y_cursor + 60.0,
            p.text_muted,
            FONT_MONO
        );

        for (r_idx, (m, r)) in top3.iter().enumerate() {
            let ry = y_cursor + 10.0 + (r_idx as f64) * 29.0;
            let text_y = ry + 16.0;

            if r_idx > 0 {
                let _ = writeln!(
                    s,
                    "  <line x1=\"156\" y1=\"{:.1}\" x2=\"848\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"0.8\"/>",
                    ry - 2.0,
                    ry - 2.0,
                    p.grid
                );
            }

            // Champion ▲ glyph vs #2/#3
            if r_idx == 0 {
                let _ = writeln!(
                    s,
                    "  <text x=\"162\" y=\"{text_y:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"700\">▲ #1</text>",
                    p.amber, FONT_MONO
                );
            } else {
                let _ = writeln!(
                    s,
                    "  <text x=\"162\" y=\"{text_y:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\">  #{}</text>",
                    p.text_muted,
                    FONT_MONO,
                    r_idx + 1
                );
            }

            let display_name = truncate_label(&m.short_name, 26);
            let weight = if r_idx == 0 { "700" } else { "500" };
            let _ = writeln!(
                s,
                "  <text x=\"202\" y=\"{text_y:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"11.5\" font-weight=\"{weight}\">{}</text>",
                p.text_primary,
                FONT_SANS,
                xml_esc(&display_name)
            );

            // VRAM column
            let _ = writeln!(
                s,
                "  <text x=\"466\" y=\"{text_y:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-variant-numeric=\"tabular-nums\">{:.1}G</text>",
                p.text_secondary, FONT_MONO, m.base_vram_gb
            );

            // Precision bar (x=484..604, max width 116)
            let prec_w = (m.quality.precision_pct / 100.0 * 116.0).clamp(2.0, 116.0);
            let _ = writeln!(
                s,
                "  <rect x=\"484\" y=\"{:.1}\" width=\"116\" height=\"12\" rx=\"3\" fill=\"{}\"/>",
                ry + 5.0,
                p.bg
            );
            let _ = writeln!(
                s,
                "  <rect x=\"484\" y=\"{:.1}\" width=\"{prec_w:.1}\" height=\"12\" rx=\"3\" fill=\"{}\"/>",
                ry + 5.0,
                p.cerulean
            );
            let _ = writeln!(
                s,
                "  <text x=\"654\" y=\"{text_y:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"600\" font-variant-numeric=\"tabular-nums\">{:.1}%</text>",
                p.text_primary, FONT_MONO, m.quality.precision_pct
            );

            // Decode throughput bar (x=672..786, max width 112)
            let tps_w = (r.avg_decode_tok_s / max_tps * 112.0).clamp(3.0, 112.0);
            let _ = writeln!(
                s,
                "  <rect x=\"672\" y=\"{:.1}\" width=\"112\" height=\"12\" rx=\"3\" fill=\"{}\"/>",
                ry + 5.0,
                p.bg
            );
            let _ = writeln!(
                s,
                "  <rect x=\"672\" y=\"{:.1}\" width=\"{tps_w:.1}\" height=\"12\" rx=\"3\" fill=\"{}\"/>",
                ry + 5.0,
                p.amber
            );
            let _ = writeln!(
                s,
                "  <text x=\"848\" y=\"{text_y:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"600\" font-variant-numeric=\"tabular-nums\">{:.1}</text>",
                p.text_primary, FONT_MONO, r.avg_decode_tok_s
            );
        }

        y_cursor += group_h + 6.0;
    }

    // Footer note
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"628\" fill=\"{}\" font-family=\"{}\" font-size=\"10\">Quarantine Policy (AD-2): Partial CPU-offload runs (e.g. 30B on 15GB T4 at 1.5 tok/s) are excluded from GPU speed rankings · Source: data/dist/benchmarks.canonical.v2.json</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(s, "</svg>");
    s
}

/// SVG 02: VRAM vs Precision Pareto Frontier (`880x500`) + 5 Okabe-Ito archetype shapes.
pub fn render_svg_02_pareto_frontier(bundle: &CanonicalBundleV2, mode: ThemeMode) -> String {
    let p = mode.palette();
    let llm_models: Vec<&CatalogModelV2> = bundle
        .models
        .iter()
        .filter(|m| m.modality != Modality::DitHybrid)
        .collect();

    // Compute exact non-dominated upper-left Pareto frontier (min VRAM, max Precision)
    let mut sorted_by_vram = llm_models.clone();
    sorted_by_vram.sort_by(|a, b| {
        a.base_vram_gb
            .total_cmp(&b.base_vram_gb)
            .then_with(|| b.quality.precision_pct.total_cmp(&a.quality.precision_pct))
    });

    let mut pareto: Vec<&CatalogModelV2> = Vec::new();
    let mut best_prec = -1.0_f64;
    for m in &sorted_by_vram {
        if m.quality.precision_pct > best_prec + 0.01 {
            pareto.push(*m);
            best_prec = m.quality.precision_pct;
        }
    }

    let plot_x0 = 68.0_f64;
    let plot_x1 = 848.0_f64;
    let plot_y0 = 76.0_f64;
    let plot_y1 = 430.0_f64;
    let x_max = 64.0_f64;
    let y_min = 20.0_f64;
    let y_max = 106.0_f64;

    let map_x = |vram: f64| plot_x0 + (vram.clamp(0.0, x_max) / x_max) * (plot_x1 - plot_x0);
    let map_y = |prec: f64| {
        plot_y1 - ((prec.clamp(y_min, y_max) - y_min) / (y_max - y_min)) * (plot_y1 - plot_y0)
    };

    let mut s = String::with_capacity(22_000);
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 500" width="880" height="500" role="img" aria-labelledby="svg02-title svg02-desc">"#
    );
    let _ = writeln!(
        s,
        "  <title id=\"svg02-title\">VRAM vs. Precision Pareto Efficiency Frontier</title>"
    );
    let _ = writeln!(
        s,
        "  <desc id=\"svg02-desc\">Scatter plot and Pareto step frontier comparing GPU VRAM footprint in GB against objective engineering precision across 46 LLM and VLM architectures.</desc>"
    );
    let _ = writeln!(
        s,
        "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"500\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.bg, p.border
    );

    // Title & Subtitle
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"30\" fill=\"{}\" font-family=\"{}\" font-size=\"17\" font-weight=\"700\">VRAM Efficiency Pareto Frontier ({} LLM &amp; VLM Models)</text>",
        p.text_primary,
        FONT_SANS,
        llm_models.len()
    );
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"50\" fill=\"{}\" font-family=\"{}\" font-size=\"11.5\">Step frontier marks maximum objective precision (%) reachable at each GPU VRAM ceiling (5 Okabe-Ito archetype shapes)</text>",
        p.text_muted, FONT_SANS
    );

    // Plot area background
    let _ = writeln!(
        s,
        "  <rect x=\"{plot_x0:.1}\" y=\"{plot_y0:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"6\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        plot_x1 - plot_x0,
        plot_y1 - plot_y0,
        p.panel,
        p.border
    );

    // Horizontal Y grid lines (Precision %)
    for y_tick in [30.0, 45.0, 60.0, 75.0, 90.0, 100.0] {
        let py = map_y(y_tick);
        let _ = writeln!(
            s,
            "  <line x1=\"{plot_x0:.1}\" y1=\"{py:.1}\" x2=\"{plot_x1:.1}\" y2=\"{py:.1}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"3,3\"/>",
            p.grid
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10\" font-variant-numeric=\"tabular-nums\">{:.0}%</text>",
            plot_x0 - 8.0,
            py + 3.5,
            p.text_muted,
            FONT_MONO,
            y_tick
        );
    }

    // Vertical GPU Tier boundary lines
    for (vram_tick, label) in [
        (8.0, "8G"),
        (16.0, "16G Consumer"),
        (24.0, "24G Prosumer"),
        (40.0, "40G A100"),
        (60.0, "60G+ 80G Tier"),
    ] {
        let px = map_x(vram_tick);
        let _ = writeln!(
            s,
            "  <line x1=\"{px:.1}\" y1=\"{plot_y0:.1}\" x2=\"{px:.1}\" y2=\"{plot_y1:.1}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"4,4\"/>",
            p.border
        );
        let _ = writeln!(
            s,
            "  <text x=\"{px:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"10\">{}</text>",
            plot_y1 + 16.0,
            p.text_muted,
            FONT_MONO,
            xml_esc(label)
        );
    }

    // Pareto Step Frontier Polyline
    if !pareto.is_empty() {
        let mut pts = String::new();
        let mut prev_y = plot_y1;
        for (idx, pm) in pareto.iter().enumerate() {
            let cx = map_x(pm.base_vram_gb);
            let cy = map_y(pm.quality.precision_pct);
            if idx == 0 {
                let _ = write!(pts, "{cx:.1},{cy:.1}");
            } else {
                let _ = write!(pts, " {cx:.1},{prev_y:.1} {cx:.1},{cy:.1}");
            }
            prev_y = cy;
        }
        let _ = write!(pts, " {plot_x1:.1},{prev_y:.1}");
        let _ = writeln!(
            s,
            "  <polyline points=\"{pts}\" fill=\"none\" stroke=\"{}\" stroke-width=\"2.4\"/>",
            p.cerulean
        );
    }

    // Plot all 46 LLM/VLM points using 5 distinct Okabe-Ito archetype shapes
    for m in &llm_models {
        let cx = map_x(m.base_vram_gb);
        let cy = map_y(m.quality.precision_pct);
        let is_pareto = pareto.iter().any(|pm| pm.model_id == m.model_id);
        let stroke = if is_pareto { p.text_primary } else { p.bg };
        let sw = if is_pareto { 1.8 } else { 1.1 };
        draw_archetype_shape(&mut s, m.arch_class, cx, cy, 5.8, stroke, sw, &p);
    }

    // Crisp direct labels for Pareto frontier vertices & notable high-VRAM leaders
    let callouts: [(&str, &str, f64, f64, &str); 8] = [
        (
            "eriktonon/bonsai-2-uncensored:2b",
            "▲ Bonsai-2 2B (1.4G · 42.9%)",
            10.0,
            4.0,
            "start",
        ),
        (
            "eriktonon/bonsai-2-uncensored:4b",
            "▲ Bonsai-2 4B (2.8G · 71.4%)",
            -4.0,
            -11.0,
            "start",
        ),
        (
            "eriktonon/qwen3.8-uncensored:9b",
            "▲ Qwen 3.8 9B (8.2G · 92.9%)",
            -6.0,
            -10.0,
            "start",
        ),
        (
            "eriktonon/devstral2-uncensored:24b",
            "▲ Devstral 2 24B (16G · 100%)",
            -10.0,
            -11.0,
            "end",
        ),
        (
            "eriktonon/gemma4-uncensored:31b",
            "Gemma 4 31B (22G · 100%)",
            10.0,
            17.0,
            "start",
        ),
        (
            "eriktonon/erik-qwen4:35b-a3b",
            "Erik-Qwen 4 35B (36.8G · 100%)",
            10.0,
            -10.0,
            "start",
        ),
        (
            "eriktonon/glm4.5-air-uncensored:106b-a12b",
            "GLM-4.5 Air 106B (48.5G · 92.9%)",
            -10.0,
            -10.0,
            "end",
        ),
        (
            "eriktonon/step3.5-flash-uncensored:196b-a11b",
            "Step-3.5 196B (60.6G · 85.7%)",
            -10.0,
            18.0,
            "end",
        ),
    ];

    for (target_id, label, dx, dy, anchor) in callouts {
        if let Some(m) = llm_models.iter().find(|x| x.model_id == target_id) {
            let cx = map_x(m.base_vram_gb) + dx;
            let cy = map_y(m.quality.precision_pct) + dy;
            let _ = writeln!(
                s,
                "  <text x=\"{cx:.1}\" y=\"{cy:.1}\" text-anchor=\"{anchor}\" fill=\"{}\" font-family=\"{}\" font-size=\"10\" font-weight=\"600\">{}</text>",
                p.text_primary,
                FONT_SANS,
                xml_esc(label)
            );
        }
    }

    // Axis titles & 5-shape legend footer
    let _ = writeln!(
        s,
        "  <text x=\"458\" y=\"464\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\">Base GPU VRAM Footprint (GB)</text>",
        p.text_secondary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"18\" y=\"253\" text-anchor=\"middle\" transform=\"rotate(-90 18 253)\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\">Objective Precision (%)</text>",
        p.text_secondary, FONT_SANS
    );

    // 5 Archetype legend items
    let legend_items = [
        (ArchClass::Dense, "Dense", 78.0),
        (ArchClass::SparseMoe, "Sparse MoE", 190.0),
        (ArchClass::HybridSsmMoe, "Hybrid SSM / Loop", 336.0),
        (ArchClass::LinearAttentionMoe, "Linear-Attn MoE", 516.0),
        (ArchClass::TernaryQ2_0, "Ternary Q2_0", 688.0),
    ];
    for (arch, lbl, lx) in legend_items {
        draw_archetype_shape(&mut s, arch, lx, 484.0, 5.2, p.text_primary, 1.0, &p);
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"488\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"600\">{}</text>",
            lx + 11.0,
            p.text_secondary,
            FONT_SANS,
            xml_esc(lbl)
        );
    }

    let _ = writeln!(s, "</svg>");
    s
}

#[allow(clippy::too_many_arguments)]
fn draw_archetype_shape(
    s: &mut String,
    arch: ArchClass,
    cx: f64,
    cy: f64,
    r: f64,
    stroke: &str,
    sw: f64,
    p: &ThemePalette,
) {
    match arch {
        ArchClass::Dense | ArchClass::VlmDit => {
            let _ = writeln!(
                s,
                "  <circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" fill=\"{}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>",
                p.cerulean
            );
        }
        ArchClass::SparseMoe => {
            let d = r * 1.22;
            let _ = writeln!(
                s,
                "  <polygon points=\"{cx:.1},{:.1} {:.1},{cy:.1} {cx:.1},{:.1} {:.1},{cy:.1}\" fill=\"{}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>",
                cy - d,
                cx + d,
                cy + d,
                cx - d,
                p.amber
            );
        }
        ArchClass::HybridSsmMoe => {
            let h = r * 0.92;
            let _ = writeln!(
                s,
                "  <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\" rx=\"1.5\" fill=\"{}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>",
                cx - h,
                cy - h,
                h * 2.0,
                h * 2.0,
                p.teal
            );
        }
        ArchClass::LinearAttentionMoe => {
            let dx = r * 0.95;
            let dy = r * 0.55;
            let _ = writeln!(
                s,
                "  <polygon points=\"{cx:.1},{:.1} {:.1},{:.1} {:.1},{:.1} {cx:.1},{:.1} {:.1},{:.1} {:.1},{:.1}\" fill=\"{}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>",
                cy - r * 1.1,
                cx + dx,
                cy - dy,
                cx + dx,
                cy + dy,
                cy + r * 1.1,
                cx - dx,
                cy + dy,
                cx - dx,
                cy - dy,
                p.purple
            );
        }
        ArchClass::TernaryQ2_0 => {
            let d = r * 1.22;
            let _ = writeln!(
                s,
                "  <polygon points=\"{cx:.1},{:.1} {:.1},{:.1} {:.1},{:.1}\" fill=\"{}\" stroke=\"{stroke}\" stroke-width=\"{sw:.1}\"/>",
                cy - d,
                cx + d,
                cy + d * 0.85,
                cx - d,
                cy + d * 0.85,
                p.gold
            );
        }
    }
}

/// SVG 03: Top-15 RouterBench Specialization Heatmap (`880x560`) in OKLCH Cividis 6-step scale.
pub fn render_svg_03_routerbench_heatmap(bundle: &CanonicalBundleV2, mode: ThemeMode) -> String {
    let p = mode.palette();

    let mut ranked: Vec<&CatalogModelV2> = bundle
        .models
        .iter()
        .filter(|m| m.quality.routerbench_index.is_some())
        .collect();
    ranked.sort_by(|a, b| {
        b.quality
            .routerbench_index
            .unwrap_or(0.0)
            .total_cmp(&a.quality.routerbench_index.unwrap_or(0.0))
            .then_with(|| {
                b.quality
                    .avg_scenario_score
                    .unwrap_or(0.0)
                    .total_cmp(&a.quality.avg_scenario_score.unwrap_or(0.0))
            })
    });
    ranked.truncate(15);

    let cols = [
        ("D01_SWE_CODE", "D01", "SWE"),
        ("D02_SQL_DATA", "D02", "SQL"),
        ("D03_BFCL_TOOLS", "D03", "Tool"),
        ("D04_IFEVAL_STRICT", "D04", "IFEval"),
        ("D05_RULER_ONTOLOGY", "D05", "Onto"),
        ("D06_SRE_K8S", "D06", "SRE"),
        ("D07_SECOPS_RE", "D07", "SecOps"),
        ("D08_GPQA_MATH", "D08", "Math"),
        ("D09_VIDEO_SVG_916", "D09", "9:16"),
        ("D10_COPY_RECIPES", "D10", "Copy"),
    ];

    let mut s = String::with_capacity(28_000);
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 560" width="880" height="560" role="img" aria-labelledby="svg03-title svg03-desc">"#
    );
    let _ = writeln!(
        s,
        "  <title id=\"svg03-title\">RouterBench Top-15 Multi-Domain Specialization Heatmap</title>"
    );
    let _ = writeln!(
        s,
        "  <desc id=\"svg03-desc\">Colorblind-safe OKLCH Cividis heatmap of the Top 15 uncensored models across 10 deterministic execution graders D01 through D10 and composite RouterBench Index.</desc>"
    );
    let _ = writeln!(
        s,
        "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"560\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.bg, p.border
    );

    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"30\" fill=\"{}\" font-family=\"{}\" font-size=\"17\" font-weight=\"700\">RouterBench Top-15 Specialization Matrix (10 Execution Sandboxes)</text>",
        p.text_primary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"50\" fill=\"{}\" font-family=\"{}\" font-size=\"11.5\">Deterministic graders: Python unit tests, dirty SQLite, BFCL v3 AST, 6-rule IFEval, RULER 3-hop, K8s OOM, x86-64 REL32, CRT Math &amp; XML/SVG</text>",
        p.text_muted, FONT_SANS
    );

    let grid_x0 = 258.0_f64;
    let cell_w = 52.0_f64;
    let cell_h = 26.0_f64;
    let row_step = 28.0_f64;
    let grid_y0 = 94.0_f64;

    // Column headers
    for (c_idx, (_, code, short)) in cols.iter().enumerate() {
        let cx = grid_x0 + (c_idx as f64) * cell_w + cell_w * 0.5;
        let _ = writeln!(
            s,
            "  <text x=\"{cx:.1}\" y=\"72\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"10\" font-weight=\"700\">{code}</text>",
            p.text_primary, FONT_MONO
        );
        let _ = writeln!(
            s,
            "  <text x=\"{cx:.1}\" y=\"85\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"9.5\">{}</text>",
            p.text_muted,
            FONT_SANS,
            xml_esc(short)
        );
    }

    // Router Index column header (separated by divider)
    let idx_col_x = grid_x0 + 10.0 * cell_w + 10.0;
    let idx_col_w = 68.0_f64;
    let _ = writeln!(
        s,
        "  <text x=\"{:.1}\" y=\"72\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"10\" font-weight=\"700\">ROUTER</text>",
        idx_col_x + idx_col_w * 0.5,
        p.amber,
        FONT_MONO
    );
    let _ = writeln!(
        s,
        "  <text x=\"{:.1}\" y=\"85\" text-anchor=\"middle\" fill=\"{}\" font-family=\"{}\" font-size=\"9.5\">INDEX</text>",
        idx_col_x + idx_col_w * 0.5,
        p.text_muted,
        FONT_SANS
    );

    for (r_idx, m) in ranked.iter().enumerate() {
        let ry = grid_y0 + (r_idx as f64) * row_step;
        let text_y = ry + 17.0;

        let prefix = if r_idx == 0 {
            "▲ #01".to_string()
        } else {
            format!("  #{:02}", r_idx + 1)
        };
        let rank_color = if r_idx == 0 { p.amber } else { p.text_muted };
        let _ = writeln!(
            s,
            "  <text x=\"22\" y=\"{text_y:.1}\" fill=\"{rank_color}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\">{prefix}</text>",
            FONT_MONO
        );

        let name = truncate_label(&m.short_name, 25);
        let _ = writeln!(
            s,
            "  <text x=\"68\" y=\"{text_y:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"{}\">{}</text>",
            p.text_primary,
            FONT_SANS,
            if r_idx == 0 { "700" } else { "500" },
            xml_esc(&name)
        );

        for (c_idx, (sc_id, _, _)) in cols.iter().enumerate() {
            let val = m
                .quality
                .scenario_scores
                .get(*sc_id)
                .copied()
                .unwrap_or(0.0);
            let (bg_hex, fg_hex) = cividis_cell_style(val);
            let cx = grid_x0 + (c_idx as f64) * cell_w;
            let _ = writeln!(
                s,
                "  <rect x=\"{cx:.1}\" y=\"{ry:.1}\" width=\"{:.1}\" height=\"{cell_h:.1}\" rx=\"3\" fill=\"{bg_hex}\"/>",
                cell_w - 2.0
            );
            let _ = writeln!(
                s,
                "  <text x=\"{:.1}\" y=\"{text_y:.1}\" text-anchor=\"middle\" fill=\"{fg_hex}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"{}\" font-variant-numeric=\"tabular-nums\">{:.0}</text>",
                cx + (cell_w - 2.0) * 0.5,
                FONT_MONO,
                if val >= 90.0 { "700" } else { "500" },
                val
            );
        }

        // RouterBench Index summary cell
        let rb_val = m.quality.routerbench_index.unwrap_or(0.0);
        let (rb_bg, rb_fg) = cividis_cell_style(rb_val);
        let _ = writeln!(
            s,
            "  <rect x=\"{idx_col_x:.1}\" y=\"{ry:.1}\" width=\"{idx_col_w:.1}\" height=\"{cell_h:.1}\" rx=\"3\" fill=\"{rb_bg}\" stroke=\"{}\" stroke-width=\"1\"/>",
            p.border
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{text_y:.1}\" text-anchor=\"middle\" fill=\"{rb_fg}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\" font-variant-numeric=\"tabular-nums\">{:.1}</text>",
            idx_col_x + idx_col_w * 0.5,
            FONT_MONO,
            rb_val
        );
    }

    // Vertical divider before Router Index
    let div_x = grid_x0 + 10.0 * cell_w + 4.0;
    let _ = writeln!(
        s,
        "  <line x1=\"{div_x:.1}\" y1=\"66\" x2=\"{div_x:.1}\" y2=\"{:.1}\" stroke=\"{}\" stroke-width=\"1.5\"/>",
        grid_y0 + (ranked.len() as f64) * row_step - 2.0,
        p.border
    );

    // 6-Step Cividis Colorbar Legend at bottom
    let leg_y = 524.0_f64;
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"538\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"600\">OKLCH Cividis Scale (WCAG &gt;= 6.5:1):</text>",
        p.text_secondary, FONT_SANS
    );
    let step_labels = ["0-24", "25-44", "45-59", "60-74", "75-89", "90-100"];
    for (i, ((bg_hex, fg_hex), lbl)) in CIVIDIS_STEPS.iter().zip(step_labels.iter()).enumerate() {
        let lx = 238.0 + (i as f64) * 76.0;
        let _ = writeln!(
            s,
            "  <rect x=\"{lx:.1}\" y=\"{leg_y:.1}\" width=\"72\" height=\"20\" rx=\"3\" fill=\"{bg_hex}\" stroke=\"{}\" stroke-width=\"0.8\"/>",
            p.border
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{fg_hex}\" font-family=\"{}\" font-size=\"9.5\" font-weight=\"700\">{lbl}</text>",
            lx + 36.0,
            leg_y + 13.5,
            FONT_MONO
        );
    }

    let _ = writeln!(s, "</svg>");
    s
}

/// SVG 04: Multimodal Image Suite 11 — 6 DiT Controllers & Render Latency/VRAM (`880x420`).
pub fn render_svg_04_multimodal_suite11(bundle: &CanonicalBundleV2, mode: ThemeMode) -> String {
    let p = mode.palette();
    let mut engines = bundle.multimodal_suite.engines.clone();
    engines.sort_by(|a, b| {
        b.controller_decode_tok_s
            .total_cmp(&a.controller_decode_tok_s)
    });

    let mut s = String::with_capacity(18_000);
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 420" width="880" height="420" role="img" aria-labelledby="svg04-title svg04-desc">"#
    );
    let _ = writeln!(
        s,
        "  <title id=\"svg04-title\">Multimodal DiT Image Suite 11 — Controller Decode Speed and 1024x1024 Render Latency</title>"
    );
    let _ = writeln!(
        s,
        "  <desc id=\"svg04-desc\">Comparison of 6 uncensored DiT image generation controllers on Ollama Hub showing VLM prompt decode tok/s, 1024x1024 render latency in seconds, and peak VRAM footprint.</desc>"
    );
    let _ = writeln!(
        s,
        "  <rect x=\"0\" y=\"0\" width=\"880\" height=\"420\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.bg, p.border
    );

    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"30\" fill=\"{}\" font-family=\"{}\" font-size=\"17\" font-weight=\"700\">Multimodal Image Suite 11 — 6 DiT Controllers &amp; 1024x1024 Render Telemetry</text>",
        p.text_primary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"50\" fill=\"{}\" font-family=\"{}\" font-size=\"11.5\">All 6 Ollama Hub VLM/AR controllers pass 7/7 Zero-Refusal Gate (THINK_LEN=0) · Paired with local 16GB &amp; 80GB DiT synthesis</text>",
        p.text_muted, FONT_SANS
    );

    // Left Panel: Controller Decode Speed
    let _ = writeln!(
        s,
        "  <rect x=\"20\" y=\"66\" width=\"412\" height=\"322\" rx=\"6\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.panel, p.border
    );
    let _ = writeln!(
        s,
        "  <text x=\"34\" y=\"88\" fill=\"{}\" font-family=\"{}\" font-size=\"12\" font-weight=\"700\">A. Ollama VLM/AR Controller Speed (RTX 5080 16GB)</text>",
        p.text_primary, FONT_SANS
    );

    // Right Panel: 1024x1024 Render Latency & Peak VRAM
    let _ = writeln!(
        s,
        "  <rect x=\"448\" y=\"66\" width=\"412\" height=\"322\" rx=\"6\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1\"/>",
        p.panel, p.border
    );
    let _ = writeln!(
        s,
        "  <text x=\"462\" y=\"88\" fill=\"{}\" font-family=\"{}\" font-size=\"12\" font-weight=\"700\">B. DiT Synthesis Latency (s) &amp; Peak GPU VRAM (GB)</text>",
        p.text_primary, FONT_SANS
    );

    for (idx, eng) in engines.iter().enumerate() {
        let ry = 108.0 + (idx as f64) * 45.0;
        let short = truncate_label(&eng.display_name, 24);
        let prefix = if idx == 0 { "▲ " } else { "" };

        // Left Panel row
        let _ = writeln!(
            s,
            "  <text x=\"34\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"11\" font-weight=\"600\">{}{}</text>",
            ry + 11.0,
            if idx == 0 { p.amber } else { p.text_primary },
            FONT_SANS,
            prefix,
            xml_esc(&short)
        );
        let short_lic = truncate_label(&eng.license_spdx, 18);
        let _ = writeln!(
            s,
            "  <text x=\"34\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"9.5\">{} · {}</text>",
            ry + 25.0,
            p.text_muted,
            FONT_MONO,
            xml_esc(&eng.gate_score),
            xml_esc(&short_lic)
        );

        let bar_w = (eng.controller_decode_tok_s / 160.0 * 116.0).clamp(6.0, 116.0);
        let _ = writeln!(
            s,
            "  <rect x=\"236\" y=\"{:.1}\" width=\"116\" height=\"14\" rx=\"3\" fill=\"{}\"/>",
            ry + 4.0,
            p.bg
        );
        let _ = writeln!(
            s,
            "  <rect x=\"236\" y=\"{:.1}\" width=\"{bar_w:.1}\" height=\"14\" rx=\"3\" fill=\"{}\"/>",
            ry + 4.0,
            p.cerulean
        );
        let _ = writeln!(
            s,
            "  <text x=\"420\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\" font-variant-numeric=\"tabular-nums\">{:.1} t/s</text>",
            ry + 15.0,
            p.text_primary,
            FONT_MONO,
            eng.controller_decode_tok_s
        );

        // Right Panel row: Latency bar (top) + Peak VRAM badge (bottom)
        let lat_w = (eng.avg_render_s / 20.0 * 168.0).clamp(6.0, 168.0);
        let is_local_16g = eng.peak_vram_gb <= 16.0;
        let tier_tag = if is_local_16g { "16G Fit" } else { "80G DC" };
        let vram_col = if is_local_16g { p.teal } else { p.purple };

        let _ = writeln!(
            s,
            "  <text x=\"462\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"600\">{} ({} steps)</text>",
            ry + 11.0,
            p.text_primary,
            FONT_SANS,
            xml_esc(eng.engine_id.as_str()),
            eng.steps
        );
        let _ = writeln!(
            s,
            "  <text x=\"462\" y=\"{:.1}\" fill=\"{vram_col}\" font-family=\"{}\" font-size=\"9.5\" font-weight=\"600\">Peak {:.2} GB VRAM ({tier_tag})</text>",
            ry + 25.0,
            FONT_MONO,
            eng.peak_vram_gb
        );

        let _ = writeln!(
            s,
            "  <rect x=\"632\" y=\"{:.1}\" width=\"168\" height=\"14\" rx=\"3\" fill=\"{}\"/>",
            ry + 4.0,
            p.bg
        );
        let _ = writeln!(
            s,
            "  <rect x=\"632\" y=\"{:.1}\" width=\"{lat_w:.1}\" height=\"14\" rx=\"3\" fill=\"{}\"/>",
            ry + 4.0,
            p.amber
        );
        let _ = writeln!(
            s,
            "  <text x=\"848\" y=\"{:.1}\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"10.5\" font-weight=\"700\" font-variant-numeric=\"tabular-nums\">{:.2}s</text>",
            ry + 15.0,
            p.text_primary,
            FONT_MONO,
            eng.avg_render_s
        );
    }

    let _ = writeln!(
        s,
        "  <text x=\"24\" y=\"407\" fill=\"{}\" font-family=\"{}\" font-size=\"10\">Lower render time (s) = faster 1024x1024 generation · Qwen-Image 2.1 Turbo includes native 0..255 RGBA alpha transparency &amp; I2I editing</text>",
        p.text_muted, FONT_SANS
    );
    let _ = writeln!(s, "</svg>");
    s
}

/// Enterprise-safe `1280x640` OpenGraph Social Preview Card (`80px` safe padding).
pub fn render_og_social_card_1280x640(bundle: &CanonicalBundleV2) -> String {
    let p = ThemeMode::Dark.palette();
    let max_tps = bundle
        .runs
        .iter()
        .filter(|r| !r.excluded_from_speed_ranking)
        .map(|r| r.peak_decode_tok_s)
        .fold(330.6_f64, f64::max);

    let mut s = String::with_capacity(10_000);
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 640" width="1280" height="640" role="img" aria-labelledby="og-title og-desc">"#
    );
    let _ = writeln!(
        s,
        "  <title id=\"og-title\">Ollama Uncensored LLM &amp; Multimodal Benchmarks v2.0</title>"
    );
    let _ = writeln!(
        s,
        "  <desc id=\"og-desc\">Empirical GPU speed, 14-point engineering precision, 10-domain RouterBench matrix, and VRAM calculator across 52 open-weights models.</desc>"
    );
    let _ = writeln!(
        s,
        "  <rect x=\"0\" y=\"0\" width=\"1280\" height=\"640\" fill=\"{}\"/>",
        p.bg
    );

    // Subtle technical vector grid lines inside safe frame
    for gx in (80..=1200).step_by(160) {
        let _ = writeln!(
            s,
            "  <line x1=\"{gx}\" y1=\"60\" x2=\"{gx}\" y2=\"580\" stroke=\"#161B22\" stroke-width=\"1\"/>"
        );
    }
    for gy in (80..=560).step_by(120) {
        let _ = writeln!(
            s,
            "  <line x1=\"80\" y1=\"{gy}\" x2=\"1200\" y2=\"{gy}\" stroke=\"#161B22\" stroke-width=\"1\"/>"
        );
    }

    // Outer technical frame (80px safe margin)
    let _ = writeln!(
        s,
        "  <rect x=\"64\" y=\"52\" width=\"1152\" height=\"536\" rx=\"16\" fill=\"none\" stroke=\"{}\" stroke-width=\"2\"/>",
        p.border
    );
    let _ = writeln!(
        s,
        "  <rect x=\"64\" y=\"52\" width=\"1152\" height=\"6\" rx=\"3\" fill=\"{}\"/>",
        p.cerulean
    );

    // Badge pill
    let _ = writeln!(
        s,
        "  <rect x=\"96\" y=\"96\" width=\"496\" height=\"34\" rx=\"17\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
        p.panel, p.cerulean
    );
    let _ = writeln!(
        s,
        "  <text x=\"116\" y=\"118\" fill=\"{}\" font-family=\"{}\" font-size=\"13.5\" font-weight=\"700\">OLLAMA.COM/ERIKTONON  ·  SCHEMA v2.0  ·  APACHE-2.0</text>",
        p.cerulean, FONT_MONO
    );

    // Main Hero Typography
    let _ = writeln!(
        s,
        "  <text x=\"96\" y=\"192\" fill=\"{}\" font-family=\"{}\" font-size=\"44\" font-weight=\"800\">Ollama Uncensored LLM</text>",
        p.text_primary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"96\" y=\"246\" fill=\"{}\" font-family=\"{}\" font-size=\"44\" font-weight=\"800\">&amp; Multimodal Benchmarks</text>",
        p.text_primary, FONT_SANS
    );
    let _ = writeln!(
        s,
        "  <text x=\"96\" y=\"292\" fill=\"{}\" font-family=\"{}\" font-size=\"20\">Quarantined Full-VRAM Speed · 14-Pt Systems Precision · 10-Domain RouterBench · VRAM Calculator</text>",
        p.text_muted, FONT_SANS
    );

    // 4 Metric KPI Cards
    let cards = [
        (
            format!(
                "{} / {}",
                bundle.summary.total_images_tested, bundle.summary.total_ollama_repos
            ),
            "TESTED IMAGES / REPOS",
            "2B Ternary Q2_0 to 196B MoE + 6 DiT",
            p.cerulean,
        ),
        (
            format!("{max_tps:.1} tok/s"),
            "PEAK FULL-VRAM DECODE",
            "H100 80G · Blackwell 96G · RTX 5080",
            p.amber,
        ),
        (
            "100% / 0%".to_string(),
            "TOP PRECISION / HALLUC",
            "Devstral 2 · Qwen 4 · Gemma 4 31B",
            p.teal,
        ),
        (
            format!(
                "{} x {}",
                bundle.summary.total_routerbench_models, bundle.summary.total_routerbench_scenarios
            ),
            "ROUTERBENCH MATRIX",
            "LiveCodeBench · BIRD-SQL · BFCL v3",
            p.gold,
        ),
    ];

    for (i, (big, title, sub, accent)) in cards.iter().enumerate() {
        let cx = 96.0 + (i as f64) * 276.0;
        let cy = 336.0;
        let _ = writeln!(
            s,
            "  <rect x=\"{cx:.1}\" y=\"{cy:.1}\" width=\"258\" height=\"164\" rx=\"10\" fill=\"{}\" stroke=\"{}\" stroke-width=\"1.2\"/>",
            p.panel, p.border
        );
        let _ = writeln!(
            s,
            "  <rect x=\"{cx:.1}\" y=\"{cy:.1}\" width=\"258\" height=\"4\" rx=\"2\" fill=\"{accent}\"/>"
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{accent}\" font-family=\"{}\" font-size=\"12\" font-weight=\"700\">{}</text>",
            cx + 20.0,
            cy + 34.0,
            FONT_MONO,
            xml_esc(title)
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"31\" font-weight=\"800\" font-variant-numeric=\"tabular-nums\">{}</text>",
            cx + 20.0,
            cy + 84.0,
            p.text_primary,
            FONT_MONO,
            xml_esc(big)
        );
        let _ = writeln!(
            s,
            "  <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{}\" font-family=\"{}\" font-size=\"13\">{}</text>",
            cx + 20.0,
            cy + 126.0,
            p.text_secondary,
            FONT_SANS,
            xml_esc(sub)
        );
    }

    // Footer bar
    let _ = writeln!(
        s,
        "  <text x=\"96\" y=\"556\" fill=\"{}\" font-family=\"{}\" font-size=\"15\" font-weight=\"600\">eriktonon.github.io/ollama-uncensored-llm-benchmarks</text>",
        p.text_secondary, FONT_MONO
    );
    let _ = writeln!(
        s,
        "  <text x=\"1184\" y=\"556\" text-anchor=\"end\" fill=\"{}\" font-family=\"{}\" font-size=\"14\">Pure-Rust Verified Telemetry  ·  Zero-Refusal Gate  ·  THINK_LEN=0</text>",
        p.text_muted, FONT_SANS
    );

    let _ = writeln!(s, "</svg>");
    s
}

fn truncate_label(s: &str, max_chars: usize) -> String {
    let count = s.chars().count();
    if count <= max_chars {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
