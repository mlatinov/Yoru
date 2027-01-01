//! yoru-tools perft DEPTH [FEN] | check WEIGHTS_DIR
use std::path::Path;
use yoru_core::{chess::{Board, Color}, eval::{Evaluator, M1}, position::perft, weights::Weights};

fn swap(b: &Board) -> Board {
    // mirrored position with colours exchanged, through the FEN
    let fen = b.to_string();
    let f: Vec<&str> = fen.split(' ').collect();
    let flip = |s: &str| -> String {
        s.chars().map(|c| if c.is_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect()
    };
    let rows: Vec<String> = f[0].split('/').rev().map(flip).collect();
    format!("{} {} - - 0 1", rows.join("/"), if f[1] == "w" { "b" } else { "w" }).parse().unwrap()
}

/// The engine must reproduce check.json to 1e-4, and obey colour symmetry.
fn check(dir: &str) -> Result<(), String> {
    let mut e = M1::new(Weights::load(Path::new(dir))?);
    let text = std::fs::read_to_string(Path::new(dir).join("check.json")).map_err(|x| x.to_string())?;
    let j: serde_json::Value = serde_json::from_str(&text).map_err(|x| x.to_string())?;
    let rows = j.as_array().ok_or("check.json is not a list")?;
    let (mut worst, mut sym) = (0f64, 0f64);
    for r in rows {
        let b: Board = r["fen"].as_str().ok_or("no fen")?.parse().map_err(|x| format!("{x:?}"))?;
        e.refresh(&b);
        let eta = e.eta(b.side_to_move());
        worst = worst.max((eta - r["eta"].as_f64().ok_or("no eta")?).abs());
        let s = swap(&b);
        assert_ne!(s.side_to_move() == Color::White, b.side_to_move() == Color::White);
        e.refresh(&s);
        sym = sym.max((eta + e.eta(s.side_to_move())).abs());
    }
    println!("{} positions, largest error {worst:.2e}, largest symmetry error {sym:.2e}", rows.len());
    if rows.len() < 100 || worst > 1e-4 || sym > 1e-9 { Err("check failed".into()) } else { Ok(()) }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = match a.get(1).map(String::as_str) {
        Some("perft") => {
            let b: Board = a.get(3).map_or(Board::default(), |f| f.parse().expect("FEN"));
            println!("{}", perft(&b, a[2].parse().expect("depth")));
            Ok(())
        }
        Some("check") if a.len() > 2 => check(&a[2]),
        _ => Err("usage: yoru-tools perft DEPTH [FEN] | check WEIGHTS_DIR".into()),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
