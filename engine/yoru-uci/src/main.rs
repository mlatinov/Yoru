//! The UCI program. `yoru` speaks UCI; `yoru eval "<FEN>"` prints the evaluation;
//! `yoru bench [depth]` prints nodes and speed.
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::{atomic::{AtomicBool, Ordering}, mpsc, Arc};
use std::time::Duration;
use yoru_core::chess::{util, Board, Color};
use yoru_core::eval::{Evaluator, M1};
use yoru_core::position::Position;
use yoru_core::search::{Features, Info, Limits, Searcher, MATE, MATE_BOUND};
use yoru_core::weights::Weights;

fn embedded() -> Weights {
    Weights::from_parts(
        include_str!("../../weights/default/model.json"),
        include_bytes!("../../weights/default/beta_mg.npy"),
        include_bytes!("../../weights/default/beta_eg.npy"),
    ).expect("embedded weights")
}

/// A directory, "classical", or "" for the embedded weights.
fn weights(dir: &str) -> Result<Weights, String> {
    match dir {
        "" | "<empty>" => Ok(embedded()),
        "classical" => Ok(Weights::classical()),
        d => Weights::load(Path::new(d)),
    }
}

enum Cmd {
    Go(Position, Limits, bool),
    Hash(usize),
    Weights(Weights),
    Features(Features),
    NewGame,
    Ready,
}

fn say(s: &str) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{s}");
    let _ = o.flush();
}

fn score_text(s: i32) -> String {
    if s.abs() > MATE_BOUND {
        let plies = MATE - s.abs();
        format!("mate {}", if s > 0 { (plies + 1) / 2 } else { -(plies / 2) })
    } else {
        format!("cp {s}")
    }
}

fn info_text(root: &Board, i: &Info) -> String {
    let (mut b, mut pv) = (root.clone(), String::new());
    for &m in &i.pv {
        pv += &format!(" {}", util::display_uci_move(&b, m));
        b.play_unchecked(m);
    }
    let ms = i.time.as_millis();
    format!("info depth {} score {} nodes {} nps {} time {ms} pv{pv}", i.depth, score_text(i.score), i.nodes,
        (i.nodes as f64 / i.time.as_secs_f64().max(1e-6)) as u64)
}

fn worker(rx: mpsc::Receiver<Cmd>, stop: Arc<AtomicBool>) {
    let mut s = Searcher::new(M1::new(embedded()), 64);
    s.stop = stop.clone();
    for c in rx {
        match c {
            Cmd::Go(pos, limits, wait) => {
                let root = pos.board().clone();
                let best = s.search(&pos, limits, |i| say(&info_text(&root, i)));
                // `go infinite` may not answer before `stop`
                while wait && !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                match best {
                    Some(m) => say(&format!("bestmove {}", util::display_uci_move(&root, m))),
                    None => say("bestmove 0000"),
                }
            }
            Cmd::Hash(mb) => s.set_hash(mb),
            Cmd::Weights(w) => s.eval = M1::new(w),
            Cmd::Features(f) => s.features = f,
            Cmd::NewGame => s.new_game(),
            Cmd::Ready => say("readyok"),
        }
    }
}

fn parse_position(words: &[&str]) -> Result<Position, String> {
    let at = words.iter().position(|&w| w == "moves").unwrap_or(words.len());
    let board = match words.first() {
        Some(&"startpos") => Board::default(),
        Some(&"fen") => Board::from_fen(&words[1..at].join(" "), false).map_err(|e| e.to_string())?,
        _ => return Err("position needs startpos or fen".into()),
    };
    let mut p = Position::new(board);
    for w in words.iter().skip(at + 1) {
        let m = util::parse_uci_move(p.board(), w).map_err(|e| e.to_string())?;
        if !p.board().is_legal(m) {
            return Err(format!("illegal move {w}"));
        }
        p.make(m);
    }
    Ok(p)
}

fn parse_go(words: &[&str], stm: Color, overhead: u64) -> (Limits, bool) {
    let num = |k: &str| {
        words.iter().position(|&w| w == k).and_then(|i| words.get(i + 1)).and_then(|v| v.parse::<i64>().ok())
    };
    let ms = |v: i64| Duration::from_millis(v.max(0) as u64);
    let (t, i) = if stm == Color::White { ("wtime", "winc") } else { ("btime", "binc") };
    let mut l = match (num("movetime"), num(t)) {
        (Some(m), _) => {
            let d = ms((m - overhead as i64).max(1));
            Limits { soft: Some(d), hard: Some(d), ..Default::default() }
        }
        (None, Some(left)) => Limits::clock(ms(left), ms(num(i).unwrap_or(0)),
            num("movestogo").map(|m| m.max(1) as u32), ms(overhead as i64)),
        _ => Limits::default(),
    };
    l.depth = num("depth").map(|d| d.max(1) as i32);
    l.nodes = num("nodes").map(|n| n.max(1) as u64);
    let bounded = l.depth.is_some() || l.nodes.is_some() || l.soft.is_some();
    (l, words.contains(&"infinite") || !bounded)
}

fn uci() {
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel();
    let st = stop.clone();
    let handle = std::thread::Builder::new().stack_size(64 << 20).spawn(move || worker(rx, st)).unwrap();
    let mut pos = Position::new(Board::default());
    let mut features = Features::default();
    let mut overhead = 30u64;
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let w: Vec<&str> = line.split_whitespace().collect();
        let Some((&cmd, rest)) = w.split_first() else { continue };
        match cmd {
            "uci" => {
                say(&format!("id name Yoru {}\nid author Metodi Latinov", env!("CARGO_PKG_VERSION")));
                say("option name Hash type spin default 64 min 1 max 4096");
                say("option name Threads type spin default 1 min 1 max 1");
                say("option name Move Overhead type spin default 30 min 0 max 5000");
                say("option name WeightsDir type string default <empty>");
                for f in ["NullMove", "LMR", "Aspiration"] {
                    say(&format!("option name {f} type check default true"));
                }
                say("uciok");
            }
            "isready" => tx.send(Cmd::Ready).unwrap(),
            "ucinewgame" => tx.send(Cmd::NewGame).unwrap(),
            "position" => match parse_position(rest) {
                Ok(p) => pos = p,
                Err(e) => say(&format!("info string {e}")),
            },
            "go" => {
                let (l, wait) = parse_go(rest, pos.board().side_to_move(), overhead);
                stop.store(false, Ordering::Relaxed);
                tx.send(Cmd::Go(pos.clone(), l, wait)).unwrap();
            }
            "stop" => stop.store(true, Ordering::Relaxed),
            "setoption" => {
                let text = rest.join(" ");
                let text = text.strip_prefix("name ").unwrap_or(&text);
                let (name, value) = text.split_once(" value ").unwrap_or((text, ""));
                let on = value.eq_ignore_ascii_case("true");
                match name.to_lowercase().as_str() {
                    "hash" => if let Ok(v) = value.parse::<usize>() {
                        tx.send(Cmd::Hash(v.clamp(1, 4096))).unwrap()
                    },
                    "move overhead" => overhead = value.parse().unwrap_or(overhead),
                    "weightsdir" => match weights(value) {
                        Ok(w) => tx.send(Cmd::Weights(w)).unwrap(),
                        Err(e) => {
                            // playing on with other weights would spoil a match unnoticed
                            eprintln!("WeightsDir: {e}");
                            std::process::exit(2);
                        }
                    },
                    "nullmove" => features.null_move = on,
                    "lmr" => features.lmr = on,
                    "aspiration" => features.aspiration = on,
                    "threads" => {}
                    _ => say(&format!("info string unknown option {name}")),
                }
                tx.send(Cmd::Features(features)).unwrap();
            }
            "quit" => break,
            _ => {}
        }
    }
    stop.store(true, Ordering::Relaxed);
    drop(tx);
    let _ = handle.join();
}

fn print_eval(fen: &str, dir: &str) -> Result<(), String> {
    let board = Board::from_fen(fen, false).map_err(|e| e.to_string())?;
    let mut e = M1::new(weights(dir)?);
    e.refresh(&board);
    let eta = e.eta(board.side_to_move());
    let [w, d, l] = e.wdl(eta);
    println!("weights         {}", e.w.name);
    println!("score (logits)  {eta:+.6}   White's view");
    println!("pawns           {:+.2}", eta / e.w.kappa_mg as f64);
    println!("expected score  {:.3}", w + d / 2.0);
    println!("win/draw/loss   {w:.3} / {d:.3} / {l:.3}");
    Ok(())
}

fn bench(depth: i32) {
    let mut s = Searcher::new(M1::new(embedded()), 64);
    let (mut nodes, mut time) = (0, 0.0);
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "2r3k1/pp3ppp/4p3/3pP3/3P4/1R3N2/PP3PPP/6K1 b - - 0 25",
    ] {
        s.new_game();
        let t = std::time::Instant::now();
        s.search(&Position::new(fen.parse().unwrap()), Limits { depth: Some(depth), ..Default::default() }, |_| {});
        nodes += s.nodes();
        time += t.elapsed().as_secs_f64();
    }
    println!("{nodes} nodes {:.0} nps {time:.2} s", nodes as f64 / time);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("eval") if args.len() > 2 => {
            if let Err(e) = print_eval(&args[2], args.get(3).map_or("", |s| s)) {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        Some("bench") => bench(args.get(2).and_then(|d| d.parse().ok()).unwrap_or(9)),
        _ => uci(),
    }
}
