//! Transposition table: one entry per slot, older or shallower entries are replaced.
use cozy_chess::{Board, Move, Piece, Square};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    Lower,
    Upper,
}

#[derive(Clone, Copy)]
pub struct Entry {
    key: u64,
    pub mv: u16,
    pub score: i16,
    pub depth: i8,
    pub bound: Bound,
    age: u8,
}

pub struct Table {
    slots: Vec<Option<Entry>>,
    age: u8,
}

pub fn pack(m: Option<Move>) -> u16 {
    m.map_or(0, |m| m.from as u16 | (m.to as u16) << 6 | m.promotion.map_or(0, |p| p as u16) << 12)
}

/// The packed move if it is legal here (a hash collision could give another move).
pub fn unpack(b: &Board, v: u16) -> Option<Move> {
    if v == 0 {
        return None;
    }
    let promo = match v >> 12 {
        0 => None,
        p => Some(Piece::index(p as usize)),
    };
    let m = Move { from: Square::index(v as usize & 63), to: Square::index(v as usize >> 6 & 63), promotion: promo };
    b.is_legal(m).then_some(m)
}

impl Table {
    pub fn new(mb: usize) -> Self {
        let n = (mb.max(1) << 20) / std::mem::size_of::<Option<Entry>>();
        Self { slots: vec![None; n], age: 0 }
    }

    pub fn clear(&mut self) {
        self.slots.fill(None);
    }

    pub fn new_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }

    fn slot(&self, key: u64) -> usize {
        ((key as u128 * self.slots.len() as u128) >> 64) as usize
    }

    pub fn get(&self, key: u64) -> Option<Entry> {
        self.slots[self.slot(key)].filter(|e| e.key == key)
    }

    pub fn put(&mut self, key: u64, mv: u16, score: i32, depth: i32, bound: Bound) {
        let (i, age) = (self.slot(key), self.age);
        let mut mv = mv;
        if let Some(e) = self.slots[i] {
            if e.key == key {
                if mv == 0 {
                    mv = e.mv;
                }
                if e.age == age && bound != Bound::Exact && e.depth as i32 > depth + 2 {
                    return;
                }
            } else if e.age == age && e.depth as i32 > depth + 4 {
                return;
            }
        }
        self.slots[i] = Some(Entry { key, mv, score: score as i16, depth: depth as i8, bound, age });
    }
}
