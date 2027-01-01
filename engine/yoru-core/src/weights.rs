//! Weights directory: model.json plus little-endian float32 .npy arrays.
use std::{fs, path::Path};

#[derive(Clone, Debug)]
pub struct Weights {
    pub name: String,
    pub beta_mg: Vec<f32>,
    pub beta_eg: Vec<f32>,
    pub tempo: f32,
    /// Half width of the draw zone, in logits.
    pub c: f32,
    /// Centipawns = 100 eta / kappa_mg.
    pub kappa_mg: f32,
}

/// (shape, data) of a C-ordered '<f4' array.
pub fn parse_npy(bytes: &[u8]) -> Result<(Vec<usize>, Vec<f32>), String> {
    if bytes.len() < 12 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an npy file".into());
    }
    let (start, len) = if bytes[6] == 1 {
        (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize)
    } else {
        (12, u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize)
    };
    let head = std::str::from_utf8(bytes.get(start..start + len).ok_or("short header")?).map_err(|e| e.to_string())?;
    if !head.contains("'<f4'") || head.contains("'fortran_order': True") {
        return Err(format!("need C-ordered <f4, got {head}"));
    }
    let shape = head.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).ok_or("no shape")?;
    let shape: Vec<usize> = shape.split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let data: Vec<f32> =
        bytes[start + len..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    if data.len() != shape.iter().product::<usize>() {
        return Err("size does not match shape".into());
    }
    Ok((shape, data))
}

impl Weights {
    /// Classical values until a fit exists: 100, 300, 320, 500, 900 and no square bonuses.
    pub fn classical() -> Self {
        let mut beta = vec![0.0; 384];
        for (k, v) in [1.0, 3.0, 3.2, 5.0, 9.0].iter().enumerate() {
            beta[64 * k..64 * (k + 1)].fill(0.7 * *v as f32);
        }
        Self { name: "classical".into(), beta_mg: beta.clone(), beta_eg: beta, tempo: 0.0, c: 0.5, kappa_mg: 0.7 }
    }

    pub fn from_parts(json: &str, mg: &[u8], eg: &[u8]) -> Result<Self, String> {
        let j: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
        let num = |k: &str| j[k].as_f64().map(|x| x as f32).ok_or(format!("model.json: no number {k}"));
        let name = j["model"].as_str().ok_or("model.json: no model")?.to_string();
        if name != "M1" {
            return Err(format!("model {name} is not supported yet"));
        }
        let beta = |b: &[u8]| match parse_npy(b)? {
            (s, d) if s == [384] => Ok(d),
            (s, _) => Err(format!("beta has shape {s:?}")),
        };
        Ok(Self { name, beta_mg: beta(mg)?, beta_eg: beta(eg)?, tempo: num("tempo")?, c: num("c")?, kappa_mg: num("kappa_mg")? })
    }

    pub fn load(dir: &Path) -> Result<Self, String> {
        let read = |f: &str| fs::read(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let json = String::from_utf8(read("model.json")?).map_err(|e| e.to_string())?;
        Self::from_parts(&json, &read("beta_mg.npy")?, &read("beta_eg.npy")?)
    }
}
