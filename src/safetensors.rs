//! Reader for the safetensors format: an 8-byte little-endian header length, a
//! JSON header describing each tensor, then raw tensor bytes. Handles sharded
//! checkpoints through `model.safetensors.index.json`.

use crate::json::Json;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DType {
    F32,
    F16,
    BF16,
}

pub struct TensorView {
    pub dtype: DType,
    pub shape: Vec<usize>,
    file: usize,
    start: usize,
    end: usize,
}

pub struct Checkpoint {
    files: Vec<Vec<u8>>,
    tensors: HashMap<String, TensorView>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Checkpoint, String> {
        let index = dir.join("model.safetensors.index.json");
        let mut names: Vec<String> = if index.exists() {
            let j = Json::parse(&std::fs::read_to_string(&index).map_err(|e| e.to_string())?)?;
            let map = j
                .get("weight_map")
                .and_then(|m| m.as_obj())
                .ok_or("index has no weight_map")?;
            let mut v: Vec<String> = map
                .values()
                .filter_map(|f| f.as_str().map(String::from))
                .collect();
            v.sort();
            v.dedup();
            v
        } else {
            vec!["model.safetensors".to_string()]
        };
        if names.is_empty() {
            names.push("model.safetensors".into());
        }
        let mut ck = Checkpoint {
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        for name in names {
            let bytes = std::fs::read(dir.join(&name)).map_err(|e| format!("{}: {}", name, e))?;
            ck.add_file(bytes)?;
        }
        Ok(ck)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Checkpoint, String> {
        let mut ck = Checkpoint {
            files: Vec::new(),
            tensors: HashMap::new(),
        };
        ck.add_file(bytes)?;
        Ok(ck)
    }

    fn add_file(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        if bytes.len() < 8 {
            return Err("file too small to be safetensors".into());
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        if 8 + n > bytes.len() {
            return Err("header length exceeds file size".into());
        }
        let header = std::str::from_utf8(&bytes[8..8 + n]).map_err(|e| e.to_string())?;
        let j = Json::parse(header)?;
        let base = 8 + n;
        let fid = self.files.len();
        for (name, info) in j.as_obj().ok_or("header is not an object")? {
            if name == "__metadata__" {
                continue;
            }
            let dtype = match info.get("dtype").and_then(|d| d.as_str()) {
                Some("F32") => DType::F32,
                Some("F16") => DType::F16,
                Some("BF16") => DType::BF16,
                other => return Err(format!("{}: unsupported dtype {:?}", name, other)),
            };
            let shape: Vec<usize> = info
                .get("shape")
                .and_then(|s| s.as_arr())
                .ok_or("missing shape")?
                .iter()
                .map(|d| d.as_usize().unwrap())
                .collect();
            let off = info
                .get("data_offsets")
                .and_then(|o| o.as_arr())
                .ok_or("missing data_offsets")?;
            let (s, e) = (
                base + off[0].as_usize().unwrap(),
                base + off[1].as_usize().unwrap(),
            );
            let elem = if dtype == DType::F32 { 4 } else { 2 };
            if e > bytes.len() || e - s != shape.iter().product::<usize>() * elem {
                return Err(format!("{}: data_offsets do not match shape", name));
            }
            self.tensors.insert(
                name.clone(),
                TensorView {
                    dtype,
                    shape,
                    file: fid,
                    start: s,
                    end: e,
                },
            );
        }
        self.files.push(bytes);
        Ok(())
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Load a tensor as f32, converting from f16/bf16 if needed.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {}", name))?;
        let raw = &self.files[t.file][t.start..t.end];
        Ok(match t.dtype {
            DType::F32 => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            DType::BF16 => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            DType::F16 => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
        })
    }
}

pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // subnormal: renormalise
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_conversions() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-8);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0x4049), 3.140625);
    }

    #[test]
    fn parses_handmade_file() {
        let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"__metadata__":{"format":"pt"}}"#;
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend_from_slice(header.as_bytes());
        b.extend_from_slice(&1.5f32.to_le_bytes());
        b.extend_from_slice(&(-2.0f32).to_le_bytes());
        let ck = Checkpoint::from_bytes(b).unwrap();
        assert_eq!(ck.f32("w").unwrap(), vec![1.5, -2.0]);
        assert_eq!(ck.shape("w").unwrap(), &[2]);
    }
}
