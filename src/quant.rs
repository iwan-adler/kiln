//! Weight storage formats and the matrix-vector kernels that dominate inference.
//!
//! * `F32`  – full precision, AVX2/FMA dot products.
//! * `Q8`   – blocks of 32 int8 values sharing one f32 scale (absmax / 127).
//! * `Q4`   – blocks of 32 4-bit values (two per byte) sharing one f32 scale.
//!
//! For the quantized formats the activation vector is quantized to Q8 once per
//! matmul and the inner loop is pure integer math (`maddubs`), which is where
//! most of the speedup over f32 comes from: 4-8x less memory traffic per token.

use crate::pool::Pool;

pub const QK: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantKind {
    F32,
    Q8,
    Q4,
}

impl QuantKind {
    pub fn parse(s: &str) -> Option<QuantKind> {
        match s {
            "f32" => Some(QuantKind::F32),
            "q8" | "q8_0" => Some(QuantKind::Q8),
            "q4" | "q4_0" => Some(QuantKind::Q4),
            _ => None,
        }
    }
}

pub enum Data {
    F32(Vec<f32>),
    Q8 { scales: Vec<f32>, q: Vec<i8> },
    Q4 { scales: Vec<f32>, q: Vec<u8> },
}

/// A row-major [rows x cols] weight matrix (PyTorch `nn.Linear` layout).
pub struct Weight {
    pub rows: usize,
    pub cols: usize,
    pub data: Data,
}

/// The activation vector quantized to Q8 blocks.
pub struct QVec {
    pub scales: Vec<f32>,
    pub q: Vec<i8>,
}

impl Weight {
    pub fn new(rows: usize, cols: usize, w: Vec<f32>, kind: QuantKind) -> Weight {
        assert_eq!(w.len(), rows * cols);
        let kind = if cols % QK != 0 { QuantKind::F32 } else { kind };
        let data = match kind {
            QuantKind::F32 => Data::F32(w),
            QuantKind::Q8 => {
                let (scales, q) = quantize_q8(&w);
                Data::Q8 { scales, q }
            }
            QuantKind::Q4 => {
                let nb = w.len() / QK;
                let mut scales = Vec::with_capacity(nb);
                let mut q = vec![0u8; w.len() / 2];
                for (b, blk) in w.chunks_exact(QK).enumerate() {
                    // symmetric 4-bit: map [-amax, amax] onto [-8, 7]
                    let (mut amax, mut maxv) = (0.0f32, 0.0f32);
                    for &v in blk {
                        if v.abs() > amax {
                            amax = v.abs();
                            maxv = v;
                        }
                    }
                    let d = maxv / -8.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    scales.push(d);
                    for j in 0..QK / 2 {
                        let lo = ((blk[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                        let hi = ((blk[j + QK / 2] * id + 8.5) as i32).clamp(0, 15) as u8;
                        q[b * QK / 2 + j] = lo | (hi << 4);
                    }
                }
                Data::Q4 { scales, q }
            }
        };
        Weight { rows, cols, data }
    }

    pub fn kind(&self) -> QuantKind {
        match self.data {
            Data::F32(_) => QuantKind::F32,
            Data::Q8 { .. } => QuantKind::Q8,
            Data::Q4 { .. } => QuantKind::Q4,
        }
    }

    pub fn bytes(&self) -> usize {
        match &self.data {
            Data::F32(v) => v.len() * 4,
            Data::Q8 { scales, q } => scales.len() * 4 + q.len(),
            Data::Q4 { scales, q } => scales.len() * 4 + q.len(),
        }
    }

    /// Dequantize one row (used for the embedding lookup).
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match &self.data {
            Data::F32(v) => out.copy_from_slice(&v[r * c..(r + 1) * c]),
            Data::Q8 { scales, q } => {
                for b in 0..c / QK {
                    let d = scales[r * c / QK + b];
                    for j in 0..QK {
                        out[b * QK + j] = q[r * c + b * QK + j] as f32 * d;
                    }
                }
            }
            Data::Q4 { scales, q } => {
                for b in 0..c / QK {
                    let d = scales[r * c / QK + b];
                    let base = (r * c + b * QK) / 2;
                    for j in 0..QK / 2 {
                        let byte = q[base + j];
                        out[b * QK + j] = ((byte & 15) as i32 - 8) as f32 * d;
                        out[b * QK + j + QK / 2] = ((byte >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
        }
    }

    /// out[r] = dot(W[r], x) for all rows, in parallel.
    /// Batched version for prompt processing: X is [n x cols], out is [n x rows].
    /// Each weight row is streamed from memory once and reused for all n
    /// activations while it sits in L1, turning a bandwidth-bound loop into a
    /// compute-bound one.
    pub fn matmul(&self, pool: &Pool, x: &[f32], n: usize, out: &mut [f32]) {
        debug_assert_eq!(x.len(), n * self.cols);
        debug_assert_eq!(out.len(), n * self.rows);
        let xqs: Vec<QVec> = if self.kind() != QuantKind::F32 {
            (0..n)
                .map(|b| {
                    let mut q = QVec {
                        scales: vec![],
                        q: vec![],
                    };
                    quantize_into(&x[b * self.cols..(b + 1) * self.cols], &mut q);
                    q
                })
                .collect()
        } else {
            Vec::new()
        };
        let empty = QVec {
            scales: vec![],
            q: vec![],
        };
        let out_ptr = SendPtr(out.as_mut_ptr());
        let rows = self.rows;
        pool.chunks(self.rows, 8, &|s, e| {
            for r in s..e {
                let mut b = 0;
                #[cfg(target_arch = "x86_64")]
                if simd::has_avx2() {
                    while b + 4 <= n {
                        let v = self.dot_row_x4(r, x, b, &xqs);
                        for k in 0..4 {
                            unsafe { *out_ptr.get().add((b + k) * rows + r) = v[k] };
                        }
                        b += 4;
                    }
                }
                while b < n {
                    let xb = &x[b * self.cols..(b + 1) * self.cols];
                    let v = self.dot_row(r, xb, xqs.get(b).unwrap_or(&empty));
                    unsafe { *out_ptr.get().add(b * rows + r) = v };
                    b += 1;
                }
            }
        });
    }

    #[cfg(target_arch = "x86_64")]
    fn dot_row_x4(&self, r: usize, x: &[f32], b: usize, xqs: &[QVec]) -> [f32; 4] {
        let c = self.cols;
        let nb = c / QK;
        unsafe {
            match &self.data {
                Data::F32(v) => {
                    let xs = [0, 1, 2, 3].map(|k| &x[(b + k) * c..(b + k + 1) * c]);
                    simd::dot_f32_x4(&v[r * c..(r + 1) * c], xs)
                }
                Data::Q8 { scales, q } => simd::dot_q8_x4(
                    &scales[r * nb..(r + 1) * nb],
                    &q[r * c..(r + 1) * c],
                    [0, 1, 2, 3].map(|k| xqs[b + k].scales.as_slice()),
                    [0, 1, 2, 3].map(|k| xqs[b + k].q.as_slice()),
                ),
                Data::Q4 { scales, q } => simd::dot_q4_x4(
                    &scales[r * nb..(r + 1) * nb],
                    &q[r * c / 2..(r + 1) * c / 2],
                    [0, 1, 2, 3].map(|k| xqs[b + k].scales.as_slice()),
                    [0, 1, 2, 3].map(|k| xqs[b + k].q.as_slice()),
                ),
            }
        }
    }

    pub fn matvec(&self, pool: &Pool, x: &[f32], xq: &mut QVec, out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.kind() != QuantKind::F32 {
            quantize_into(x, xq);
        }
        let out_ptr = SendPtr(out.as_mut_ptr());
        let xq = &*xq;
        pool.chunks(self.rows, 16, &|s, e| {
            let o = unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(s), e - s) };
            for (k, r) in (s..e).enumerate() {
                o[k] = self.dot_row(r, x, xq);
            }
        });
    }

    #[inline]
    pub fn dot_row(&self, r: usize, x: &[f32], xq: &QVec) -> f32 {
        let c = self.cols;
        match &self.data {
            Data::F32(v) => dot_f32(&v[r * c..(r + 1) * c], x),
            Data::Q8 { scales, q } => {
                let nb = c / QK;
                dot_q8(
                    &scales[r * nb..(r + 1) * nb],
                    &q[r * c..(r + 1) * c],
                    &xq.scales,
                    &xq.q,
                )
            }
            Data::Q4 { scales, q } => {
                let nb = c / QK;
                dot_q4(
                    &scales[r * nb..(r + 1) * nb],
                    &q[r * c / 2..(r + 1) * c / 2],
                    &xq.scales,
                    &xq.q,
                )
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    pub fn get(self) -> *mut T {
        self.0
    }
}

/// Quantize a whole weight matrix, spreading the work over all cores (this is
/// most of the model load time).
pub fn quantize_q8(w: &[f32]) -> (Vec<f32>, Vec<i8>) {
    let nb = w.len() / QK;
    let mut scales = vec![0.0f32; nb];
    let mut q = vec![0i8; nb * QK];
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let per = nb.div_ceil(threads).max(1);
    std::thread::scope(|sc| {
        for ((ws, sc_out), q_out) in w
            .chunks(per * QK)
            .zip(scales.chunks_mut(per))
            .zip(q.chunks_mut(per * QK))
        {
            sc.spawn(move || {
                let mut tmp = QVec {
                    scales: Vec::new(),
                    q: Vec::new(),
                };
                quantize_into(ws, &mut tmp);
                sc_out.copy_from_slice(&tmp.scales);
                q_out.copy_from_slice(&tmp.q);
            });
        }
    });
    (scales, q)
}

pub fn quantize_into(x: &[f32], out: &mut QVec) {
    let nb = x.len() / QK;
    out.scales.resize(nb, 0.0);
    out.q.resize(x.len(), 0);
    for b in 0..nb {
        let blk = &x[b * QK..(b + 1) * QK];
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.scales[b] = d;
        for j in 0..QK {
            out.q[b * QK + j] = (blk[j] * id).round() as i8;
        }
    }
}

// ---------------------------------------------------------------- kernels

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd::has_avx2() {
            return unsafe { simd::dot_f32_avx2(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let n = a.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        for k in 0..8 {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn dot_q8(ws: &[f32], wq: &[i8], xs: &[f32], xq: &[i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd::has_avx2() {
            return unsafe { simd::dot_q8_avx2(ws, wq, xs, xq) };
        }
    }
    dot_q8_scalar(ws, wq, xs, xq)
}

pub fn dot_q8_scalar(ws: &[f32], wq: &[i8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut s = 0.0f32;
    for b in 0..ws.len() {
        let mut acc = 0i32;
        for j in 0..QK {
            acc += wq[b * QK + j] as i32 * xq[b * QK + j] as i32;
        }
        s += acc as f32 * ws[b] * xs[b];
    }
    s
}

#[inline]
fn dot_q4(ws: &[f32], wq: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if simd::has_avx2() {
            return unsafe { simd::dot_q4_avx2(ws, wq, xs, xq) };
        }
    }
    dot_q4_scalar(ws, wq, xs, xq)
}

pub fn dot_q4_scalar(ws: &[f32], wq: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
    let mut s = 0.0f32;
    for b in 0..ws.len() {
        let mut acc = 0i32;
        for j in 0..QK / 2 {
            let byte = wq[b * QK / 2 + j];
            acc += ((byte & 15) as i32 - 8) * xq[b * QK + j] as i32;
            acc += ((byte >> 4) as i32 - 8) * xq[b * QK + j + QK / 2] as i32;
        }
        s += acc as f32 * ws[b] * xs[b];
    }
    s
}

#[cfg(target_arch = "x86_64")]
pub mod simd {
    use super::QK;
    use std::arch::x86_64::*;
    use std::sync::OnceLock;

    pub fn has_avx2() -> bool {
        static F: OnceLock<bool> = OnceLock::new();
        *F.get_or_init(|| {
            std::env::var("KILN_NO_SIMD").is_err()
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma")
        })
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i + 32 <= n {
            for k in 0..4 {
                acc[k] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(pa.add(i + 8 * k)),
                    _mm256_loadu_ps(pb.add(i + 8 * k)),
                    acc[k],
                );
            }
            i += 32;
        }
        while i + 8 <= n {
            acc[0] = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i)),
                _mm256_loadu_ps(pb.add(i)),
                acc[0],
            );
            i += 8;
        }
        let mut s = hsum(_mm256_add_ps(
            _mm256_add_ps(acc[0], acc[1]),
            _mm256_add_ps(acc[2], acc[3]),
        ));
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }

    /// Signed int8 x int8 dot of 32 lanes -> 8 x i32, via the sign trick:
    /// maddubs needs one unsigned operand, so use |x| and w * sign(x).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn mul_sum_i8(w: __m256i, x: __m256i) -> __m256 {
        let ax = _mm256_sign_epi8(x, x);
        let sw = _mm256_sign_epi8(w, x);
        let dot16 = _mm256_maddubs_epi16(ax, sw);
        let dot32 = _mm256_madd_epi16(dot16, _mm256_set1_epi16(1));
        _mm256_cvtepi32_ps(dot32)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_avx2(ws: &[f32], wq: &[i8], xs: &[f32], xq: &[i8]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for b in 0..ws.len() {
            let w = _mm256_loadu_si256(wq.as_ptr().add(b * QK) as *const __m256i);
            let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
            let d = _mm256_set1_ps(ws[b] * xs[b]);
            acc = _mm256_fmadd_ps(d, mul_sum_i8(w, x), acc);
        }
        hsum(acc)
    }

    /// One weight row against four activation vectors: the weight block is
    /// loaded and unpacked once and reused four times.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_x4(ws: &[f32], wq: &[i8], xs: [&[f32]; 4], xq: [&[i8]; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        for b in 0..ws.len() {
            let w = _mm256_loadu_si256(wq.as_ptr().add(b * QK) as *const __m256i);
            for k in 0..4 {
                let x = _mm256_loadu_si256(xq[k].as_ptr().add(b * QK) as *const __m256i);
                acc[k] =
                    _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[k][b]), mul_sum_i8(w, x), acc[k]);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_x4(ws: &[f32], wq: &[u8], xs: [&[f32]; 4], xq: [&[i8]; 4]) -> [f32; 4] {
        let mut acc = [_mm256_setzero_ps(); 4];
        let mask = _mm_set1_epi8(15);
        let eight = _mm256_set1_epi8(8);
        for b in 0..ws.len() {
            let raw = _mm_loadu_si128(wq.as_ptr().add(b * QK / 2) as *const __m128i);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            for k in 0..4 {
                let x = _mm256_loadu_si256(xq[k].as_ptr().add(b * QK) as *const __m256i);
                acc[k] =
                    _mm256_fmadd_ps(_mm256_set1_ps(ws[b] * xs[k][b]), mul_sum_i8(w, x), acc[k]);
            }
        }
        [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])]
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_x4(w: &[f32], x: [&[f32]; 4]) -> [f32; 4] {
        let n = w.len() / 8 * 8;
        let mut acc = [_mm256_setzero_ps(); 4];
        let mut i = 0;
        while i < n {
            let wv = _mm256_loadu_ps(w.as_ptr().add(i));
            for k in 0..4 {
                acc[k] = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x[k].as_ptr().add(i)), acc[k]);
            }
            i += 8;
        }
        let mut r = [hsum(acc[0]), hsum(acc[1]), hsum(acc[2]), hsum(acc[3])];
        for j in n..w.len() {
            for k in 0..4 {
                r[k] += w[j] * x[k][j];
            }
        }
        r
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_avx2(ws: &[f32], wq: &[u8], xs: &[f32], xq: &[i8]) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mask = _mm_set1_epi8(15);
        let eight = _mm256_set1_epi8(8);
        for b in 0..ws.len() {
            let raw = _mm_loadu_si128(wq.as_ptr().add(b * QK / 2) as *const __m128i);
            let lo = _mm_and_si128(raw, mask);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
            let w = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
            let x = _mm256_loadu_si256(xq.as_ptr().add(b * QK) as *const __m256i);
            let d = _mm256_set1_ps(ws[b] * xs[b]);
            acc = _mm256_fmadd_ps(d, mul_sum_i8(w, x), acc);
        }
        hsum(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    #[test]
    fn simd_matches_scalar_and_quant_error_is_small() {
        let mut s = 0x9e3779b97f4a7c15u64;
        let (rows, cols) = (64, 256);
        let w: Vec<f32> = (0..rows * cols).map(|_| rng(&mut s)).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng(&mut s)).collect();
        let exact: Vec<f32> = (0..rows)
            .map(|r| dot_f32_scalar(&w[r * cols..(r + 1) * cols], &x))
            .collect();
        let pool = Pool::new(3);
        for (kind, tol) in [
            (QuantKind::F32, 1e-4),
            (QuantKind::Q8, 0.02),
            (QuantKind::Q4, 0.15),
        ] {
            let m = Weight::new(rows, cols, w.clone(), kind);
            let mut out = vec![0.0; rows];
            let mut xq = QVec {
                scales: vec![],
                q: vec![],
            };
            m.matvec(&pool, &x, &mut xq, &mut out);
            // scalar path for the same quantized data
            for r in 0..rows {
                let scalar = match &m.data {
                    Data::F32(v) => dot_f32_scalar(&v[r * cols..(r + 1) * cols], &x),
                    Data::Q8 { scales, q } => dot_q8_scalar(
                        &scales[r * 8..r * 8 + 8],
                        &q[r * cols..(r + 1) * cols],
                        &xq.scales,
                        &xq.q,
                    ),
                    Data::Q4 { scales, q } => dot_q4_scalar(
                        &scales[r * 8..r * 8 + 8],
                        &q[r * cols / 2..(r + 1) * cols / 2],
                        &xq.scales,
                        &xq.q,
                    ),
                };
                assert!(
                    (scalar - out[r]).abs() < 1e-3,
                    "{:?} simd/scalar mismatch",
                    kind
                );
            }
            let err: f32 = exact
                .iter()
                .zip(&out)
                .map(|(a, b)| (a - b).abs())
                .sum::<f32>()
                / rows as f32;
            let mag: f32 = exact.iter().map(|a| a.abs()).sum::<f32>() / rows as f32;
            assert!(err / mag < tol, "{:?}: relative error {}", kind, err / mag);
        }
    }

    #[test]
    fn dequantized_rows_round_trip() {
        let mut s = 7u64;
        let w: Vec<f32> = (0..4 * 64).map(|_| rng(&mut s)).collect();
        for kind in [QuantKind::Q8, QuantKind::Q4] {
            let m = Weight::new(4, 64, w.clone(), kind);
            let mut row = vec![0.0; 64];
            m.row(2, &mut row);
            let maxerr = row
                .iter()
                .zip(&w[128..192])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(maxerr < if kind == QuantKind::Q8 { 0.01 } else { 0.15 });
        }
    }
}
