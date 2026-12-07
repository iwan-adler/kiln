//! Turning logits into the next token: greedy, temperature, top-k, nucleus
//! (top-p) and repetition penalty, with a seeded RNG for reproducible output.

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn next_u64(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    pub fn uniform(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
}

#[derive(Clone, Debug)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_window: usize,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            repeat_window: 64,
        }
    }
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng: Rng,
    idx: Vec<usize>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig, seed: u64) -> Sampler {
        Sampler {
            cfg,
            rng: Rng::new(seed),
            idx: Vec::new(),
        }
    }

    pub fn sample(&mut self, logits: &mut [f32], history: &[u32]) -> u32 {
        let c = &self.cfg;
        if c.repeat_penalty != 1.0 {
            let start = history.len().saturating_sub(c.repeat_window);
            let mut seen = std::collections::HashSet::new();
            for &t in &history[start..] {
                if seen.insert(t) {
                    let l = &mut logits[t as usize];
                    *l = if *l > 0.0 {
                        *l / c.repeat_penalty
                    } else {
                        *l * c.repeat_penalty
                    };
                }
            }
        }
        if c.temperature <= 0.0 {
            return argmax(logits) as u32;
        }
        // candidates sorted by logit, truncated to top-k
        self.idx.clear();
        self.idx.extend(0..logits.len());
        let k = if c.top_k == 0 {
            logits.len()
        } else {
            c.top_k.min(logits.len())
        };
        self.idx
            .select_nth_unstable_by(k - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        self.idx.truncate(k);
        self.idx
            .sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let m = logits[self.idx[0]];
        let mut probs: Vec<f32> = self
            .idx
            .iter()
            .map(|&i| ((logits[i] - m) / c.temperature).exp())
            .collect();
        let total: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= total);
        // nucleus: smallest prefix whose mass reaches top_p
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += p;
            if cum >= c.top_p {
                cut = i + 1;
                break;
            }
        }
        let mass: f32 = probs[..cut].iter().sum();
        let mut r = self.rng.uniform() * mass;
        for i in 0..cut {
            r -= probs[i];
            if r <= 0.0 {
                return self.idx[i] as u32;
            }
        }
        self.idx[cut - 1] as u32
    }
}

pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn greedy_and_nucleus() {
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 1.0,
                ..Default::default()
            },
            1,
        );
        assert_eq!(s.sample(&mut [0.1, 3.0, 2.0], &[]), 1);
        // with a tiny top_p only the best token survives
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_p: 0.01,
                repeat_penalty: 1.0,
                ..Default::default()
            },
            2,
        );
        for _ in 0..50 {
            assert_eq!(s.sample(&mut [0.0, 5.0, 4.9], &[]), 1);
        }
        // repetition penalty can flip the choice
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 0.0,
                repeat_penalty: 2.0,
                ..Default::default()
            },
            3,
        );
        assert_eq!(s.sample(&mut [0.0, 5.0, 4.0], &[1]), 2);
    }
    #[test]
    fn sampling_follows_distribution() {
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                repeat_penalty: 1.0,
                repeat_window: 0,
            },
            42,
        );
        let logits = [0.0f32, (3.0f32).ln()]; // p = 0.25 / 0.75
        let n = 20000;
        let ones = (0..n)
            .filter(|_| s.sample(&mut logits.clone(), &[]) == 1)
            .count();
        let frac = ones as f32 / n as f32;
        assert!((frac - 0.75).abs() < 0.02, "{}", frac);
    }
}
