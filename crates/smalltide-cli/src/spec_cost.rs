//! Cost model of a draft-verify step for the adaptive draft width.
//!
//! The planner picks the width that maximizes expected tokens per millisecond, so it needs what a
//! verify pass costs at each width. That used to be `base + 2.3 ms * drafts` with the base clamped
//! to 10..30 ms: numbers measured on a 16 GB card where an extra row meant more experts copied
//! in. On a card that holds every expert an extra row costs well under a millisecond, and with
//! several streams in one pass the base is above 30 ms; with the old constants the planner chose
//! narrow steps and a fixed width of 4 beat it (168 against 150 tok/s single-stream on an RTX PRO
//! 6000). The model is now fitted to the passes actually measured: a decayed least-squares line
//! through (drafts, milliseconds).

/// `ms ~ base + per_draft * drafts`, refitted after every verify pass.
pub struct VerifyCost {
    n: f64,
    sx: f64,
    sxx: f64,
    sy: f64,
    sxy: f64,
    base: f64,
    per_draft: f64,
}

impl VerifyCost {
    /// Starts from a prior line (weighted like 8 passes) so the first steps have something to plan with.
    pub fn new(base_ms: f64, per_draft_ms: f64) -> Self {
        let mut c = Self { n: 0.0, sx: 0.0, sxx: 0.0, sy: 0.0, sxy: 0.0, base: base_ms, per_draft: per_draft_ms };
        for x in [1.0f64, 3.0, 5.0, 7.0] {
            let y = base_ms + per_draft_ms * x;
            c.n += 2.0;
            c.sx += 2.0 * x;
            c.sxx += 2.0 * x * x;
            c.sy += 2.0 * y;
            c.sxy += 2.0 * x * y;
        }
        c
    }

    /// A verify pass with `drafts` drafted rows took `ms`.
    pub fn observe(&mut self, drafts: usize, ms: f64) {
        const KEEP: f64 = 0.97;
        let x = drafts as f64;
        self.n = self.n * KEEP + 1.0;
        self.sx = self.sx * KEEP + x;
        self.sxx = self.sxx * KEEP + x * x;
        self.sy = self.sy * KEEP + ms;
        self.sxy = self.sxy * KEEP + x * ms;
        let den = self.n * self.sxx - self.sx * self.sx;
        // Without a spread of widths the slope is not identifiable: keep the last one and refit the base.
        if den > 1e-3 * self.n * self.n {
            self.per_draft = ((self.n * self.sxy - self.sx * self.sy) / den).clamp(0.05, 6.0);
        }
        self.base = ((self.sy - self.per_draft * self.sx) / self.n).max(0.5);
    }

    /// Expected milliseconds of a verify pass with `drafts` drafted rows.
    pub fn ms(&self, drafts: usize) -> f64 {
        self.base + self.per_draft * drafts as f64
    }
}

#[cfg(test)]
mod tests {
    use super::VerifyCost;

    #[test]
    fn learns_a_line_from_mixed_widths() {
        let mut c = VerifyCost::new(16.0, 2.3);
        for i in 0..400usize {
            let d = 1 + i % 7;
            c.observe(d, 11.0 + 0.7 * d as f64);
        }
        assert!((c.ms(0) - 11.0).abs() < 0.3, "base {}", c.ms(0));
        assert!((c.ms(7) - c.ms(0) - 4.9).abs() < 0.4, "slope {}", (c.ms(7) - c.ms(0)) / 7.0);
    }

    #[test]
    fn a_single_width_moves_the_base_only() {
        let mut c = VerifyCost::new(16.0, 2.3);
        for _ in 0..300 {
            c.observe(3, 40.0);
        }
        assert!((c.ms(3) - 40.0).abs() < 1.0, "at the observed width {}", c.ms(3));
        assert!(c.ms(7) > c.ms(3), "more drafts never cost less");
    }
}
