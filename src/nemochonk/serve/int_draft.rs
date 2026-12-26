//! `nemochonk::serve::int_draft` — Periodic Constant-Stride ASCII Integer Drafter (`ST-SPEC-049`).
//!
//! Zero GPU cost (`< 50 ns` fast-reject when fewer than 2 ASCII digit tokens appear in the last 16
//! tokens); detects period `1..=16` cycles over the last 64 tokens with `>= 3` consecutive cycles
//! sharing fixed non-numeric slots and constant non-zero stride `delta` (`1 <= |delta| <= 10`).
//! 100% lossless across BOTH `T == 0` AND `T > 0` via exact target verification.

use crate::nemochonk::chat::tekken::TekkenTokenizer;

/// Compact token-ID lookup table mapping pure decimal ASCII digit tokens to integer values.
pub struct NcAsciiIntTable {
    vals: Vec<Option<i64>>,
}

impl NcAsciiIntTable {
    /// Build once at server boot from `TekkenTokenizer` (`< 2 ms` for 262K vocab).
    pub fn build(tok: &TekkenTokenizer) -> Self {
        let vocab = tok.vocab_size;
        let mut vals = vec![None; vocab];
        for (id, slot) in vals.iter_mut().enumerate() {
            let tid = id as u32;
            if tok.is_special(tid) {
                continue;
            }
            if let Some(b) = tok.token_bytes(tid) {
                if !b.is_empty() && b.len() <= 8 && b.iter().all(|c| c.is_ascii_digit()) {
                    if b.len() == 1 || b[0] != b'0' {
                        if let Ok(s) = std::str::from_utf8(b) {
                            if let Ok(v) = s.parse::<i64>() {
                                *slot = Some(v);
                            }
                        }
                    }
                }
            }
        }
        Self { vals }
    }

    /// Construct directly from known `(token_id, value)` pairs (for unit tests).
    #[cfg(test)]
    pub(crate) fn from_pairs(vocab: usize, pairs: &[(u32, i64)]) -> Self {
        let mut vals = vec![None; vocab];
        for &(id, v) in pairs {
            if (id as usize) < vocab {
                vals[id as usize] = Some(v);
            }
        }
        Self { vals }
    }

    #[inline]
    pub fn get(&self, id: u32) -> Option<i64> {
        self.vals.get(id as usize).copied().flatten()
    }
}

/// Core periodic integer sequence extrapolated with an explicit token encoder closure.
fn propose_periodic_with_enc<F>(
    ctx: &[u32],
    tbl: &NcAsciiIntTable,
    vocab_size: usize,
    max_w: usize,
    mut enc_digits: F,
) -> Option<Vec<u32>>
where
    F: FnMut(&str) -> Vec<u32>,
{
    if max_w < 2 || ctx.len() < 6 {
        return None;
    }
    let tail16 = &ctx[ctx.len().saturating_sub(16)..];
    let digit_cnt = tail16.iter().filter(|&&id| tbl.get(id).is_some()).count();
    if digit_cnt < 2 {
        return None;
    }
    let win = &ctx[ctx.len().saturating_sub(64)..];
    let n = win.len();

    for p in 1..=16usize {
        if n < 3 * p {
            continue;
        }
        let mut ok = true;
        let mut any_stride = false;
        let mut slot_delta = [0i64; 16];
        for r in 0..p {
            let t0 = win[n - 3 * p + r];
            let t1 = win[n - 2 * p + r];
            let t2 = win[n - p + r];
            if t0 == t1 && t1 == t2 {
                slot_delta[r] = 0;
            } else if let (Some(v0), Some(v1), Some(v2)) = (tbl.get(t0), tbl.get(t1), tbl.get(t2))
            {
                let d1 = v1 - v0;
                let d2 = v2 - v1;
                if d1 == d2 && d1 != 0 && d1.abs() <= 10 {
                    slot_delta[r] = d1;
                    any_stride = true;
                } else {
                    ok = false;
                    break;
                }
            } else {
                ok = false;
                break;
            }
        }
        if !ok || !any_stride {
            continue;
        }

        let mut out = Vec::with_capacity(max_w);
        let mut cur_val = [0i64; 16];
        for r in 0..p {
            if slot_delta[r] != 0 {
                cur_val[r] = tbl.get(win[n - p + r]).unwrap_or(0);
            }
        }
        for step in 0..max_w {
            let r = step % p;
            if slot_delta[r] == 0 {
                let tid = win[n - p + r];
                if (tid as usize) >= vocab_size {
                    break;
                }
                out.push(tid);
            } else {
                cur_val[r] += slot_delta[r];
                if cur_val[r] < 0 {
                    break;
                }
                let txt = cur_val[r].to_string();
                let ids = enc_digits(&txt);
                if ids.len() == 1 && (ids[0] as usize) < vocab_size {
                    out.push(ids[0]);
                } else {
                    break;
                }
            }
        }
        if out.len() >= 3 {
            return Some(out);
        }
    }
    None
}

/// Propose up to `max_w` continuation tokens when `ctx` ends in `>= 3` cycles of a constant-stride
/// numbered pattern (`"item 1\nitem 2\nitem 3\n"`, `"step 10, step 12, step 14, "`, JSON arrays, etc.).
pub fn propose_periodic_int_draft(
    ctx: &[u32],
    tbl: &NcAsciiIntTable,
    tok: &TekkenTokenizer,
    vocab_size: usize,
    max_w: usize,
) -> Option<Vec<u32>> {
    propose_periodic_with_enc(ctx, tbl, vocab_size, max_w, |txt| tok.encode_ordinary(txt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_int_detects_strided_lines_and_fast_rejects_prose() {
        let vocab = 128usize;
        // Token 5 = "\nLine ", digits 10..20 = "0".."10"
        let pairs: Vec<(u32, i64)> = (0..=20i64).map(|v| (10 + v as u32, v)).collect();
        let tbl = NcAsciiIntTable::from_pairs(vocab, &pairs);

        // Prose with <2 digits fast-rejects
        let prose = vec![1, 2, 3, 4, 6, 7, 8, 9];
        assert!(propose_periodic_with_enc(&prose, &tbl, vocab, 8, |_| vec![]).is_none());

        // "\nLine 1\nLine 2\nLine 3" -> "\nLine 4\nLine 5\nLine 6"
        let ctx = vec![5, 11, 5, 12, 5, 13];
        let prop = propose_periodic_with_enc(&ctx, &tbl, vocab, 6, |s| {
            let v: u32 = s.parse().unwrap();
            vec![10 + v]
        })
        .unwrap();
        assert_eq!(prop, vec![5, 14, 5, 15, 5, 16]);
    }

    #[test]
    fn periodic_int_handles_step_two_and_ignores_irregular_deltas() {
        let vocab = 128usize;
        let pairs: Vec<(u32, i64)> = (0..=30i64).map(|v| (20 + v as u32, v)).collect();
        let tbl = NcAsciiIntTable::from_pairs(vocab, &pairs);

        // Irregular delta [2, 5, 9] -> None
        let bad = vec![1, 22, 1, 25, 1, 29];
        assert!(propose_periodic_with_enc(&bad, &tbl, vocab, 6, |_| vec![]).is_none());

        // Constant delta +2: 10, 12, 14 -> 16, 18, 20
        let good = vec![2, 30, 2, 32, 2, 34];
        let prop = propose_periodic_with_enc(&good, &tbl, vocab, 6, |s| {
            let v: u32 = s.parse().unwrap();
            vec![20 + v]
        })
        .unwrap();
        assert_eq!(prop, vec![2, 36, 2, 38, 2, 40]);
    }
}
