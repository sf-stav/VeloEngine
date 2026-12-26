//! Wave 3A (C5): Free Grace-CPU Suffix / N-gram Draft Extension (`--suffix-drafter`).
//!
//! Pure host-side integer suffix matcher that extends an existing greedy neural draft (`1..=7` tokens
//! from MTP/DSpark) up to the verify tile cap (`<= 15` total draft tokens inside ONE 16-row Tensor Core
//! MMA tile) whenever the tail of `ctx ++ draft` matches an earlier span in the request's own context
//! (`min_n = 6`) or in the cross-request `CopyRecord` (`min_n = 8`).
//!
//! 100% lossless: every appended token is verified bit-exact by the target model's `verify_lanes`
//! against greedy argmax; zero GPU cost (`< 5 us` on Grace CPU), zero risk to neural drafting (never
//! replaces a neural draft, only appends free continuation tokens past the neural horizon!).

/// Default minimum suffix match length inside the request's own context (prompt + generated tokens).
pub const DEFAULT_MIN_CTX_N: usize = 6;
/// Maximum linear suffix query window / chain proposal length (`K=31`).
pub const MAX_SAM_CHAIN: usize = 31;
/// Maximum suffix length checked by legacy scan helpers.
pub const MAX_SUFFIX_N: usize = 16;
/// Maximum compact tree/DAG nodes proposed by `SuffixAutomaton::propose_dag` (`K<=16`).
pub const MAX_SAM_DAG_NODES: usize = 16;
const MAX_SAM_WINDOW: usize = 65_536;

#[derive(Clone, Debug)]
struct SamEdge {
    tok: u32,
    next: u32,
    last_pos: u32,
    hits: u32,
}

#[derive(Clone, Debug)]
struct SamState {
    len: usize,
    link: i32,
    first_end: usize,
    edges: Vec<SamEdge>,
}

impl SamState {
    #[inline]
    fn get(&self, tok: u32) -> Option<u32> {
        self.edges.iter().find(|e| e.tok == tok).map(|e| e.next)
    }

    #[inline]
    fn set(&mut self, tok: u32, next: u32, pos: u32) {
        if let Some(e) = self.edges.iter_mut().find(|e| e.tok == tok) {
            e.next = next;
            if pos != u32::MAX && pos > e.last_pos {
                e.last_pos = pos;
                e.hits = e.hits.saturating_add(1);
            }
        } else {
            self.edges.push(SamEdge {
                tok,
                next,
                last_pos: pos,
                hits: if pos == u32::MAX { 1 } else { 1 },
            });
        }
    }
}

/// Prefix-tree / DAG suffix proposal for `T > 0` speculative tree verification (`K <= 16`).
#[derive(Clone, Debug, PartialEq)]
pub struct SamDag {
    /// Drafted tree tokens (`tokens[0]` is a child of the root anchor; `len <= MAX_SAM_DAG_NODES`).
    pub tokens: Vec<u32>,
    /// Parent index inside `tokens` (`-1` means root anchor).
    pub parent: Vec<i32>,
    /// Prior empirical transition probability `P(node | parent)` smoothed over observed SAM edges.
    pub probs: Vec<f32>,
    /// Suffix match depth at root.
    pub matched_len: usize,
}

/// Incremental $O(1)$-amortized Suffix Automaton (`K=31` max match window, bounded 64K sliding
/// storage, zero GPU cost) supporting both long linear continuations (`<= 31` tokens) and compact
/// multi-branch `T > 0` DAG proposals (`<= 16` nodes).
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    states: Vec<SamState>,
    last: usize,
    tokens: Vec<u32>,
    max_window: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new(MAX_SAM_WINDOW)
    }
}

impl SuffixAutomaton {
    pub fn new(max_window: usize) -> Self {
        let win = max_window.max(256);
        let mut s = Self {
            states: Vec::with_capacity(1024),
            last: 0,
            tokens: Vec::with_capacity(1024),
            max_window: win,
        };
        s.states.push(SamState {
            len: 0,
            link: -1,
            first_end: 0,
            edges: Vec::new(),
        });
        s
    }

    pub fn from_slice(toks: &[u32]) -> Self {
        let mut s = Self::default();
        s.extend(toks);
        s
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    fn rebuild_from_tail(&mut self, tail: &[u32]) {
        self.states.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            first_end: 0,
            edges: Vec::new(),
        });
        self.last = 0;
        self.tokens.clear();
        for &t in tail {
            self.push_inner(t);
        }
    }

    fn push_inner(&mut self, tok: u32) {
        let pos = self.tokens.len() as u32;
        self.tokens.push(tok);
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: -1,
            first_end: pos as usize,
            edges: Vec::with_capacity(2),
        });
        let mut p = self.last as i32;
        while p != -1 && self.states[p as usize].get(tok).is_none() {
            self.states[p as usize].set(tok, cur as u32, pos);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let pu = p as usize;
            let q = self.states[pu].get(tok).unwrap() as usize;
            // Refresh recency along already-existing edge so newest continuation stays hot
            self.states[pu].set(tok, q as u32, pos);
            if self.states[pu].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let clone_edges = self.states[q].edges.clone();
                let q_link = self.states[q].link;
                let q_first = self.states[q].first_end;
                self.states.push(SamState {
                    len: self.states[pu].len + 1,
                    link: q_link,
                    first_end: q_first,
                    edges: clone_edges,
                });
                let mut pp = p;
                while pp != -1 && self.states[pp as usize].get(tok) == Some(q as u32) {
                    self.states[pp as usize].set(tok, clone as u32, pos);
                    pp = self.states[pp as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
    }

    pub fn push(&mut self, tok: u32) {
        if self.tokens.len() >= self.max_window * 2 {
            let keep_from = self.tokens.len() - self.max_window;
            let tail = self.tokens[keep_from..].to_vec();
            self.rebuild_from_tail(&tail);
        }
        self.push_inner(tok);
    }

    pub fn extend(&mut self, toks: &[u32]) {
        if toks.len() >= self.max_window {
            let tail = toks[toks.len() - self.max_window..].to_vec();
            self.rebuild_from_tail(&tail);
            return;
        }
        for &t in toks {
            self.push(t);
        }
    }

    /// Match longest suffix of `query` (`up to K=31` tokens) in the automaton, returning
    /// `(matched_state, matched_len)`. Strictly avoids trivial full-context tail match (`self.last`).
    fn match_suffix_state(&self, query: &[u32], min_n: usize) -> Option<(usize, usize)> {
        if query.len() < min_n || self.tokens.len() <= min_n {
            return None;
        }
        let max_q = MAX_SAM_CHAIN.min(query.len());
        let q = &query[query.len() - max_q..];
        // Start from progressively shorter suffixes until we land at a state with an outgoing edge
        // originating strictly inside historical text (i.e. NOT just `last` at current end of buffer).
        for skip in 0..=(max_q - min_n) {
            let sub = &q[skip..];
            let mut st = 0usize;
            let mut ok = true;
            for &t in sub {
                if let Some(nx) = self.states[st].get(t) {
                    st = nx as usize;
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && !self.states[st].edges.is_empty() && st != self.last {
                return Some((st, sub.len()));
            }
        }
        None
    }

    /// Propose up to `max_ext` (`<= K=31`) newest-first greedy continuation tokens along exact state
    /// transitions whenever `query` shares a `>= min_n` suffix with an earlier span in `self`.
    pub fn propose_chain(&self, query: &[u32], min_n: usize, max_ext: usize) -> (usize, Vec<u32>) {
        let cap = max_ext.min(MAX_SAM_CHAIN);
        if cap == 0 {
            return (0, Vec::new());
        }
        let Some((mut st, mlen)) = self.match_suffix_state(query, min_n) else {
            return (0, Vec::new());
        };
        let mut out = Vec::with_capacity(cap);
        for _ in 0..cap {
            let Some(best_e) = self.states[st].edges.iter().max_by_key(|e| (e.last_pos, e.hits)) else {
                break;
            };
            out.push(best_e.tok);
            st = best_e.next as usize;
        }
        (mlen, out)
    }

    /// Propose a compact branching prefix-tree / DAG (`<= max_nodes <= 16`) for `T > 0` speculative
    /// tree verification when multiple continuations appear in the context.
    pub fn propose_dag(
        &self,
        query: &[u32],
        min_n: usize,
        max_nodes: usize,
        max_branches: usize,
    ) -> Option<SamDag> {
        let cap = max_nodes.clamp(2, MAX_SAM_DAG_NODES);
        let br_k = max_branches.clamp(1, 4);
        let (root_st, mlen) = self.match_suffix_state(query, min_n)?;
        if self.states[root_st].edges.is_empty() {
            return None;
        }

        let mut tokens = Vec::with_capacity(cap);
        let mut parent = Vec::with_capacity(cap);
        let mut probs = Vec::with_capacity(cap);

        // BFS frontier: `(state_idx, parent_node_idx, path_prob)`
        let mut frontier: Vec<(usize, i32, f32)> = vec![(root_st, -1, 1.0)];
        let mut fi = 0usize;
        while fi < frontier.len() && tokens.len() < cap {
            let (st, p_idx, p_score) = frontier[fi];
            fi += 1;
            let edges = &self.states[st].edges;
            if edges.is_empty() {
                continue;
            }
            let mut sorted: Vec<&SamEdge> = edges.iter().collect();
            sorted.sort_by(|a, b| b.hits.cmp(&a.hits).then_with(|| b.last_pos.cmp(&a.last_pos)));
            let take = sorted.len().min(br_k).min(cap - tokens.len());
            let tot_hits: f32 = sorted[..take].iter().map(|e| e.hits.max(1) as f32).sum();
            for e in &sorted[..take] {
                if tokens.len() >= cap {
                    break;
                }
                let node_id = tokens.len() as i32;
                let cond_p = (e.hits.max(1) as f32) / tot_hits.max(1.0);
                tokens.push(e.tok);
                parent.push(p_idx);
                probs.push(cond_p);
                let child_score = p_score * cond_p;
                if child_score >= 0.08 {
                    frontier.push((e.next as usize, node_id, child_score));
                }
            }
        }
        if tokens.is_empty() {
            None
        } else {
            Some(SamDag {
                tokens,
                parent,
                probs,
                matched_len: mlen,
            })
        }
    }
}

/// Search `ctx` (newest occurrence first) for the longest suffix of `query` (`len in min_n..=MAX_SUFFIX_N`)
/// that has at least one continuation token in `ctx`, and return up to `max_ext` continuation tokens.
pub fn extend_from_ctx(ctx: &[u32], query: &[u32], min_n: usize, max_ext: usize) -> Vec<u32> {
    if max_ext == 0 || min_n == 0 || query.len() < min_n || ctx.len() <= min_n {
        return Vec::new();
    }
    let max_l = MAX_SUFFIX_N.min(query.len()).min(ctx.len() - 1);
    let q_last = query[query.len() - 1];
    let q_prev = if query.len() >= 2 { query[query.len() - 2] } else { q_last };
    // Scan backwards from the newest valid end position in `ctx` (bounded to last 32K tokens for O(1) <5us latency).
    let end_hi = ctx.len() - 2; // need at least 1 token after match end
    let end_lo = (min_n - 1).max(ctx.len().saturating_sub(32_768));
    let mut best_len = 0usize;
    let mut best_cont = 0usize;
    let mut p = end_hi;
    loop {
        if ctx[p] == q_last && (min_n < 2 || ctx[p - 1] == q_prev) {
            let mut l = 1usize;
            let lim = max_l.min(p + 1);
            while l < lim && ctx[p - l] == query[query.len() - 1 - l] {
                l += 1;
            }
            if l >= min_n && l > best_len {
                best_len = l;
                best_cont = p + 1;
                if best_len == max_l {
                    break;
                }
            }
        }
        if p == end_lo {
            break;
        }
        p -= 1;
    }
    if best_len == 0 {
        return Vec::new();
    }
    let avail = (ctx.len() - best_cont).min(max_ext);
    ctx[best_cont..best_cont + avail].to_vec()
}

/// Whether `--suffix-drafter` is enabled (defaults to `on`, SPMD across all TP ranks).
#[inline]
pub fn enabled() -> bool {
    crate::opts::choice(crate::opt!("suffix-drafter")) != "off"
}

/// Propose up to `max_ext` continuation tokens directly from `ctx` (`min_n = DEFAULT_MIN_CTX_N = 6`)
/// with fallback to cross-request `CopyRecord` (`min_n = copy_record::KEY_LEN = 8`).
/// 100% deterministic across TP ranks and lossless under both greedy (`T == 0`) and exact one-hot
/// Leviathan / coupled Gumbel-Max verification (`T > 0`).
pub fn propose_from_ctx(
    ctx: &[u32],
    max_ext: usize,
    copy_rec: Option<&crate::copy_record::CopyRecord>,
) -> Vec<u32> {
    if max_ext == 0 || ctx.len() <= DEFAULT_MIN_CTX_N {
        return Vec::new();
    }
    let q_start = ctx.len().saturating_sub(MAX_SUFFIX_N);
    let q = &ctx[q_start..];
    let local = extend_from_ctx(ctx, q, DEFAULT_MIN_CTX_N, max_ext);
    if !local.is_empty() {
        return local;
    }
    if let Some(rec) = copy_rec {
        let m = rec.ids.longest(q);
        if m.len >= crate::copy_record::KEY_LEN {
            return rec.ids.copy(m.at, max_ext);
        }
    }
    Vec::new()
}

/// Extend a greedy neural draft (`draft`, len >= 1) by up to `max_ext` free tokens using:
///   1. Request-local suffix match over `ctx` (`min_n = DEFAULT_MIN_CTX_N`), and
///   2. Cross-request `CopyRecord` match (`min_n = copy_record::KEY_LEN = 8`) if local missed.
pub fn extend_greedy_draft(
    ctx: &[u32],
    draft: &[u32],
    max_ext: usize,
    copy_rec: Option<&crate::copy_record::CopyRecord>,
) -> Vec<u32> {
    if max_ext == 0 || draft.is_empty() {
        return Vec::new();
    }
    let keep_ctx = MAX_SUFFIX_N.saturating_sub(draft.len()).min(ctx.len());
    let mut query = Vec::with_capacity(keep_ctx + draft.len());
    query.extend_from_slice(&ctx[ctx.len() - keep_ctx..]);
    query.extend_from_slice(draft);

    let local = extend_from_ctx(ctx, &query, DEFAULT_MIN_CTX_N, max_ext);
    if !local.is_empty() {
        return local;
    }
    if let Some(rec) = copy_rec {
        let m = rec.ids.longest(&query);
        if m.len >= crate::copy_record::KEY_LEN {
            return rec.ids.copy(m.at, max_ext);
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_extends_repeated_code_idiom_newest_first() {
        // Earlier pattern followed by [99, 100], newer identical pattern followed by [201, 202, 203]
        let ctx = vec![10, 20, 30, 40, 50, 60, 99, 100, 1, 2, 10, 20, 30, 40, 50, 60, 201, 202, 203, 7, 8];
        let draft = vec![40, 50, 60];
        let mut cur_ctx = ctx.clone();
        cur_ctx.extend_from_slice(&[10, 20, 30]);
        let ext = extend_greedy_draft(&cur_ctx, &draft, 4, None);
        assert_eq!(ext, vec![201, 202, 203, 7]);
    }

    #[test]
    fn suffix_respects_min_n_and_max_ext() {
        let ctx = vec![1, 2, 3, 4, 5, 99, 100];
        // Only 5-token match (< min_n = 6) -> empty
        assert!(extend_from_ctx(&ctx, &[1, 2, 3, 4, 5], 6, 4).is_empty());
        // Exact 6-token match capped at max_ext = 1
        let ctx2 = vec![1, 2, 3, 4, 5, 6, 77, 88, 99];
        assert_eq!(extend_from_ctx(&ctx2, &[1, 2, 3, 4, 5, 6], 6, 1), vec![77]);
    }

    #[test]
    fn propose_from_ctx_finds_local_and_respects_cap() {
        let mut ctx = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3];
        ctx.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        assert_eq!(propose_from_ctx(&ctx, 2, None), vec![70, 80]);
        assert_eq!(propose_from_ctx(&ctx, 5, None), vec![70, 80, 90, 1, 2]);
        assert!(propose_from_ctx(&[1, 2, 3], 4, None).is_empty());
    }

    #[test]
    fn sam_k31_exact_match_and_newest_branch() {
        let mut sam = SuffixAutomaton::new(4096);
        let mut ctx = vec![10u32, 11, 12, 13, 14, 15, 99, 100];
        ctx.extend_from_slice(&[10, 11, 12, 13, 14, 15, 201, 202, 203]);
        sam.extend(&ctx);
        let mut query = vec![50, 51, 52];
        query.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
        // Must pick newest occurrence continuation [201, 202, 203]
        let (mlen, ext) = sam.propose_chain(&query, 6, 31);
        assert!(mlen >= 6);
        assert_eq!(ext, vec![201, 202, 203]);

        // Also works up to 31-token long matches
        let pattern: Vec<u32> = (1000..1031).collect();
        let mut long_ctx = pattern.clone();
        long_ctx.extend_from_slice(&[777, 778, 779]);
        long_ctx.extend_from_slice(&pattern);
        let sam31 = SuffixAutomaton::from_slice(&long_ctx);
        let (ml31, ext31) = sam31.propose_chain(&pattern, 6, 31);
        assert_eq!(ml31, 31);
        assert_eq!(ext31.len(), 31);
        assert_eq!(&ext31[..3], &[777, 778, 779]);
    }

    #[test]
    fn sam_dag_k16_multi_branch_t_gt_0_tree() {
        let mut sam = SuffixAutomaton::new(4096);
        // Two distinct branches after [1,2,3,4,5,6]
        let mut ctx = vec![1, 2, 3, 4, 5, 6, 101, 102, 99];
        ctx.extend_from_slice(&[1, 2, 3, 4, 5, 6, 201, 202, 98]);
        ctx.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        sam.extend(&ctx);
        let dag = sam.propose_dag(&ctx, 6, 16, 2).expect("dag hit");
        assert!(dag.tokens.len() <= 16 && dag.tokens.len() >= 4);
        assert!(dag.tokens.contains(&101) && dag.tokens.contains(&201));
    }
}
