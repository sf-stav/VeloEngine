//! `glm53::model::graph` — Bounded LRU `GraphCache` (`crate::cuda_graph::GraphCache`) for GLM-5.3
//! and GLM-5.3-Flash decode (`M = 1`), speculative verify (`M = 2..=16`), and bundled MTP!

use anyhow::{ensure, Result};
use cudarc::driver::sys;

/// Graph key: `(m_rows, split_k, is_verify_with_snap, is_tree, want_taps, use_mcta, state_tag)`
pub type Glm53GraphKey = (usize, usize, bool, bool, bool, bool, u64);

/// Multi-slot batch graph key: `(per_slot: Vec<(state_tag, r_s, split_k_s, use_snap, use_mcta)>, want_taps)`
pub type Glm53BatchGraphKey = (Vec<(u64, usize, usize, bool, bool)>, bool);

pub struct Glm53Graphs {
    pub cache: crate::cuda_graph::GraphCache<Glm53GraphKey>,
    pub batch_cache: crate::cuda_graph::GraphCache<Glm53BatchGraphKey>,
    pub enabled: bool,
}

impl Glm53Graphs {
    pub fn new(enabled: bool) -> Self {
        Self {
            cache: crate::cuda_graph::GraphCache::new(32),
            batch_cache: crate::cuda_graph::GraphCache::new(32),
            enabled,
        }
    }

    pub fn run_or_capture<F>(
        &mut self,
        stream: sys::CUstream,
        key: Glm53GraphKey,
        body: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        run_or_capture_key(&mut self.cache, self.enabled, stream, key, body)
    }

    pub fn run_or_capture_batch<F>(
        &mut self,
        stream: sys::CUstream,
        enabled: bool,
        key: Glm53BatchGraphKey,
        body: F,
    ) -> Result<bool>
    where
        F: FnOnce() -> Result<()>,
    {
        run_or_capture_key(&mut self.batch_cache, self.enabled && enabled, stream, key, body)
    }

    pub fn clear(&mut self) {
        self.cache.clear();
        self.batch_cache.clear();
    }

    pub fn pin_all(&mut self) {
        self.cache.pin_all();
        self.batch_cache.pin_all();
    }
}

fn audit_graph_edges(graph: sys::CUgraph, key_desc: &str) {
    if !crate::opts::on(crate::opt!("glm53-graph-audit")) {
        return;
    }
    type GetEdgesV2 = unsafe extern "C" fn(
        sys::CUgraph,
        *mut sys::CUgraphNode,
        *mut sys::CUgraphNode,
        *mut std::ffi::c_void,
        *mut usize,
    ) -> sys::CUresult;
    static GET_EDGES_V2: std::sync::OnceLock<Option<GetEdgesV2>> = std::sync::OnceLock::new();
    let get_edges_v2 = *GET_EDGES_V2.get_or_init(|| {
        let sym = b"cuGraphGetEdges_v2\0";
        let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, sym.as_ptr() as *const libc::c_char) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { std::mem::transmute::<*mut libc::c_void, GetEdgesV2>(p) })
        }
    });
    let mut n: usize = 0;
    let mut e: usize = 0;
    let ok_n = unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut n) }
        == sys::CUresult::CUDA_SUCCESS;
    let ok_e = if let Some(f) = get_edges_v2 {
        (unsafe { f(graph, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), &mut e) })
            == sys::CUresult::CUDA_SUCCESS
    } else {
        (unsafe { sys::cuGraphGetEdges(graph, std::ptr::null_mut(), std::ptr::null_mut(), &mut e) })
            == sys::CUresult::CUDA_SUCCESS
    };
    if ok_n && ok_e {
        crate::dprintln!("[glm53-graph-audit] {key_desc}: nodes={n} edges={e}");
    } else {
        crate::dprintln!("[glm53-graph-audit] {key_desc}: query failed (ok_n={ok_n} ok_e={ok_e})");
    }
}

/// Generic bounded-LRU CUDA Graph capture & replay helper shared by `Glm53Engine` and `Glm53Drafter`.
pub fn run_or_capture_key<K, F>(
    cache: &mut crate::cuda_graph::GraphCache<K>,
    enabled: bool,
    stream: sys::CUstream,
    key: K,
    body: F,
) -> Result<bool>
where
    K: Eq + std::hash::Hash + Clone + std::fmt::Debug,
    F: FnOnce() -> Result<()>,
{
    if !enabled {
        body()?;
        return Ok(false);
    }
    if let Some((exec, ())) = cache.get_for_replay(&key) {
        let r = unsafe { sys::cuGraphLaunch(exec, stream) };
        ensure!(
            r == sys::CUresult::CUDA_SUCCESS,
            "glm53 cuGraphLaunch({key:?}): {r:?}"
        );
        return Ok(true);
    }

    let r0 = unsafe {
        sys::cuStreamBeginCapture_v2(
            stream,
            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )
    };
    ensure!(
        r0 == sys::CUresult::CUDA_SUCCESS,
        "glm53 cuStreamBeginCapture({key:?}): {r0:?}"
    );
    let body_res = body();
    let mut graph: sys::CUgraph = std::ptr::null_mut();
    let r1 = unsafe { sys::cuStreamEndCapture(stream, &mut graph) };
    if let Err(e) = body_res {
        if !graph.is_null() {
            unsafe {
                let _ = sys::cuGraphDestroy(graph);
            }
        }
        return Err(e);
    }
    ensure!(
        r1 == sys::CUresult::CUDA_SUCCESS && !graph.is_null(),
        "glm53 cuStreamEndCapture({key:?}): {r1:?}"
    );
    audit_graph_edges(graph, &format!("{key:?}"));
    let mut exec: sys::CUgraphExec = std::ptr::null_mut();
    let ri = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
    unsafe {
        let _ = sys::cuGraphDestroy(graph);
    }
    ensure!(
        ri == sys::CUresult::CUDA_SUCCESS && !exec.is_null(),
        "glm53 cuGraphInstantiateWithFlags({key:?}): {ri:?}"
    );
    let rl = unsafe { sys::cuGraphLaunch(exec, stream) };
    if rl != sys::CUresult::CUDA_SUCCESS {
        unsafe {
            let _ = sys::cuGraphExecDestroy(exec);
        }
        anyhow::bail!("glm53 cuGraphLaunch({key:?}): {rl:?}");
    }
    cache.insert(key, exec, (), 0);
    Ok(false)
}
