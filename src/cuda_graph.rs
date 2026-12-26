//! Neutral bounded LRU CUDA Graph execution cache (`GraphCache<K, M>`).
//!
//! Extracted from the `dsv41::tp::graph` reference design so every serving family can bound
//! resident `CUgraphExec` instantiations on GB10's 128 GiB unified memory without unbounded
//! growth on long sessions.
//!
//! Hot-path replay overhead is a single `HashMap::get_mut` + u64 clock bump (0.00 ms GPU tax).

use cudarc::driver::sys;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Default maximum live `CUgraphExec` handles retained per cache instance before LRU eviction.
pub const DEFAULT_GRAPH_CAP: usize = 64;
/// Higher default cap for EXL3's multi-family precaptured graph table (widths x regimes x draft/pack/reprime, greedy + sampled Rq).
pub const EXL3_GRAPH_CAP: usize = 640;

static LIVE_GRAPHS: AtomicU64 = AtomicU64::new(0);
static EVICTED_GRAPHS: AtomicU64 = AtomicU64::new(0);

/// Total live `CUgraphExec` handles currently managed by `GraphCache` across the process.
pub fn live_count() -> u64 {
    LIVE_GRAPHS.load(Relaxed)
}

/// Cumulative `CUgraphExec` handles destroyed by LRU eviction across the process.
pub fn evicted_count() -> u64 {
    EVICTED_GRAPHS.load(Relaxed)
}

fn destroy_cuda_exec(exec: sys::CUgraphExec) {
    if !exec.is_null() {
        unsafe {
            sys::cuGraphExecDestroy(exec);
        }
    }
}

struct Entry<M> {
    exec: sys::CUgraphExec,
    meta: M,
    used: u64,
    replays: u64,
    bytes: u64,
    pinned: bool,
}

/// Bounded LRU cache mapping family-specific graph keys `K` to `(CUgraphExec, M)`.
///
/// Automatically destroys evicted handles (and all remaining handles on `Drop`) via
/// `cuGraphExecDestroy`.
pub struct GraphCache<K: Eq + Hash + Clone, M = ()> {
    map: HashMap<K, Entry<M>>,
    seen: HashSet<K>,
    cap: usize,
    clock: u64,
    replays: u64,
    evictions: u64,
    destroy: fn(sys::CUgraphExec),
}

// SAFETY: CUDA graph exec handles (`CUgraphExec`) are opaque context-bound handles guarded by the
// owning engine's exclusive `&mut` access (same Send/Sync contract as every engine's graph table).
unsafe impl<K: Eq + Hash + Clone + Send, M: Send> Send for GraphCache<K, M> {}

impl<K: Eq + Hash + Clone, M> Default for GraphCache<K, M> {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPH_CAP)
    }
}

impl<K: Eq + Hash + Clone, M> GraphCache<K, M> {
    /// Create a bounded LRU graph cache retaining at most `cap` (clamped to `>= 1`) exec handles.
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            seen: HashSet::new(),
            cap: cap.max(1),
            clock: 0,
            replays: 0,
            evictions: 0,
            destroy: destroy_cuda_exec,
        }
    }

    #[cfg(test)]
    fn with_destroy(cap: usize, destroy: fn(sys::CUgraphExec)) -> Self {
        Self {
            map: HashMap::new(),
            seen: HashSet::new(),
            cap: cap.max(1),
            clock: 0,
            replays: 0,
            evictions: 0,
            destroy,
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn replays(&self) -> u64 {
        self.replays
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn bytes(&self) -> u64 {
        self.map.values().map(|e| e.bytes).sum()
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    /// Returns `true` if `key` has been seen before (allowing 2nd-hit graph capture);
    /// records `key` and returns `false` on first occurrence (1st-hit eager execution).
    pub fn seen_before_or_mark(&mut self, key: &K) -> bool {
        !self.seen.insert(key.clone())
    }

    /// Look up `key` for replay, advancing its LRU recency timestamp and replay counters.
    pub fn get_for_replay(&mut self, key: &K) -> Option<(sys::CUgraphExec, &mut M)> {
        let e = self.map.get_mut(key)?;
        self.clock += 1;
        e.used = self.clock;
        e.replays += 1;
        self.replays += 1;
        Some((e.exec, &mut e.meta))
    }

    /// Evict least-recently-used unpinned entries until at least `room` new entries fit within `self.cap`.
    /// Returns the number of evicted entries.
    pub fn make_room(&mut self, room: usize) -> usize {
        let mut evicted = 0usize;
        while self.map.len() + room > self.cap {
            let Some(oldest_key) = self
                .map
                .iter()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(e) = self.map.remove(&oldest_key) {
                (self.destroy)(e.exec);
                LIVE_GRAPHS.fetch_sub(1, Relaxed);
                EVICTED_GRAPHS.fetch_add(1, Relaxed);
                self.evictions += 1;
                evicted += 1;
            }
        }
        evicted
    }

    fn insert_inner(&mut self, key: K, exec: sys::CUgraphExec, meta: M, bytes: u64, pinned: bool) -> usize {
        let mut evicted = 0usize;
        if let Some(old) = self.map.remove(&key) {
            (self.destroy)(old.exec);
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
        } else {
            evicted = self.make_room(1);
        }
        self.clock += 1;
        self.map.insert(
            key,
            Entry {
                exec,
                meta,
                used: self.clock,
                replays: 0,
                bytes,
                pinned,
            },
        );
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        evicted
    }

    /// Insert a freshly instantiated `CUgraphExec` under `key`, evicting LRU entries if needed.
    /// If `key` already existed, destroys the replaced handle cleanly. Returns evicted count.
    pub fn insert(&mut self, key: K, exec: sys::CUgraphExec, meta: M, bytes: u64) -> usize {
        self.insert_inner(key, exec, meta, bytes, false)
    }

    /// Insert a pinned `CUgraphExec` (e.g. boot-precaptured decode/verify graphs) skipped by LRU eviction.
    pub fn insert_pinned(&mut self, key: K, exec: sys::CUgraphExec, meta: M, bytes: u64) -> usize {
        self.insert_inner(key, exec, meta, bytes, true)
    }

    /// Pin all currently cached graphs so subsequent LRU inserts never evict them.
    pub fn pin_all(&mut self) {
        for e in self.map.values_mut() {
            e.pinned = true;
        }
    }

    /// Destroy all live cached `CUgraphExec` handles immediately.
    pub fn clear(&mut self) {
        self.seen.clear();
        for (_, e) in self.map.drain() {
            (self.destroy)(e.exec);
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
        }
    }

    /// Format a compact one-line summary for boot/shutdown diagnostics.
    pub fn summary(&self) -> String {
        format!(
            "graphs: {} live (cap {}, {} evicted, {} replays)",
            self.map.len(),
            self.cap,
            self.evictions,
            self.replays
        )
    }
}

impl<K: Eq + Hash + Clone, M> Drop for GraphCache<K, M> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Read free device memory (`cuMemGetInfo_v2`), returning 0 if unavailable.
pub fn free_device_mem() -> u64 {
    let (mut f, mut t) = (0usize, 0usize);
    if unsafe { sys::cuMemGetInfo_v2(&mut f, &mut t) } == sys::CUresult::CUDA_SUCCESS {
        f as u64
    } else {
        0
    }
}

/// Bounded LRU map for RAII graph wrappers (such as `crate::gpu::CudaGraph`) whose `Drop`
/// destroys the underlying `CUgraphExec`. Uses an atomic clock so immutable `&self` `.get(&k)`
/// lookups still update LRU recency with zero caller friction.
pub struct BoundedGraphMap<K: Eq + Hash + Clone, V> {
    map: HashMap<K, (V, AtomicU64)>,
    cap: usize,
    clock: AtomicU64,
    evictions: u64,
}

impl<K: Eq + Hash + Clone, V> Default for BoundedGraphMap<K, V> {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPH_CAP)
    }
}

impl<K: Eq + Hash + Clone, V> BoundedGraphMap<K, V> {
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            cap: cap.max(1),
            clock: AtomicU64::new(0),
            evictions: 0,
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        let (v, used) = self.map.get(key)?;
        if used.load(Relaxed) != u64::MAX {
            let tick = self.clock.fetch_add(1, Relaxed) + 1;
            used.store(tick, Relaxed);
        }
        Some(v)
    }

    pub fn keys(&self) -> std::collections::hash_map::Keys<'_, K, (V, AtomicU64)> {
        self.map.keys()
    }

    pub fn clear(&mut self) {
        let n = self.map.len() as u64;
        self.map.clear();
        if n > 0 {
            LIVE_GRAPHS.fetch_sub(n, Relaxed);
        }
    }

    fn evict_for_room(&mut self) {
        while self.map.len() >= self.cap {
            let Some(oldest) = self
                .map
                .iter()
                .filter(|(_, (_, u))| u.load(Relaxed) != u64::MAX)
                .min_by_key(|(_, (_, u))| u.load(Relaxed))
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if self.map.remove(&oldest).is_some() {
                LIVE_GRAPHS.fetch_sub(1, Relaxed);
                EVICTED_GRAPHS.fetch_add(1, Relaxed);
                self.evictions += 1;
            }
        }
    }

    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        let replaced = self.map.remove(&key).map(|(v, _)| {
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
            v
        });
        self.evict_for_room();
        let tick = self.clock.fetch_add(1, Relaxed) + 1;
        self.map.insert(key, (val, AtomicU64::new(tick)));
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        replaced
    }

    /// Insert a pinned entry (e.g. boot-precaptured packed verify graphs) that LRU eviction skips.
    pub fn insert_pinned(&mut self, key: K, val: V) -> Option<V> {
        let replaced = self.map.remove(&key).map(|(v, _)| {
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
            v
        });
        self.evict_for_room();
        self.map.insert(key, (val, AtomicU64::new(u64::MAX)));
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        replaced
    }
}

impl<K: Eq + Hash + Clone, V> Drop for BoundedGraphMap<K, V> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// CUDA 12.4+ / CUDA 13 driver Conditional Graph Node (`IF` / `WHILE` / `SWITCH`) FFI.
///
/// Resolved dynamically via `cuGetProcAddress` so compilation works against `cudarc 0.9.15`
/// while unlocking zero-CPU-sync device-evaluated control flow inside captured CUDA Graphs.
pub mod cond {
    use cudarc::driver::sys;
    use std::ffi::{c_void, CStr};
    use std::sync::OnceLock;

    pub const CU_GRAPH_NODE_TYPE_CONDITIONAL: u32 = 13;
    pub const CU_GRAPH_COND_TYPE_IF: u32 = 0;
    pub const CU_GRAPH_COND_TYPE_WHILE: u32 = 1;
    pub const CU_GRAPH_COND_TYPE_SWITCH: u32 = 2;
    pub const CU_GRAPH_COND_ASSIGN_DEFAULT: u32 = 0x1;
    pub const CU_STREAM_SET_CAPTURE_DEPENDENCIES: u32 = 0x1;

    #[repr(C)]
    #[derive(Copy, Clone, Debug, Default)]
    pub struct CuGraphConditionalNodeParams {
        pub handle: u64,
        pub cond_type: u32,
        pub size: u32,
        pub ph_graph_out: *mut sys::CUgraph,
        pub ctx: sys::CUcontext,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub union CuGraphNodeParamsUnion {
        pub conditional: CuGraphConditionalNodeParams,
        pub reserved1: [u64; 29],
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    pub struct CuGraphNodeParams {
        pub node_type: u32,
        pub reserved0: [i32; 3],
        pub u: CuGraphNodeParamsUnion,
        pub reserved2: i64,
    }

    impl Default for CuGraphNodeParams {
        fn default() -> Self {
            unsafe { std::mem::zeroed() }
        }
    }

    type FnCondHandleCreate = unsafe extern "C" fn(
        p_handle_out: *mut u64,
        h_graph: sys::CUgraph,
        ctx: sys::CUcontext,
        default_launch_value: u32,
        flags: u32,
    ) -> sys::CUresult;

    type FnGraphAddNode = unsafe extern "C" fn(
        ph_graph_node: *mut sys::CUgraphNode,
        h_graph: sys::CUgraph,
        dependencies: *const sys::CUgraphNode,
        dependency_data: *const c_void,
        num_dependencies: usize,
        node_params: *mut CuGraphNodeParams,
    ) -> sys::CUresult;

    type FnBeginCaptureToGraph = unsafe extern "C" fn(
        h_stream: sys::CUstream,
        h_graph: sys::CUgraph,
        dependencies: *const sys::CUgraphNode,
        dependency_data: *const c_void,
        num_dependencies: usize,
        mode: sys::CUstreamCaptureMode,
    ) -> sys::CUresult;

    type FnUpdateCaptureDeps = unsafe extern "C" fn(
        h_stream: sys::CUstream,
        dependencies: *mut sys::CUgraphNode,
        dependency_data: *const c_void,
        num_dependencies: usize,
        flags: u32,
    ) -> sys::CUresult;

    #[derive(Copy, Clone)]
    pub struct ConditionalGraphApi {
        cu_graph_conditional_handle_create: FnCondHandleCreate,
        cu_graph_add_node: FnGraphAddNode,
        cu_stream_begin_capture_to_graph: FnBeginCaptureToGraph,
        cu_stream_update_capture_dependencies: FnUpdateCaptureDeps,
    }

    unsafe fn lookup_proc(name: &CStr, cuda_ver: i32) -> Option<*mut c_void> {
        let mut pfn: *mut c_void = std::ptr::null_mut();
        let r = sys::cuGetProcAddress(name.as_ptr(), &mut pfn, cuda_ver, 0);
        if r == sys::CUresult::CUDA_SUCCESS && !pfn.is_null() {
            Some(pfn)
        } else {
            None
        }
    }

    impl ConditionalGraphApi {
        /// Resolve CUDA 12.4+ / CUDA 13 conditional graph driver entry points once per process.
        pub fn load() -> Option<Self> {
            static API: OnceLock<Option<ConditionalGraphApi>> = OnceLock::new();
            *API.get_or_init(|| unsafe {
                let h_create = lookup_proc(c"cuGraphConditionalHandleCreate", 12040)?;
                let add_node = lookup_proc(c"cuGraphAddNode", 12040)
                    .or_else(|| lookup_proc(c"cuGraphAddNode_v2", 12040))?;
                let begin_to = lookup_proc(c"cuStreamBeginCaptureToGraph", 12040)?;
                let upd_deps = lookup_proc(c"cuStreamUpdateCaptureDependencies", 12080)
                    .or_else(|| lookup_proc(c"cuStreamUpdateCaptureDependencies_v2", 12080))
                    .or_else(|| lookup_proc(c"cuStreamUpdateCaptureDependencies", 11030))?;
                Some(Self {
                    cu_graph_conditional_handle_create: std::mem::transmute(h_create),
                    cu_graph_add_node: std::mem::transmute(add_node),
                    cu_stream_begin_capture_to_graph: std::mem::transmute(begin_to),
                    cu_stream_update_capture_dependencies: std::mem::transmute(upd_deps),
                })
            })
        }

        fn capture_conditional_on_stream<FSet, FBody>(
            &self,
            main_stream: sys::CUstream,
            cond_stream: sys::CUstream,
            cond_type: u32,
            default_launch_val: u32,
            set_predicate: FSet,
            emit_body: FBody,
        ) -> anyhow::Result<bool>
        where
            FSet: FnOnce(u64) -> anyhow::Result<()>,
            FBody: FnOnce(u64) -> anyhow::Result<()>,
        {
            let mut st = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
            let mut id: sys::cuuint64_t = 0;
            let mut parent_graph: sys::CUgraph = std::ptr::null_mut();
            let mut dp: *const sys::CUgraphNode = std::ptr::null();
            let mut n_deps: usize = 0;
            let r = unsafe {
                sys::cuStreamGetCaptureInfo_v2(
                    main_stream,
                    &mut st,
                    &mut id,
                    &mut parent_graph,
                    &mut dp,
                    &mut n_deps,
                )
            };
            anyhow::ensure!(r == sys::CUresult::CUDA_SUCCESS, "cuStreamGetCaptureInfo_v2 failed: {r:?}");
            if st != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE || parent_graph.is_null() {
                return Ok(false);
            }

            let mut ctx: sys::CUcontext = std::ptr::null_mut();
            let r_ctx = unsafe { sys::cuCtxGetCurrent(&mut ctx) };
            anyhow::ensure!(
                r_ctx == sys::CUresult::CUDA_SUCCESS && !ctx.is_null(),
                "cuCtxGetCurrent failed for conditional node: {r_ctx:?}"
            );

            let mut handle: u64 = 0;
            let r_h = unsafe {
                (self.cu_graph_conditional_handle_create)(
                    &mut handle,
                    parent_graph,
                    ctx,
                    default_launch_val,
                    CU_GRAPH_COND_ASSIGN_DEFAULT,
                )
            };
            anyhow::ensure!(
                r_h == sys::CUresult::CUDA_SUCCESS && handle != 0,
                "cuGraphConditionalHandleCreate failed: {r_h:?}"
            );

            // Emit the upstream predicate writer on `main_stream` before reading its capture deps.
            set_predicate(handle)?;

            let mut parent_after: sys::CUgraph = std::ptr::null_mut();
            let mut dp_after: *const sys::CUgraphNode = std::ptr::null();
            let mut n_deps_after: usize = 0;
            let r2 = unsafe {
                sys::cuStreamGetCaptureInfo_v2(
                    main_stream,
                    &mut st,
                    &mut id,
                    &mut parent_after,
                    &mut dp_after,
                    &mut n_deps_after,
                )
            };
            anyhow::ensure!(r2 == sys::CUresult::CUDA_SUCCESS, "cuStreamGetCaptureInfo_v2(after) failed: {r2:?}");
            let deps_vec: Vec<sys::CUgraphNode> = if n_deps_after == 0 || dp_after.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(dp_after, n_deps_after) }.to_vec()
            };

            let mut child_graph: sys::CUgraph = std::ptr::null_mut();
            let mut params = CuGraphNodeParams::default();
            params.node_type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
            params.u.conditional = CuGraphConditionalNodeParams {
                handle,
                cond_type,
                size: 1,
                ph_graph_out: &mut child_graph,
                ctx,
            };
            let mut cond_node: sys::CUgraphNode = std::ptr::null_mut();
            let deps_ptr = if deps_vec.is_empty() { std::ptr::null() } else { deps_vec.as_ptr() };
            let r_add = unsafe {
                (self.cu_graph_add_node)(
                    &mut cond_node,
                    parent_graph,
                    deps_ptr,
                    std::ptr::null(),
                    deps_vec.len(),
                    &mut params,
                )
            };
            anyhow::ensure!(
                r_add == sys::CUresult::CUDA_SUCCESS && !child_graph.is_null() && !cond_node.is_null(),
                "cuGraphAddNode(conditional type={cond_type}) failed: {r_add:?}"
            );

            let r_upd = unsafe {
                (self.cu_stream_update_capture_dependencies)(
                    main_stream,
                    &mut cond_node,
                    std::ptr::null(),
                    1,
                    CU_STREAM_SET_CAPTURE_DEPENDENCIES,
                )
            };
            anyhow::ensure!(
                r_upd == sys::CUresult::CUDA_SUCCESS,
                "cuStreamUpdateCaptureDependencies(conditional) failed: {r_upd:?}"
            );

            let r_beg = unsafe {
                (self.cu_stream_begin_capture_to_graph)(
                    cond_stream,
                    child_graph,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            };
            anyhow::ensure!(
                r_beg == sys::CUresult::CUDA_SUCCESS,
                "cuStreamBeginCaptureToGraph failed: {r_beg:?}"
            );

            let body_res = emit_body(handle);
            let mut ended: sys::CUgraph = std::ptr::null_mut();
            let r_end = unsafe { sys::cuStreamEndCapture(cond_stream, &mut ended) };
            body_res?;
            anyhow::ensure!(r_end == sys::CUresult::CUDA_SUCCESS, "cuStreamEndCapture(cond child) failed: {r_end:?}");
            Ok(true)
        }

        /// Capture a CUDA 13 `IF` node onto `main_stream`: `set_predicate(handle)` sets `handle != 0`
        /// when `emit_body()` should execute inside the child graph captured on `cond_stream`.
        /// Returns `Ok(false)` when `main_stream` is not actively capturing.
        pub fn capture_if_on_stream<FSet, FBody>(
            &self,
            main_stream: sys::CUstream,
            cond_stream: sys::CUstream,
            set_predicate: FSet,
            emit_body: FBody,
        ) -> anyhow::Result<bool>
        where
            FSet: FnOnce(u64) -> anyhow::Result<()>,
            FBody: FnOnce() -> anyhow::Result<()>,
        {
            self.capture_conditional_on_stream(
                main_stream,
                cond_stream,
                CU_GRAPH_COND_TYPE_IF,
                0,
                set_predicate,
                |_| emit_body(),
            )
        }

        /// Capture a CUDA 13 `WHILE` node onto `main_stream`: `set_predicate(handle)` sets the initial
        /// continue predicate, and `emit_body(handle)` populates the loop body captured on `cond_stream`.
        /// Returns `Ok(false)` when `main_stream` is not actively capturing.
        pub fn add_while_node<FSet, FBody>(
            &self,
            main_stream: sys::CUstream,
            cond_stream: sys::CUstream,
            default_launch_val: u32,
            set_predicate: FSet,
            emit_body: FBody,
        ) -> anyhow::Result<bool>
        where
            FSet: FnOnce(u64) -> anyhow::Result<()>,
            FBody: FnOnce(u64) -> anyhow::Result<()>,
        {
            self.capture_conditional_on_stream(
                main_stream,
                cond_stream,
                CU_GRAPH_COND_TYPE_WHILE,
                default_launch_val,
                set_predicate,
                emit_body,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static DESTROYED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    fn fake_exec(id: usize) -> sys::CUgraphExec {
        id as *mut sys::CUgraphExec_st
    }

    fn record_destroy(exec: sys::CUgraphExec) {
        DESTROYED.with(|v| v.borrow_mut().push(exec as usize));
    }

    fn take_destroyed() -> Vec<usize> {
        DESTROYED.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }

    #[test]
    fn lru_eviction_respects_cap_and_replay_recency() {
        let _ = take_destroyed();
        {
            let mut cache: GraphCache<u32, &'static str> = GraphCache::with_destroy(3, record_destroy);
            assert_eq!(cache.insert(1, fake_exec(101), "a", 1000), 0);
            assert_eq!(cache.insert(2, fake_exec(102), "b", 2000), 0);
            assert_eq!(cache.insert(3, fake_exec(103), "c", 3000), 0);
            assert_eq!(cache.len(), 3);
            assert_eq!(cache.bytes(), 6000);

            // Touch key 1 so key 2 becomes the least recently used.
            let (ex, meta) = cache.get_for_replay(&1).expect("key 1 present");
            assert_eq!(ex as usize, 101);
            assert_eq!(*meta, "a");
            assert_eq!(cache.replays(), 1);

            // Inserting key 4 must evict key 2 (id 102), NOT key 1.
            assert_eq!(cache.insert(4, fake_exec(104), "d", 4000), 1);
            assert!(!cache.contains_key(&2));
            assert!(cache.contains_key(&1));
            assert!(cache.contains_key(&3));
            assert!(cache.contains_key(&4));
            assert_eq!(cache.evictions(), 1);
            assert_eq!(take_destroyed(), vec![102]);

            // Overwriting key 3 destroys old handle 103 without growing len.
            assert_eq!(cache.insert(3, fake_exec(133), "c2", 3500), 0);
            assert_eq!(cache.len(), 3);
            assert_eq!(take_destroyed(), vec![103]);
        }
        // Drop destroys remaining 3 handles (101, 104, 133).
        let mut dropped = take_destroyed();
        dropped.sort_unstable();
        assert_eq!(dropped, vec![101, 104, 133]);
    }

    #[test]
    fn bounded_graph_map_lru_eviction() {
        let mut m: BoundedGraphMap<u32, String> = BoundedGraphMap::new(2);
        m.insert(1, "one".into());
        m.insert(2, "two".into());
        // Touch key 1 via immutable &self get -> key 2 becomes LRU.
        assert_eq!(m.get(&1).map(String::as_str), Some("one"));
        m.insert(3, "three".into());
        assert_eq!(m.len(), 2);
        assert_eq!(m.evictions(), 1);
        assert!(m.contains_key(&1));
        assert!(!m.contains_key(&2));
        assert!(m.contains_key(&3));
    }

    #[test]
    fn seen_before_or_mark_gates_second_hit() {
        let mut cache: GraphCache<u32, ()> = GraphCache::with_destroy(4, record_destroy);
        assert!(!cache.seen_before_or_mark(&42));
        assert!(cache.seen_before_or_mark(&42));
        cache.clear();
        assert!(!cache.seen_before_or_mark(&42));
    }

    #[test]
    fn pinned_entries_survive_lru_eviction() {
        let _ = take_destroyed();
        {
            let mut cache: GraphCache<u32, &'static str> = GraphCache::with_destroy(3, record_destroy);
            assert_eq!(cache.insert_pinned(1, fake_exec(101), "pin", 1000), 0);
            assert_eq!(cache.insert(2, fake_exec(102), "u1", 1000), 0);
            assert_eq!(cache.insert(3, fake_exec(103), "u2", 1000), 0);
            // Insert 4 must evict unpinned key 2 (oldest unpinned), never pinned key 1.
            assert_eq!(cache.insert(4, fake_exec(104), "u3", 1000), 1);
            assert!(cache.contains_key(&1));
            assert!(!cache.contains_key(&2));
            assert_eq!(take_destroyed(), vec![102]);
        }
        let mut dropped = take_destroyed();
        dropped.sort_unstable();
        assert_eq!(dropped, vec![101, 103, 104]);
    }

    #[test]
    fn cond_abi_struct_layout() {
        assert_eq!(std::mem::size_of::<cond::CuGraphConditionalNodeParams>(), 32);
        assert_eq!(std::mem::align_of::<cond::CuGraphConditionalNodeParams>(), 8);
        assert_eq!(std::mem::size_of::<cond::CuGraphNodeParams>(), 256);
        assert_eq!(std::mem::align_of::<cond::CuGraphNodeParams>(), 8);
        assert_eq!(std::mem::offset_of!(cond::CuGraphNodeParams, u), 16);
        assert_eq!(std::mem::offset_of!(cond::CuGraphNodeParams, reserved2), 248);
        let z = cond::CuGraphNodeParams::default();
        assert_eq!(z.node_type, 0);
        assert_eq!(z.reserved2, 0);
    }

    #[test]
    fn cond_api_resolves_when_cuda_initialized() {
        if cudarc::driver::result::init().is_ok() {
            let api = cond::ConditionalGraphApi::load();
            assert!(api.is_some(), "expected CUDA 12.4+/13 conditional graph driver symbols");
        }
    }
}
