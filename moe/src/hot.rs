//! Gate and up weights in the idle prompt workspace during generation.
//! Never use the cached pointers during prefill. A new turn invalidates them.
use super::*;
// Two 512 x 2048 projections, 144 bytes per block of 256 Q4_K weights.
const EXPERT: usize = 2 * 512 * 2048 / 256 * 144;
const LEARN: usize = 12;
// 10 full-attention layers, 2 KV heads each with 256 half-precision
// keys and values. Never let a weight straddle the next layer's live KV.
fn slots(
    scratch: Ptr,
    bytes: usize,
    cache: Ptr,
    ctx: usize,
    end: usize,
) -> impl Iterator<Item = Ptr> {
    let workspace = (0..bytes / EXPERT).map(move |i| scratch + (i * EXPERT) as Ptr);
    let tail = (ctx - end) * 2048 / EXPERT;
    let unused = (0..10).flat_map(move |layer| {
        (0..tail).map(move |i| cache + ((layer * ctx + end) * 2048 + i * EXPERT) as Ptr)
    });
    workspace.chain(unused).take(1536)
}

pub(super) struct Hot {
    pub table: Ptr,
    pub graphs: DecodeGraphs,
    pub side: Vec<usize>,
    pub compare: bool,
    enabled: bool,
    pub active: bool,
    slots: Vec<Ptr>,
    counts: Vec<u32>,
    pub steps: usize,
    hits: usize,
    total: usize,
    loaded: usize,
    end: usize,
    pending: Option<std::thread::JoinHandle<Duration>>,
    ready_at: usize,
    setup: Duration,
}
impl Hot {
    pub fn new(table: Ptr, cpu: usize, enabled: bool, compare: bool) -> Self {
        Self {
            table,
            enabled,
            compare,
            active: false,
            graphs: vec![],
            side: vec![],
            slots: vec![0; cpu * 256],
            counts: vec![0; cpu * 256],
            steps: 0,
            hits: 0,
            total: 0,
            loaded: 0,
            end: 0,
            pending: None,
            ready_at: 0,
            setup: Duration::ZERO,
        }
    }
    pub fn ready(&self) -> bool {
        self.ready_at != 0
    }
    pub fn finish(&mut self) {
        if let Some(handle) = self.pending.take() {
            self.setup = handle.join().expect("expert upload failed");
            self.ready_at = self.steps;
        }
    }
    pub fn observe(&mut self, layer: usize, output: &[f32; 2064]) -> u8 {
        let mut mask = 0u8;
        for (h, &v) in output[2048..2056].iter().enumerate() {
            let idx = layer * 256 + v as usize;
            if self.steps < LEARN {
                self.counts[idx] += 1;
            } else if self.ready_at != 0 && self.slots[idx] != 0 {
                mask |= 1 << h;
            }
        }
        self.total += 8;
        self.hits += mask.count_ones() as usize;
        mask
    }
}
impl Engine {
    pub fn start_decode(&mut self, pos: usize, n: usize, old: bool) {
        let hot = &mut self.hot;
        hot.finish();
        hot.ready_at = 0;
        hot.active = false;
        if !hot.enabled || old {
            return;
        }
        hot.end = pos + n;
        assert!(hot.end <= self.ctx);
        hot.active = n >= 64 && self.batch >= 192;
        hot.steps = 0;
        hot.hits = 0;
        hot.loaded = 0;
        hot.total = 0;
        hot.setup = Duration::ZERO;
        hot.counts.fill(0);
        hot.slots.fill(0);
    }
    pub fn cache_report(&self) {
        let h = &self.hot;
        if !h.active || h.steps == 0 {
            return;
        }
        let bytes: usize = self
            .graphs
            .iter()
            .filter_map(|(_, t)| t.as_ref())
            .flatten()
            .map(|t| t.len / 256 * 8)
            .sum();
        let left = bytes * h.steps - EXPERT * h.hits;
        eprintln!(
            "expert cache {} slots, {:.3}s fill, {} of {} hits, {:.2} to {:.2} MiB CPU weights/token, ready after {} steps",
            h.loaded, h.setup.as_secs_f64(), h.hits, h.total, bytes as f64/1048576.,
            left as f64/1048576./h.steps as f64, h.ready_at
        );
    }
    pub(super) fn prepare_hot(&mut self) {
        let hot = &mut self.hot;
        if hot.pending.as_ref().is_some_and(|h| h.is_finished()) {
            hot.finish();
        }
        if hot.steps != LEARN {
            return;
        }
        let mut copies = vec![];
        let mut order: Vec<usize> = (0..hot.counts.len())
            .filter(|&idx| hot.counts[idx] > 0)
            .collect();
        order.sort_unstable_by_key(|&i| (std::cmp::Reverse(hot.counts[i]), i));
        // The cache only lives for this reply. Reserve the entire requested
        // generation range in every KV layer before borrowing the unused tail.
        let mut available = slots(
            self.scratch,
            prefill::bytes(self.batch, self.ctx),
            self.cache,
            self.ctx,
            hot.end,
        );
        for idx in order {
            let [gate, up, _] = self.graphs[idx / 256].1.unwrap();
            if gate.kind != 12 || up.kind != 12 {
                continue;
            }
            let Some(p) = available.next() else { break };
            let offset = idx % 256 * (EXPERT / 2);
            for (j, t) in [gate, up].into_iter().enumerate() {
                copies.push((p + (j * EXPERT / 2) as u64, t.start + offset));
            }
            hot.slots[idx] = p;
            hot.loaded += 1;
        }
        // Use the original graphs until every weight and the table itself
        // have been copied. The background thread holds its own map reference.
        let pointers: Vec<u8> = hot.slots.iter().flat_map(|x| x.to_le_bytes()).collect();
        let ctx = self.gpu.context();
        let map = self.model.map.clone();
        let table = hot.table;
        hot.pending = Some(std::thread::spawn(move || {
            let now = Instant::now();
            let stream = crate::gpu::UploadStream::new(ctx);
            copies.sort_unstable_by_key(|&(_, offset)| offset);
            for (dst, offset) in copies {
                stream.copy(dst, &map.bytes()[offset..offset + EXPERT / 2]);
            }
            stream.copy(table, &pointers);
            now.elapsed()
        }));
    }
}
impl Drop for Hot {
    fn drop(&mut self) {
        if let Some(h) = self.pending.take() {
            let _ = h.join();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_respects_workspace_and_all_live_positions() {
        let cache = 1u64 << 34;
        let bytes = prefill::bytes(5120, 102400);
        let workspace = bytes / EXPERT;
        assert_eq!(workspace, 742);
        for ctx in [8192, 102400, 131072] {
            for end in [0, ctx / 2, ctx - 577, ctx - 576, ctx - 575, ctx] {
                let addr: Vec<_> = slots(0, bytes, cache, ctx, end).collect();
                assert_eq!(addr.len(), (workspace + 10 * ((ctx - end) / 576)).min(1536));
                assert!(addr.windows(2).all(|p| p[0] + EXPERT as Ptr <= p[1]));
                for &p in &addr[..workspace] {
                    assert!(p + EXPERT as Ptr <= bytes as Ptr);
                }
                for &p in &addr[workspace..] {
                    let offset = (p - cache) as usize;
                    let stride = ctx * 2048;
                    assert!(offset / stride < 10);
                    assert!(offset % stride >= end * 2048);
                    assert!(offset % stride + EXPERT <= stride);
                }
            }
        }
    }
}
