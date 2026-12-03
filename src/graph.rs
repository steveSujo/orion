use crate::error::VdbError;
use crate::types::{DistanceMetric, l2_distance, cosine_similarity, dot_product, validate_finite};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::cmp::Ordering;

#[derive(Debug, Clone)]
pub struct HnswConfig {
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub ml: f64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        let m = 16;
        Self {
            m,
            m0: 32,
            ef_construction: 100,
            ef_search: 64,
            ml: 1.0 / (m as f64).ln(),
        }
    }
}

/// Options controlling bulk cold-build of an [`HnswGraph`] or `VectorDatabase`.
#[derive(Debug, Clone, Copy)]
pub struct BuildOptions {
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub metric: DistanceMetric,
    pub node_id: Option<u64>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        let cfg = HnswConfig::default();
        Self {
            m: cfg.m,
            m0: cfg.m0,
            ef_construction: cfg.ef_construction,
            ef_search: cfg.ef_search,
            metric: DistanceMetric::L2,
            node_id: None,
        }
    }
}

impl BuildOptions {
    pub fn to_hnsw_config(&self) -> HnswConfig {
        let m = self.m.max(2);
        HnswConfig {
            m,
            m0: self.m0.max(m),
            ef_construction: self.ef_construction,
            ef_search: self.ef_search,
            ml: 1.0 / (m as f64).ln(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HnswNode {
    pub id: u64,
    pub vector: Vec<f32>,
    pub level: usize,
    pub neighbors: Vec<Vec<usize>>,
}

#[derive(Debug, Clone)]
struct Candidate {
    slot: usize,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance && self.slot == other.slot
    }
}
impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.distance.total_cmp(&self.distance).then_with(|| other.slot.cmp(&self.slot))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Debug, Clone)]
pub struct HnswGraph {
    pub config: HnswConfig,
    pub nodes: Vec<HnswNode>,
    pub id_to_slot: BTreeMap<u64, usize>,
    pub entry_point: Option<usize>,
    pub max_level: usize,
}

impl HnswGraph {
    pub fn new(config: HnswConfig) -> Self {
        Self {
            config,
            nodes: Vec::new(),
            id_to_slot: BTreeMap::new(),
            entry_point: None,
            max_level: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn distance(&self, a: &[f32], b: &[f32], metric: DistanceMetric) -> Result<f32, VdbError> {
        match metric {
            DistanceMetric::L2 => l2_distance(a, b),
            DistanceMetric::Cosine => Ok(1.0 - cosine_similarity(a, b)?),
            DistanceMetric::DotProduct => Ok(-dot_product(a, b)?),
        }
    }

    pub fn verify_link_consistency(&self) -> bool {
        for (u_slot, u_node) in self.nodes.iter().enumerate() {
            for (level, nbrs) in u_node.neighbors.iter().enumerate() {
                for &v_slot in nbrs {
                    if let Some(v_node) = self.nodes.get(v_slot) {
                        if level >= v_node.neighbors.len() || !v_node.neighbors[level].contains(&u_slot) {
                            return false;
                        }
                    } else {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn insert_slice(&mut self, id: u64, vector: &[f32], metric: DistanceMetric) -> Result<(), VdbError> {
        validate_finite(vector)?;
        self.insert(id, vector.to_vec(), metric)
    }

    pub fn upsert_slice(&mut self, id: u64, vector: &[f32], metric: DistanceMetric) -> Result<(), VdbError> {
        validate_finite(vector)?;
        self.upsert(id, vector.to_vec(), metric)
    }

    pub fn build_bulk(entries: &[(u64, &[f32])], opts: BuildOptions) -> Result<Self, VdbError> {
        if entries.is_empty() {
            return Err(VdbError::InvalidParameter(
                "Cannot build_bulk from empty entries".to_string(),
            ));
        }
        let mut graph = Self::new(opts.to_hnsw_config());
        graph.insert_batch(entries, opts.metric)?;
        Ok(graph)
    }

    pub fn insert_batch(&mut self, items: &[(u64, &[f32])], metric: DistanceMetric) -> Result<(), VdbError> {
        if items.is_empty() {
            return Ok(());
        }
        let expected_dim = self
            .nodes
            .first()
            .map(|n| n.vector.len())
            .unwrap_or(items[0].1.len());

        let mut seen_ids = BTreeSet::new();
        for &(id, slice) in items {
            validate_finite(slice)?;
            if slice.len() != expected_dim {
                return Err(VdbError::DimensionMismatch {
                    expected: expected_dim,
                    found: slice.len(),
                });
            }
            if self.id_to_slot.contains_key(&id) || !seen_ids.insert(id) {
                return Err(VdbError::DuplicateId(id));
            }
        }

        self.nodes.reserve(items.len());
        for &(id, slice) in items {
            self.insert(id, slice.to_vec(), metric)?;
        }
        Ok(())
    }

    pub fn insert(&mut self, id: u64, vector: Vec<f32>, metric: DistanceMetric) -> Result<(), VdbError> {
        validate_finite(&vector)?;
        if self.id_to_slot.contains_key(&id) {
            return Err(VdbError::DuplicateId(id));
        }

        let new_slot = self.nodes.len();
        let level = self.generate_random_level(id);
        let mut neighbors = vec![Vec::new(); level + 1];

        if let Some(ep) = self.entry_point {
            let mut curr_obj = ep;
            let mut curr_dist = self.distance(&vector, &self.nodes[curr_obj].vector, metric)?;
            let max_l = self.max_level;

            if max_l > level {
                let mut current_level = max_l;
                loop {
                    let mut changed = true;
                    while changed {
                        changed = false;
                        let scan_obj = curr_obj;
                        if current_level < self.nodes[scan_obj].neighbors.len() {
                            for i in 0..self.nodes[scan_obj].neighbors[current_level].len() {
                                let neighbor = self.nodes[scan_obj].neighbors[current_level][i];
                                let d = self.distance(&vector, &self.nodes[neighbor].vector, metric)?;
                                if d < curr_dist {
                                    curr_dist = d;
                                    curr_obj = neighbor;
                                    changed = true;
                                }
                            }
                        }
                    }
                    if current_level == 0 {
                        break;
                    }
                    current_level -= 1;
                }
            }

            let insert_level = std::cmp::min(level, max_l);
            let mut current_level = insert_level;
            loop {
                let w = self.search_layer(&vector, &[curr_obj], self.config.ef_construction, current_level, metric)?;
                let m_max = if current_level == 0 { self.config.m0 } else { self.config.m };
                let selected_neighbors: Vec<usize> = w.iter().take(m_max).map(|c| c.slot).collect();

                neighbors[current_level] = selected_neighbors.clone();

                for &n_slot in &selected_neighbors {
                    let mut should_prune = false;
                    let mut newly_added = false;
                    if let Some(n_node) = self.nodes.get_mut(n_slot) {
                        if current_level < n_node.neighbors.len() {
                            if !n_node.neighbors[current_level].contains(&new_slot) {
                                n_node.neighbors[current_level].push(new_slot);
                                newly_added = true;
                            }
                            if n_node.neighbors[current_level].len() > m_max {
                                should_prune = true;
                            }
                        }
                    }

                    if should_prune {
                        let query_v = self.nodes[n_slot].vector.clone();
                        let n_list = std::mem::take(&mut self.nodes[n_slot].neighbors[current_level]);
                        let mut neighbor_distances: Vec<(usize, f32)> = n_list.iter()
                            .map(|&nslot| {
                                let v = if nslot == new_slot {
                                    &vector
                                } else {
                                    &self.nodes[nslot].vector
                                };
                                let d = match metric {
                                    DistanceMetric::L2 => l2_distance(&query_v, v).unwrap_or(0.0),
                                    DistanceMetric::Cosine => 1.0 - cosine_similarity(&query_v, v).unwrap_or(0.0),
                                    DistanceMetric::DotProduct => -dot_product(&query_v, v).unwrap_or(0.0),
                                };
                                (nslot, d)
                            })
                            .collect();
                        neighbor_distances.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                        let mut sorted_list: Vec<usize> = neighbor_distances.into_iter().map(|(nslot, _)| nslot).collect();
                        sorted_list.truncate(m_max);
                        if newly_added && !sorted_list.contains(&new_slot) {
                            if sorted_list.len() >= m_max {
                                sorted_list.pop();
                            }
                            sorted_list.push(new_slot);
                        }
                        for &dropped in &n_list {
                            if dropped != new_slot && !sorted_list.contains(&dropped) {
                                if let Some(d_node) = self.nodes.get_mut(dropped) {
                                    if current_level < d_node.neighbors.len() {
                                        d_node.neighbors[current_level].retain(|&x| x != n_slot);
                                    }
                                }
                            }
                        }
                        self.nodes[n_slot].neighbors[current_level] = sorted_list;
                    }
                }

                curr_obj = w.first().map(|c| c.slot).unwrap_or(curr_obj);

                if current_level == 0 {
                    break;
                }
                current_level -= 1;
            }

            if level > max_l {
                self.max_level = level;
                self.entry_point = Some(new_slot);
            }
        } else {
            self.entry_point = Some(new_slot);
            self.max_level = level;
        }

        let node = HnswNode {
            id,
            vector,
            level,
            neighbors,
        };
        self.nodes.push(node);
        self.id_to_slot.insert(id, new_slot);
        Ok(())
    }

    /// Updates an existing node's vector in place or inserts a new node.
    ///
    /// In-place updates keep existing HNSW neighbor links, which can cause recall
    /// drift if a vector moves far in embedding space until the next `compact()`.
    pub fn upsert(&mut self, id: u64, vector: Vec<f32>, metric: DistanceMetric) -> Result<(), VdbError> {
        validate_finite(&vector)?;
        if let Some(&slot) = self.id_to_slot.get(&id) {
            self.nodes[slot].vector = vector;
            return Ok(());
        }
        self.insert(id, vector, metric)
    }

    pub fn search(&self, query: &[f32], k: usize, metric: DistanceMetric) -> Result<Vec<(u64, f32)>, VdbError> {
        self.search_with_filter(query, k, metric, |_| true)
    }

    pub fn search_with_filter<F>(
        &self,
        query: &[f32],
        k: usize,
        metric: DistanceMetric,
        predicate: F,
    ) -> Result<Vec<(u64, f32)>, VdbError>
    where
        F: Fn(u64) -> bool,
    {
        validate_finite(query)?;
        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return Ok(Vec::new()),
        };

        let mut curr_obj = ep;
        let mut curr_dist = self.distance(query, &self.nodes[curr_obj].vector, metric)?;
        let max_l = self.max_level;

        let mut current_level = max_l;
        while current_level > 0 {
            let mut changed = true;
            while changed {
                changed = false;
                let node = &self.nodes[curr_obj];
                if current_level < node.neighbors.len() {
                    for &neighbor in &node.neighbors[current_level] {
                        let d = self.distance(query, &self.nodes[neighbor].vector, metric)?;
                        if d < curr_dist {
                            curr_dist = d;
                            curr_obj = neighbor;
                            changed = true;
                        }
                    }
                }
            }
            current_level -= 1;
        }

        let ef = std::cmp::max(k.saturating_mul(4), self.config.ef_search);
        let w = self.search_layer(query, &[curr_obj], ef, 0, metric)?;
        let mut results: Vec<(u64, f32)> = w
            .into_iter()
            .filter_map(|c| {
                let id = self.nodes[c.slot].id;
                if predicate(id) {
                    Some((id, c.distance))
                } else {
                    None
                }
            })
            .take(k)
            .collect();
        results.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Ok(results)
    }

    fn search_layer(&self, query: &[f32], enter_points: &[usize], ef: usize, level: usize, metric: DistanceMetric) -> Result<Vec<Candidate>, VdbError> {
        let mut visited = vec![false; self.nodes.len()];
        let mut v = BinaryHeap::with_capacity(ef);
        let mut c_list = Vec::with_capacity(ef + 1);

        for &ep in enter_points {
            if ep < self.nodes.len() && !visited[ep] {
                visited[ep] = true;
                let d = self.distance(query, &self.nodes[ep].vector, metric)?;
                let candidate = Candidate { slot: ep, distance: d };
                v.push(candidate.clone());
                c_list.push(candidate);
            }
        }
        c_list.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.slot.cmp(&b.slot)));

        while let Some(curr) = v.pop() {
            let farthest = c_list.last().unwrap();

            if curr.distance > farthest.distance && c_list.len() >= ef {
                break;
            }

            let node = &self.nodes[curr.slot];
            if level < node.neighbors.len() {
                for &neighbor in &node.neighbors[level] {
                    if neighbor < visited.len() && !visited[neighbor] {
                        visited[neighbor] = true;
                        let d = self.distance(query, &self.nodes[neighbor].vector, metric)?;
                        let farthest_c = c_list.last().unwrap();
                        if d < farthest_c.distance || c_list.len() < ef {
                            let candidate = Candidate { slot: neighbor, distance: d };
                            v.push(candidate.clone());
                            // Insert in sorted order (O(ef) vs full sort_by on every neighbor).
                            let pos = c_list.partition_point(|x| {
                                x.distance.total_cmp(&candidate.distance) == Ordering::Less
                                    || (x.distance.total_cmp(&candidate.distance) == Ordering::Equal
                                        && x.slot < candidate.slot)
                            });
                            c_list.insert(pos, candidate);
                            if c_list.len() > ef {
                                c_list.truncate(ef);
                            }
                        }
                    }
                }
            }
        }

        Ok(c_list)
    }

    fn generate_random_level(&self, id: u64) -> usize {
        // Deterministic SplitMix64 mixing on (id ^ nodes.len()) so level assignment needs no external RNG.
        let mut z = id
            .wrapping_add((self.nodes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        let r = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let r = if r == 0.0 { 1.0 } else { r };
        (-r.ln() * self.config.ml).floor() as usize
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(4)]
    fn kani_hnsw_filter_all_rejected() {
        let mut config = HnswConfig::default();
        config.ef_search = 1;
        let graph = HnswGraph {
            config,
            nodes: vec![HnswNode {
                id: 1,
                vector: vec![0.0, 0.0],
                level: 0,
                neighbors: vec![vec![]],
            }],
            id_to_slot: BTreeMap::new(),
            entry_point: Some(0),
            max_level: 0,
        };
        let q: [f32; 2] = kani::any();
        kani::assume(q[0].is_finite() && q[1].is_finite());
        kani::assume(q[0].abs() <= 1000.0 && q[1].abs() <= 1000.0);
        let hits = graph.search_with_filter(&q, 1, DistanceMetric::L2, |_| false).unwrap();
        assert!(hits.is_empty());
    }
}
