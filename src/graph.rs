use crate::error::VdbError;
use crate::types::{DistanceMetric, l2_distance, cosine_similarity, dot_product};
use std::collections::{HashMap, HashSet, BinaryHeap};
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

#[derive(Debug, Clone)]
pub struct HnswNode {
    pub id: u64,
    pub vector: Vec<f32>,
    pub level: usize,
    pub neighbors: Vec<Vec<u64>>, // neighbors per level
}

#[derive(Clone)]
struct Candidate {
    id: u64,
    distance: f32,
}

impl PartialEq for Candidate {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance && self.id == other.id
    }
}
impl Eq for Candidate {}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        other.distance.total_cmp(&self.distance)
            .then_with(|| other.id.cmp(&self.id))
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
    pub nodes: HashMap<u64, HnswNode>,
    pub entry_point: Option<u64>,
    pub max_level: usize,
}

impl HnswGraph {
    pub fn new(config: HnswConfig) -> Self {
        Self {
            config,
            nodes: HashMap::new(),
            entry_point: None,
            max_level: 0,
        }
    }

    pub fn distance(&self, a: &[f32], b: &[f32], metric: DistanceMetric) -> Result<f32, VdbError> {
        match metric {
            DistanceMetric::L2 => l2_distance(a, b),
            DistanceMetric::Cosine => Ok(1.0 - cosine_similarity(a, b)?),
            DistanceMetric::DotProduct => Ok(-dot_product(a, b)?),
        }
    }

    pub fn verify_link_consistency(&self) -> bool {
        for (&u_id, u_node) in &self.nodes {
            for (level, neighbors) in u_node.neighbors.iter().enumerate() {
                for &v_id in neighbors {
                    if let Some(v_node) = self.nodes.get(&v_id) {
                        if level < v_node.neighbors.len() {
                            if !v_node.neighbors[level].contains(&u_id) {
                                return false;
                            }
                        } else {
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

    pub fn insert(&mut self, id: u64, vector: Vec<f32>, metric: DistanceMetric) -> Result<(), VdbError> {
        if self.nodes.contains_key(&id) {
            return Err(VdbError::DuplicateId(id));
        }

        let level = self.generate_random_level(id);
        let mut neighbors = vec![Vec::new(); level + 1];

        if let Some(ep) = self.entry_point {
            let mut curr_obj = ep;
            let mut curr_dist = self.distance(&vector, &self.nodes[&curr_obj].vector, metric)?;
            let max_l = self.max_level;

            if max_l > level {
                let mut current_level = max_l;
                while current_level > level {
                    let mut changed = true;
                    while changed {
                        changed = false;
                        if let Some(node) = self.nodes.get(&curr_obj) {
                            if current_level < node.neighbors.len() {
                                for &neighbor in &node.neighbors[current_level] {
                                    if let Some(n_node) = self.nodes.get(&neighbor) {
                                        let d = self.distance(&vector, &n_node.vector, metric)?;
                                        if d < curr_dist {
                                            curr_dist = d;
                                            curr_obj = neighbor;
                                            changed = true;
                                        }
                                    }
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
                let selected_neighbors: Vec<u64> = w.iter().take(m_max).map(|c| c.id).collect();
                
                neighbors[current_level] = selected_neighbors.clone();

                for &n_id in &selected_neighbors {
                    let mut should_prune = false;
                    let mut newly_added = false;
                    if let Some(n_node) = self.nodes.get_mut(&n_id) {
                        if current_level < n_node.neighbors.len() {
                            if !n_node.neighbors[current_level].contains(&id) {
                                n_node.neighbors[current_level].push(id);
                                newly_added = true;
                            }
                            if n_node.neighbors[current_level].len() > m_max {
                                should_prune = true;
                            }
                        }
                    }

                    if should_prune {
                        let query_v = self.nodes[&n_id].vector.clone();
                        let n_list = std::mem::take(&mut self.nodes.get_mut(&n_id).unwrap().neighbors[current_level]);
                        let mut neighbor_distances: Vec<(u64, f32)> = n_list.iter()
                            .map(|&nid| {
                                let v = if nid == id {
                                    &vector
                                } else {
                                    &self.nodes[&nid].vector
                                };
                                let d = match metric {
                                    DistanceMetric::L2 => l2_distance(&query_v, v).unwrap_or(0.0),
                                    DistanceMetric::Cosine => 1.0 - cosine_similarity(&query_v, v).unwrap_or(0.0),
                                    DistanceMetric::DotProduct => -dot_product(&query_v, v).unwrap_or(0.0),
                                };
                                (nid, d)
                            })
                            .collect();
                        neighbor_distances.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                        let mut sorted_list: Vec<u64> = neighbor_distances.into_iter().map(|(nid, _)| nid).collect();
                        sorted_list.truncate(m_max);
                        if newly_added && !sorted_list.contains(&id) {
                            if sorted_list.len() >= m_max {
                                sorted_list.pop();
                            }
                            sorted_list.push(id);
                        }
                        self.nodes.get_mut(&n_id).unwrap().neighbors[current_level] = sorted_list;
                    }
                }

                curr_obj = w.first().map(|c| c.id).unwrap_or(curr_obj);

                if current_level == 0 {
                    break;
                }
                current_level -= 1;
            }

            if level > max_l {
                self.max_level = level;
                self.entry_point = Some(id);
            }
        } else {
            self.entry_point = Some(id);
            self.max_level = level;
        }

        let node = HnswNode {
            id,
            vector,
            level,
            neighbors,
        };
        self.nodes.insert(id, node);
        Ok(())
    }

    /// Updates an existing node's vector in place or inserts a new node.
    ///
    /// In-place updates keep existing HNSW neighbor links, which can cause recall
    /// drift if a vector moves far in embedding space until the next `compact()`.
    pub fn upsert(&mut self, id: u64, vector: Vec<f32>, metric: DistanceMetric) -> Result<(), VdbError> {
        if let Some(node) = self.nodes.get_mut(&id) {
            node.vector = vector;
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
        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return Ok(Vec::new()),
        };

        let mut curr_obj = ep;
        let mut curr_dist = self.distance(query, &self.nodes[&curr_obj].vector, metric)?;
        let max_l = self.max_level;

        let mut current_level = max_l;
        while current_level > 0 {
            let mut changed = true;
            while changed {
                changed = false;
                if let Some(node) = self.nodes.get(&curr_obj) {
                    if current_level < node.neighbors.len() {
                        for &neighbor in &node.neighbors[current_level] {
                            if let Some(n_node) = self.nodes.get(&neighbor) {
                                let d = self.distance(query, &n_node.vector, metric)?;
                                if d < curr_dist {
                                    curr_dist = d;
                                    curr_obj = neighbor;
                                    changed = true;
                                }
                            }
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
            .filter(|c| predicate(c.id))
            .take(k)
            .map(|c| (c.id, c.distance))
            .collect();
        results.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Ok(results)
    }

    fn search_layer(&self, query: &[f32], enter_points: &[u64], ef: usize, level: usize, metric: DistanceMetric) -> Result<Vec<Candidate>, VdbError> {
        let mut visited = HashSet::with_capacity(ef * 2);
        let mut v = BinaryHeap::with_capacity(ef);
        let mut c_list = Vec::with_capacity(ef + 1);

        for &ep in enter_points {
            visited.insert(ep);
            if let Some(node) = self.nodes.get(&ep) {
                let d = self.distance(query, &node.vector, metric)?;
                let candidate = Candidate { id: ep, distance: d };
                v.push(candidate.clone());
                c_list.push(candidate);
            }
        }
        c_list.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.id.cmp(&b.id)));

        while !v.is_empty() {
            let curr = v.pop().unwrap();
            let farthest = c_list.last().unwrap();

            if curr.distance > farthest.distance && c_list.len() >= ef {
                break;
            }

            if let Some(node) = self.nodes.get(&curr.id) {
                if level < node.neighbors.len() {
                    for &neighbor in &node.neighbors[level] {
                        if !visited.contains(&neighbor) {
                            visited.insert(neighbor);
                            if let Some(n_node) = self.nodes.get(&neighbor) {
                                let d = self.distance(query, &n_node.vector, metric)?;
                                let farthest_c = c_list.last().unwrap();
                                if d < farthest_c.distance || c_list.len() < ef {
                                    let candidate = Candidate { id: neighbor, distance: d };
                                    v.push(candidate.clone());
                                    c_list.push(candidate);
                                    c_list.sort_by(|a, b| a.distance.total_cmp(&b.distance).then_with(|| a.id.cmp(&b.id)));
                                    if c_list.len() > ef {
                                        c_list.truncate(ef);
                                    }
                                }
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
