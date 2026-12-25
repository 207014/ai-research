use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Lambda {
    Endpoint,
    Factor {
        arity: usize,
        endpoints: Vec<u64>,
        table: Vec<f64>,
        mobius: Vec<f64>,
        full_arity_coefficient: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorState {
    pub nodes: Vec<u64>,
    pub edges: Vec<Edge>,
    pub lambda: BTreeMap<u64, Lambda>,
}

impl FactorState {
    pub fn factors(&self) -> Vec<u64> {
        self.lambda
            .iter()
            .filter_map(|(id, value)| matches!(value, Lambda::Factor { .. }).then_some(*id))
            .collect()
    }
}

fn popcount(mut value: u64) -> u32 {
    let mut count = 0;
    while value != 0 {
        count += value & 1;
        value >>= 1;
    }
    count as u32
}

pub fn mobius_transform(table: &[f64], variables: usize) -> Result<Vec<f64>, String> {
    let size = 1_usize
        .checked_shl(variables as u32)
        .ok_or_else(|| "factor table is too large".to_string())?;
    if table.len() != size {
        return Err("factor table length must equal 2^variables".into());
    }
    let mut coefficients = vec![0.0; size];
    for subset in 0..size {
        let mut total = 0.0;
        let mut current = subset as isize;
        loop {
            let term = current as usize;
            let sign = if (popcount((subset ^ term) as u64) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            total += sign * table[term];
            if current == 0 {
                break;
            }
            current = (current - 1) & subset as isize;
        }
        coefficients[subset] = total;
    }
    Ok(coefficients)
}

pub fn mobius_reconstruct(coefficients: &[f64], variables: usize) -> Result<Vec<f64>, String> {
    let size = 1_usize
        .checked_shl(variables as u32)
        .ok_or_else(|| "factor table is too large".to_string())?;
    if coefficients.len() != size {
        return Err("coefficient length must equal 2^variables".into());
    }
    let mut table = vec![0.0; size];
    for mask in 0..size {
        let mut total = 0.0;
        let mut current = mask as isize;
        loop {
            total += coefficients[current as usize];
            if current == 0 {
                break;
            }
            current = (current - 1) & mask as isize;
        }
        table[mask] = total;
    }
    Ok(table)
}

pub fn factor_encode(variables: &[u64], table: &[f64]) -> Result<FactorState, String> {
    if variables.is_empty() {
        return Err("factor variables must not be empty".into());
    }
    let mut endpoints = variables.to_vec();
    endpoints.sort_unstable();
    if endpoints.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("factor variables must be unique".into());
    }
    if !table.iter().all(|value| value.is_finite()) {
        return Err("factor table must contain finite values".into());
    }
    let arity = endpoints.len();
    let mobius = mobius_transform(table, arity)?;
    let rebuilt = mobius_reconstruct(&mobius, arity)?;
    if rebuilt != *table {
        return Err("Möbius reconstruction mismatch".into());
    }
    let factor_id = endpoints
        .last()
        .copied()
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| "factor id overflow".to_string())?;
    let mut lambda = BTreeMap::new();
    for endpoint in &endpoints {
        lambda.insert(*endpoint, Lambda::Endpoint);
    }
    lambda.insert(
        factor_id,
        Lambda::Factor {
            arity,
            endpoints: endpoints.clone(),
            table: table.to_vec(),
            full_arity_coefficient: mobius[mobius.len() - 1],
            mobius,
        },
    );
    let mut nodes = endpoints.clone();
    nodes.push(factor_id);
    let edges = endpoints
        .into_iter()
        .map(|from| Edge { from, to: factor_id })
        .collect();
    Ok(FactorState {
        nodes,
        edges,
        lambda,
    })
}

pub fn elias_gamma_bits(value: u64) -> u64 {
    if value == 0 {
        return 1;
    }
    let floor_log = 63 - value.leading_zeros() as u64;
    2 * floor_log + 1
}

pub fn mdl_code_length(parameter_count: usize) -> Result<u64, String> {
    u64::try_from(parameter_count)
        .ok()
        .and_then(|value| value.checked_mul(32))
        .ok_or_else(|| "parameter code length overflow".to_string())
}

#[derive(Clone, Debug, PartialEq)]
pub struct SparseRoute {
    pub active: Vec<usize>,
    pub inactive: Vec<usize>,
    pub weights: Vec<f64>,
}

pub fn sparse_route(scores: &[f64], k: usize) -> Result<SparseRoute, String> {
    if scores.is_empty() {
        return Err("scores must not be empty".into());
    }
    if !scores.iter().all(|value| value.is_finite()) {
        return Err("scores must be finite".into());
    }
    if k == 0 || k > scores.len() {
        return Err("k must be between 1 and the number of scores".into());
    }
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then_with(|| left.cmp(right))
    });
    let active = order[..k].to_vec();
    let inactive = order[k..].to_vec();
    let maximum = active
        .iter()
        .map(|index| scores[*index])
        .fold(f64::NEG_INFINITY, f64::max);
    let mut weights = vec![0.0; scores.len()];
    let mut sum = 0.0;
    for index in &active {
        let weight = (scores[*index] - maximum).exp();
        weights[*index] = weight;
        sum += weight;
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    Ok(SparseRoute {
        active,
        inactive,
        weights,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BindingDecision {
    Commit,
    Rollback,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BindingGate {
    pub shared_bits: f64,
    pub flat_bits: f64,
    pub delta_bits: f64,
    pub decision: BindingDecision,
}

pub fn binding_mdl_gate(shared_bits: f64, flat_bits: f64) -> Result<BindingGate, String> {
    if !shared_bits.is_finite() || !flat_bits.is_finite() {
        return Err("binding code lengths must be finite".into());
    }
    let decision = if shared_bits < flat_bits {
        BindingDecision::Commit
    } else {
        BindingDecision::Rollback
    };
    Ok(BindingGate {
        shared_bits,
        flat_bits,
        delta_bits: flat_bits - shared_bits,
        decision,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xor3_table() -> Vec<f64> {
        (0..8).map(|mask| (popcount(mask) & 1) as f64).collect()
    }

    #[test]
    fn factor_encode_reconstructs_xor3_and_keeps_graph_shape() {
        let table = xor3_table();
        let state = factor_encode(&[3, 1, 2], &table).unwrap();
        assert_eq!(state.nodes, vec![1, 2, 3, 4]);
        assert_eq!(state.edges.len(), 3);
        assert_eq!(state.factors(), vec![4]);
        let Lambda::Factor {
            arity,
            endpoints,
            mobius,
            full_arity_coefficient,
            ..
        } = &state.lambda[&4]
        else {
            panic!("factor lambda missing");
        };
        assert_eq!(*arity, 3);
        assert_eq!(endpoints, &vec![1, 2, 3]);
        assert_eq!(mobius_reconstruct(mobius, 3).unwrap(), table);
        assert_eq!(*full_arity_coefficient, 4.0);
    }

    #[test]
    fn pairwise_basis_has_zero_third_order_coefficient() {
        let table = (0..8)
            .map(|mask| {
                let x = mask & 1;
                let y = (mask >> 1) & 1;
                (x ^ y) as f64
            })
            .collect::<Vec<_>>();
        let coefficients = mobius_transform(&table, 3).unwrap();
        assert_eq!(coefficients[7], 0.0);
    }

    #[test]
    fn mdl_code_length_uses_uniform_float32_prior() {
        assert_eq!(mdl_code_length(1000).unwrap(), 32_000);
        assert_eq!(mdl_code_length(0).unwrap(), 0);
    }

    #[test]
    fn sparse_route_activates_only_top_k() {
        let scores = [0.0, 7.0, 3.0, 5.0, 1.0, 6.0, 2.0, 4.0];
        let route = sparse_route(&scores, 2).unwrap();
        assert_eq!(route.active, vec![1, 5]);
        assert_eq!(route.inactive, vec![3, 7, 2, 6, 4, 0]);
        assert!(route.inactive.iter().all(|index| route.weights[*index] == 0.0));
        assert!((route.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn binding_gate_commits_only_strict_code_length_reduction() {
        assert_eq!(
            binding_mdl_gate(42.7, 128.0).unwrap().decision,
            BindingDecision::Commit
        );
        assert_eq!(
            binding_mdl_gate(151.9, 128.0).unwrap().decision,
            BindingDecision::Rollback
        );
        assert_eq!(
            binding_mdl_gate(128.0, 128.0).unwrap().decision,
            BindingDecision::Rollback
        );
    }

    #[test]
    fn elias_gamma_matches_known_values() {
        assert_eq!(elias_gamma_bits(1), 1);
        assert_eq!(elias_gamma_bits(2), 3);
        assert_eq!(elias_gamma_bits(3), 3);
        assert_eq!(elias_gamma_bits(4), 5);
    }
}
