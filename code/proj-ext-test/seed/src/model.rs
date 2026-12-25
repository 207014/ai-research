use std::collections::HashSet;
use std::fmt;

use crate::config::{Config, ConfigError, Rng};
use crate::credit::{GradientGroups, WindowBuffers};
use crate::graph::{InputContact, ReadoutContact, RecurrentEdge, SparseGraph};
use crate::scheduler::{initial_next_due, Scheduler};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutputKind {
    Logistic,
    Linear,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CellProgram {
    pub target_rate: f64,
    pub plasticity_gain: f64,
    pub split_probability: f64,
    pub trace_decay: f64,
    pub threshold_mutation: f64,
    pub energy_recovery: f64,
    pub fire_cost: f64,
    pub plasticity_cost: f64,
    pub split_cost: f64,
}

impl CellProgram {
    fn birth(config: &Config, rng: &mut Rng) -> Self {
        let gain = rng.range(0.8, 1.2);
        Self {
            target_rate: rng.range(0.02, 0.20),
            plasticity_gain: gain,
            split_probability: rng.range(0.001, 0.02),
            trace_decay: (config.trace_decay + rng.range(-0.005, 0.005)).clamp(0.0, 1.0),
            threshold_mutation: rng.range(0.001, 0.02),
            energy_recovery: config.energy.recovery_rate * gain,
            fire_cost: config.energy.fire_cost * gain,
            plasticity_cost: config.energy.plasticity_cost * gain,
            split_cost: config.energy.split_cost * gain,
        }
    }

    pub fn is_finite(&self) -> bool {
        self.target_rate.is_finite()
            && self.plasticity_gain.is_finite()
            && self.split_probability.is_finite()
            && self.trace_decay.is_finite()
            && self.threshold_mutation.is_finite()
            && self.energy_recovery.is_finite()
            && self.fire_cost.is_finite()
            && self.plasticity_cost.is_finite()
            && self.split_cost.is_finite()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    pub id: u32,
    pub h: f64,
    pub b: f64,
    pub theta: f64,
    pub rho: u32,
    pub phase: f64,
    pub next_due: u64,
    pub program: CellProgram,
    pub age: u64,
    pub energy: f64,
    pub energy_last_update: u64,
    pub eligibility_last_update: u64,
    pub surprise_ema: f64,
    pub credit_ema: f64,
    pub memory: f64,
    /// Persistent delayed consequence; protected from apoptosis while nonzero.
    pub pending: f64,
    pub health: bool,
    pub checks: u64,
    pub fires: u64,
    pub death_streak: u64,
}

impl Cell {
    pub fn new(id: u32, config: &Config, rng: &mut Rng) -> Self {
        let rho = *[1u32, 2, 4, 8, 16]
            .get(rng.usize_range(0, 5))
            .expect("rhythm table is nonempty");
        let phase = rng.unit();
        let theta = rng.range(0.02, 0.2);
        let birth_spark = if rng.unit() < 0.5 { -1.0 } else { 1.0 };
        let bias_magnitude = rng.range(theta + 0.05, 0.4);
        let mut cell = Self {
            id,
            h: 0.0,
            b: birth_spark * bias_magnitude,
            theta,
            rho,
            phase,
            next_due: initial_next_due(phase, rho),
            program: CellProgram::birth(config, rng),
            age: 0,
            energy: config.energy.initial_energy,
            energy_last_update: 0,
            eligibility_last_update: 0,
            surprise_ema: 0.0,
            credit_ema: 0.0,
            memory: 0.0,
            pending: 0.0,
            health: true,
            checks: 0,
            fires: 0,
            death_streak: 0,
        };
        if id == 0 {
            cell.rho = 1;
            cell.phase = 0.0;
            cell.next_due = 0;
            cell.theta = 0.0;
            cell.program.fire_cost = 0.0;
        }
        cell
    }

    pub fn is_anchor(&self) -> bool {
        self.id == 0
    }

    pub fn is_finite(&self) -> bool {
        self.h.is_finite()
            && self.b.is_finite()
            && self.theta.is_finite()
            && self.phase.is_finite()
            && self.energy.is_finite()
            && self.surprise_ema.is_finite()
            && self.credit_ema.is_finite()
            && self.memory.is_finite()
            && self.pending.is_finite()
            && self.program.is_finite()
            && (0.0..1.0).contains(&self.phase)
            && self.rho > 0
    }
}

#[derive(Clone, Debug)]
pub struct Model {
    pub config: Config,
    pub cells: Vec<Cell>,
    pub graph: SparseGraph,
    pub readout_bias: Vec<f64>,
    /// Raw output logits, incrementally maintained for fired cells only.
    pub readout_logits: Vec<f64>,
    pub output_kinds: Vec<OutputKind>,
    pub gradients: GradientGroups,
    pub importance: GradientGroups,
    pub buffers: WindowBuffers,
    pub(crate) scheduler: Scheduler,
    pub(crate) clock: u64,
}

impl Model {
    pub fn from_parts(
        config: Config,
        mut cells: Vec<Cell>,
        graph: SparseGraph,
        readout_bias: Vec<f64>,
        output_kinds: Vec<OutputKind>,
    ) -> Result<Self, ModelError> {
        config.validate()?;
        if cells.is_empty() || cells.len() != graph.cell_count {
            return Err(ModelError::new("cell count does not match graph"));
        }
        if readout_bias.len() != graph.output_dim || output_kinds.len() != graph.output_dim {
            return Err(ModelError::new("output dimensions do not match graph"));
        }
        if readout_bias.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::new("readout biases must be finite"));
        }
        for (index, cell) in cells.iter_mut().enumerate() {
            cell.id = index as u32;
            if cell.rho == 0 || !(0.0..1.0).contains(&cell.phase) {
                return Err(ModelError::new("cell rhythm or phase is invalid"));
            }
            cell.next_due = initial_next_due(cell.phase, cell.rho);
        }
        let gradients = GradientGroups::zero_like(&graph, cells.len(), graph.output_dim);
        let importance = GradientGroups::zero_like(&graph, cells.len(), graph.output_dim);
        let buffers = WindowBuffers::zero(cells.len());
        let scheduler = Scheduler::new(&cells);
        let readout_logits = vec![0.0; graph.output_dim];
        let mut model = Self {
            config,
            cells,
            graph,
            readout_bias,
            readout_logits,
            output_kinds,
            gradients,
            importance,
            buffers,
            scheduler,
            clock: 0,
        };
        model.rebuild_readout_logits();
        Ok(model)
    }

    pub fn birth(config: Config) -> Result<Self, ModelError> {
        config.validate()?;
        let mut rng = Rng::new(config.seed);
        let mut cells: Vec<Cell> = (0..config.birth_cells)
            .map(|id| Cell::new(id as u32, &config, &mut rng))
            .collect();
        cells[0].rho = 1;
        let indegree = config.birth_indegree.min(config.birth_cells);
        let mut recurrent = Vec::new();
        for cell in &cells {
            let mut sources = HashSet::new();
            sources.insert(cell.id as usize);
            while sources.len() < indegree {
                sources.insert(rng.usize_range(0, config.birth_cells));
            }
            let mut sources: Vec<usize> = sources.into_iter().collect();
            sources.sort_unstable();
            for src in sources {
                recurrent.push(RecurrentEdge {
                    dst: cell.id,
                    src: src as u32,
                    weight: rng.normal() * 0.05,
                    eligibility: 0.0,
                });
            }
        }

        let mut inputs = Vec::new();
        let mut covered = vec![false; config.input_dim()];
        for cell in &cells {
            for offset in [0usize, config.byte_dim] {
                let modality_dim = if offset == 0 { config.byte_dim } else { config.sensor_dim };
                let mut dims = HashSet::new();
                while dims.len() < config.input_contacts_per_modality {
                    dims.insert(rng.usize_range(0, modality_dim));
                }
                let mut dims: Vec<usize> = dims.into_iter().collect();
                dims.sort_unstable();
                for dim in dims {
                    covered[offset + dim] = true;
                    inputs.push(InputContact {
                        dst: cell.id,
                        dim: offset + dim,
                        weight: rng.normal() * 0.05,
                    });
                }
            }
        }
        for (dim, is_covered) in covered.into_iter().enumerate() {
            if !is_covered {
                inputs.push(InputContact {
                    dst: (dim % config.birth_cells) as u32,
                    dim,
                    weight: rng.normal() * 0.05,
                });
            }
        }
        let anchor_dims: HashSet<usize> = inputs
            .iter()
            .filter(|contact| contact.dst == 0)
            .map(|contact| contact.dim)
            .collect();
        for dim in 0..config.input_dim() {
            if !anchor_dims.contains(&dim) {
                inputs.push(InputContact {
                    dst: 0,
                    dim,
                    weight: rng.normal() * 0.05,
                });
            }
        }

        let mut readout = Vec::new();
        for out in 0..config.output_dim() {
            for cell in &cells {
                readout.push(ReadoutContact {
                    out,
                    cell: cell.id,
                    weight: rng.normal() * 0.05,
                });
            }
        }
        let graph = SparseGraph::from_parts(
            config.birth_cells,
            config.input_dim(),
            config.output_dim(),
            recurrent,
            inputs,
            readout,
        )?;
        let output_kinds = (0..config.output_dim())
            .map(|out| {
                if out < config.byte_dim {
                    OutputKind::Logistic
                } else {
                    OutputKind::Linear
                }
            })
            .collect();
        let readout_bias = vec![0.0; config.output_dim()];
        Self::from_parts(config, cells, graph, readout_bias, output_kinds)
    }

    pub fn clear_window_buffers(&mut self) {
        self.gradients.clear();
        self.buffers.clear();
    }

    pub fn readout_parameter_count(&self) -> usize {
        self.graph.readout_parameter_count()
    }

    pub fn input_dim(&self) -> usize {
        self.graph.input_dim
    }

    pub fn output_dim(&self) -> usize {
        self.graph.output_dim
    }

    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    pub fn current_time(&self) -> u64 {
        self.clock
    }

    /// Recompute raw logits after construction, parameter updates, or graph
    /// growth. Event-wise forward updates use the incremental path instead.
    pub fn rebuild_readout_logits(&mut self) {
        for out in 0..self.graph.output_dim {
            let mut logit = self.readout_bias[out];
            for contact in self.graph.readout_start[out]..self.graph.readout_start[out + 1] {
                logit += self.graph.readout_weight[contact]
                    * self.cells[self.graph.readout_cell[contact] as usize].h;
            }
            self.readout_logits[out] = logit;
        }
    }

    pub(crate) fn recover_cell_energy(&mut self, cell: usize, time: u64) {
        debug_assert!(time >= self.cells[cell].energy_last_update);
        let dt = time.saturating_sub(self.cells[cell].energy_last_update) as f64;
        let rate = self.cells[cell].program.energy_recovery;
        if dt > 0.0 && rate > 0.0 {
            let maximum = self.config.energy.max_energy;
            let energy = self.cells[cell].energy;
            self.cells[cell].energy =
                maximum - (maximum - energy) * (-rate * dt).exp();
        }
        self.cells[cell].energy = self.cells[cell]
            .energy
            .clamp(0.0, self.config.energy.max_energy);
        self.cells[cell].energy_last_update = time;
    }

    pub(crate) fn settle_energy(&mut self) {
        let time = self.clock;
        for cell in 0..self.cells.len() {
            self.recover_cell_energy(cell, time);
        }
    }

    pub(crate) fn materialize_cell_eligibility(&mut self, cell: usize, time: u64) {
        debug_assert!(time >= self.cells[cell].eligibility_last_update);
        let dt = time.saturating_sub(self.cells[cell].eligibility_last_update);
        if dt > 0 {
            let decay = self.cells[cell].program.trace_decay.powf(dt as f64);
            for edge in self.graph.in_start[cell]..self.graph.in_start[cell + 1] {
                self.graph.in_eligibility[edge] *= decay;
            }
            self.cells[cell].eligibility_last_update = time;
        }
    }

    pub(crate) fn materialize_eligibility(&mut self) {
        let time = self.clock;
        for cell in 0..self.cells.len() {
            self.materialize_cell_eligibility(cell, time);
        }
    }

    pub fn sync_scheduler(&mut self, cell: u32, next_due: u64) {
        self.scheduler.sync(cell, next_due);
    }

    pub fn rebuild_scheduler(&mut self) {
        self.scheduler.rebuild(&self.cells);
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelError {
    message: String,
}

impl ModelError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ModelError {}

impl From<ConfigError> for ModelError {
    fn from(error: ConfigError) -> Self {
        Self::new(error.to_string())
    }
}

impl From<crate::graph::GraphError> for ModelError {
    fn from(error: crate::graph::GraphError) -> Self {
        Self::new(error.to_string())
    }
}
