use std::fmt;

use crate::model::{Model, OutputKind};
use crate::scheduler::{following_due, PHASE_EPSILON};

#[derive(Clone, Debug, PartialEq)]
pub struct SparseState {
    pub ids: Vec<u32>,
    pub values: Vec<f64>,
}

impl SparseState {
    pub fn get(&self, cell: u32) -> Option<f64> {
        let index = self.ids.binary_search(&cell).ok()?;
        Some(self.values[index])
    }

    pub fn logical_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.ids.len() * std::mem::size_of::<u32>()
            + self.values.len() * std::mem::size_of::<f64>()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepRecord {
    pub due_ids: Vec<u32>,
    pub fire_ids: Vec<u32>,
    /// Pre-activation drives aligned with `due_ids`.
    pub due_z: Vec<f64>,
    /// Raw activations aligned with `fire_ids`.
    pub q: Vec<f64>,
    /// Unique union of fired cells and every recurrent source they read.
    pub pre_state: SparseState,
    /// Published states aligned with `fire_ids`.
    pub fired_after: Vec<f64>,
    pub x: Vec<f64>,
    pub target: Vec<f64>,
    pub target_mask: Vec<bool>,
    pub prediction: Vec<f64>,
    pub readout_error: Vec<f64>,
    pub loss: f64,
}

impl StepRecord {
    pub fn is_due(&self, cell: u32) -> bool {
        self.due_ids.binary_search(&cell).is_ok()
    }

    pub fn is_fire(&self, cell: u32) -> bool {
        self.fire_ids.binary_search(&cell).is_ok()
    }

    pub fn z_for(&self, cell: u32) -> Option<f64> {
        let index = self.due_ids.binary_search(&cell).ok()?;
        Some(self.due_z[index])
    }

    pub fn q_for(&self, cell: u32) -> Option<f64> {
        let index = self.fire_ids.binary_search(&cell).ok()?;
        Some(self.q[index])
    }

    pub fn fired_after_for(&self, cell: u32) -> Option<f64> {
        let index = self.fire_ids.binary_search(&cell).ok()?;
        Some(self.fired_after[index])
    }

    /// Logical payload bytes, excluding allocator capacity and Vec headers
    /// already counted by `size_of::<StepRecord>()`.
    pub fn logical_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.due_ids.len() * std::mem::size_of::<u32>()
            + self.fire_ids.len() * std::mem::size_of::<u32>()
            + self.due_z.len() * std::mem::size_of::<f64>()
            + self.q.len() * std::mem::size_of::<f64>()
            + self.pre_state.logical_bytes()
            + self.fired_after.len() * std::mem::size_of::<f64>()
            + self.x.len() * std::mem::size_of::<f64>()
            + self.target.len() * std::mem::size_of::<f64>()
            + self.target_mask.len() * std::mem::size_of::<bool>()
            + self.prediction.len() * std::mem::size_of::<f64>()
            + self.readout_error.len() * std::mem::size_of::<f64>()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForwardWindow {
    pub records: Vec<StepRecord>,
    pub loss: f64,
}

impl ForwardWindow {
    pub fn new(records: Vec<StepRecord>, loss: f64) -> Self {
        Self { records, loss }
    }

    pub fn logical_tape_bytes(&self) -> usize {
        self.records.iter().map(StepRecord::logical_bytes).sum()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearningGate {
    pub cells: Vec<bool>,
    pub outputs: Vec<bool>,
}

impl LearningGate {
    pub fn all(cell_count: usize, output_count: usize) -> Self {
        Self {
            cells: vec![true; cell_count],
            outputs: vec![true; output_count],
        }
    }

    pub fn any(&self) -> bool {
        self.cells.iter().any(|active| *active)
    }

    pub fn none(cell_count: usize, output_count: usize) -> Self {
        Self {
            cells: vec![false; cell_count],
            outputs: vec![false; output_count],
        }
    }
}

pub(crate) fn causal_mdl_gate(records: &[StepRecord], output_kinds: &[OutputKind]) -> bool {
    if records.len() < 2 {
        return false;
    }
    let split = (records.len() / 2).max(1).min(records.len() - 1);
    let calibration = &records[..split];
    let validation = &records[split..];
    let mut total_gain = 0.0_f64;
    for (out, kind) in output_kinds.iter().copied().enumerate() {
        let bias = fit_output_bias(calibration, out, kind);
        total_gain += output_validation_gain(validation, out, kind, bias);
    }
    total_gain.is_finite() && total_gain > std::f64::consts::LN_2
}

fn prediction_logit(record: &StepRecord, out: usize, kind: OutputKind) -> f64 {
    match kind {
        OutputKind::Linear => record.prediction[out],
        OutputKind::Logistic => {
            let probability = record.prediction[out].clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON);
            probability.ln() - (1.0 - probability).ln()
        }
    }
}

fn fit_output_bias(records: &[StepRecord], out: usize, kind: OutputKind) -> f64 {
    match kind {
        OutputKind::Linear => {
            let mut sum = 0.0;
            let mut count = 0usize;
            for record in records {
                if record.target_mask[out] {
                    sum += record.target[out] - record.prediction[out];
                    count += 1;
                }
            }
            if count == 0 { 0.0 } else { sum / count as f64 }
        }
        OutputKind::Logistic => {
            let mut bias = 0.0_f64;
            for _ in 0..12 {
                let mut gradient = 0.0;
                let mut curvature = 0.0;
                for record in records {
                    if !record.target_mask[out] {
                        continue;
                    }
                    let probability = stable_sigmoid(prediction_logit(record, out, kind) + bias);
                    gradient += probability - record.target[out];
                    curvature += probability * (1.0 - probability);
                }
                if curvature <= f64::MIN_POSITIVE || gradient.abs() <= 1e-12 {
                    break;
                }
                let mut step = -gradient / curvature;
                let current_loss: f64 = records
                    .iter()
                    .filter(|record| record.target_mask[out])
                    .map(|record| softplus(prediction_logit(record, out, kind) + bias) - record.target[out] * (prediction_logit(record, out, kind) + bias))
                    .sum();
                for _ in 0..20 {
                    let candidate_loss: f64 = records
                        .iter()
                        .filter(|record| record.target_mask[out])
                        .map(|record| {
                            let logit = prediction_logit(record, out, kind) + bias + step;
                            softplus(logit) - record.target[out] * logit
                        })
                        .sum();
                    if candidate_loss <= current_loss {
                        break;
                    }
                    step *= 0.5;
                }
                bias += step;
            }
            bias
        }
    }
}

fn output_validation_gain(records: &[StepRecord], out: usize, kind: OutputKind, bias: f64) -> f64 {
    let mut gain = 0.0;
    for record in records {
        if !record.target_mask[out] {
            continue;
        }
        match kind {
            OutputKind::Linear => {
                let residual = record.target[out] - record.prediction[out];
                gain += residual * residual - (residual - bias) * (residual - bias);
            }
            OutputKind::Logistic => {
                let logit = prediction_logit(record, out, kind);
                gain += softplus(logit) - record.target[out] * logit
                    - (softplus(logit + bias) - record.target[out] * (logit + bias));
            }
        }
    }
    gain
}

impl Model {
    pub fn step(&mut self, x: &[f64], target: &[f64]) -> Result<StepRecord, ForwardError> {
        let target_mask = vec![true; self.graph.output_dim];
        self.step_with_mask(x, target, &target_mask)
    }

    pub fn step_with_mask(
        &mut self,
        x: &[f64],
        target: &[f64],
        target_mask: &[bool],
    ) -> Result<StepRecord, ForwardError> {
        self.validate_step(x, target, target_mask)?;
        let time = self.clock;
        let due_ids = self.scheduler.advance(time);
        for &id in &due_ids {
            let cell = &mut self.cells[id as usize];
            cell.checks += 1;
            let advanced = cell.phase + 1.0 / cell.rho as f64;
            cell.phase = if advanced >= 1.0 - PHASE_EPSILON {
                (advanced - 1.0).max(0.0)
            } else {
                advanced
            };
            cell.next_due = following_due(time, cell.rho);
            self.scheduler.sync(id, cell.next_due);
        }

        // All due cells read t^- and no state is published until every fire
        // decision is complete. Only due cells gather recurrent/input edges.
        let mut due_z = Vec::with_capacity(due_ids.len());
        for &id in &due_ids {
            let cell_index = id as usize;
            let mut value = self.cells[cell_index].b;
            for edge in self.graph.in_start[cell_index]..self.graph.in_start[cell_index + 1] {
                value += self.graph.in_weight[edge]
                    * self.cells[self.graph.in_src[edge] as usize].h;
            }
            for contact in self.graph.input_start[cell_index]
                ..self.graph.input_start[cell_index + 1]
            {
                value += self.graph.input_weight[contact]
                    * x[self.graph.input_dim_index[contact]];
            }
            self.recover_cell_energy(cell_index, time + 1);
            due_z.push((cell_index, value));
        }
        let due_z_values = due_z.iter().map(|(_, value)| *value).collect();

        let mut fire_ids = Vec::new();
        let mut q = Vec::new();
        for &(cell_index, z) in &due_z {
            let cell = &self.cells[cell_index];
            let enough_energy = cell.energy > cell.program.fire_cost;
            if enough_energy && cell.health && (cell.is_anchor() || z.abs() > cell.theta) {
                fire_ids.push(cell_index as u32);
                q.push(z.tanh());
            }
        }

        let mut pre_ids = Vec::new();
        for &id in &fire_ids {
            let cell_index = id as usize;
            pre_ids.push(id);
            for edge in self.graph.in_start[cell_index]..self.graph.in_start[cell_index + 1] {
                pre_ids.push(self.graph.in_src[edge]);
            }
        }
        pre_ids.sort_unstable();
        pre_ids.dedup();
        let pre_values = pre_ids
            .iter()
            .map(|&id| self.cells[id as usize].h)
            .collect();
        let pre_state = SparseState {
            ids: pre_ids,
            values: pre_values,
        };

        let mut fired_after = Vec::with_capacity(fire_ids.len());
        for (&id, &raw) in fire_ids.iter().zip(&q) {
            let cell_index = id as usize;
            let old_h = pre_state
                .get(id)
                .expect("fired cell is present in sparse pre-state");
            self.cells[cell_index].h = raw;
            self.cells[cell_index].fires += 1;
            fired_after.push(raw);

            for (out, contact) in self.graph.readout_contacts_for_cell(id) {
                self.readout_logits[out] +=
                    self.graph.readout_weight[contact] * (raw - old_h);
            }

            self.materialize_cell_eligibility(cell_index, time + 1);
            let derivative = 1.0 - raw * raw;
            for edge in self.graph.in_start[cell_index]..self.graph.in_start[cell_index + 1] {
                let src = self.graph.in_src[edge];
                let source_h = pre_state
                    .get(src)
                    .expect("every fired input source is present in sparse pre-state");
                self.graph.in_eligibility[edge] += derivative * source_h;
            }

            let cell = &mut self.cells[cell_index];
            cell.energy = (cell.energy - cell.program.fire_cost)
                .clamp(0.0, self.config.energy.max_energy);
        }

        self.clock += 1;
        let mut prediction = vec![0.0; self.graph.output_dim];
        let mut readout_error = vec![0.0; self.graph.output_dim];
        let mut loss = 0.0;
        for out in 0..self.graph.output_dim {
            let logit = self.readout_logits[out];
            match self.output_kinds[out] {
                OutputKind::Logistic => {
                    let probability = stable_sigmoid(logit);
                    prediction[out] = probability;
                    if target_mask[out] {
                        readout_error[out] = probability - target[out];
                        loss += softplus(logit) - target[out] * logit;
                    }
                }
                OutputKind::Linear => {
                    prediction[out] = logit;
                    if target_mask[out] {
                        let residual = logit - target[out];
                        readout_error[out] = 2.0 * residual;
                        loss += residual * residual;
                    }
                }
            }
        }

        Ok(StepRecord {
            due_ids,
            due_z: due_z_values,
            fire_ids,
            q,
            pre_state,
            fired_after,
            x: x.to_vec(),
            target: target.to_vec(),
            target_mask: target_mask.to_vec(),
            prediction,
            readout_error,
            loss,
        })
    }

    /// Run one exact-credit window. Every gradient and pending scratch buffer
    /// is explicitly cleared before the first event.
    pub fn forward_window(
        &mut self,
        inputs: &[Vec<f64>],
        targets: &[Vec<f64>],
    ) -> Result<ForwardWindow, ForwardError> {
        let masks = vec![vec![true; self.graph.output_dim]; inputs.len()];
        self.forward_window_with_masks(inputs, targets, &masks)
    }

    pub fn forward_window_with_masks(
        &mut self,
        inputs: &[Vec<f64>],
        targets: &[Vec<f64>],
        masks: &[Vec<bool>],
    ) -> Result<ForwardWindow, ForwardError> {
        if inputs.len() != targets.len() || inputs.len() != masks.len() {
            return Err(ForwardError::new(
                "inputs, targets, and masks must have equal event counts",
            ));
        }
        for ((x, target), mask) in inputs.iter().zip(targets).zip(masks) {
            if mask.len() != self.graph.output_dim {
                return Err(ForwardError::new("target mask dimension does not match model"));
            }
            self.validate_step(x, target, mask)?;
        }
        self.clear_window_buffers();
        let mut records = Vec::with_capacity(inputs.len());
        let mut loss = 0.0;
        for ((x, target), mask) in inputs.iter().zip(targets).zip(masks) {
            let record = self.step_with_mask(x, target, mask)?;
            loss += record.loss;
            records.push(record);
        }
        self.update_window_growth_signals(&records);
        Ok(ForwardWindow::new(records, loss))
    }

    /// Window-level growth signals. These are deliberately not part of the
    /// exact gradient: credit is the signed sum of local credits, surprise is
    /// its EMA of absolute innovation, and memory samples window-end h/e.
    pub(crate) fn update_window_growth_signals(&mut self, records: &[StepRecord]) -> LearningGate {
        let mut total_error = vec![0.0; self.graph.output_dim];
        for record in records {
            for (out, error) in record.readout_error.iter().enumerate() {
                total_error[out] += error;
            }
        }

        self.materialize_eligibility();
        let mut window_credit = vec![0.0; self.cells.len()];
        for cell in 0..self.cells.len() {
            let mut credit = 0.0;
            for (out, contact) in self.graph.readout_contacts_for_cell(cell as u32) {
                credit += self.graph.readout_weight[contact] * total_error[out];
            }
            window_credit[cell] = credit;
        }

        let surprise_ema = self.config.homeostasis.surprise_ema;
        let credit_ema = self.config.homeostasis.credit_ema;
        let memory_ema = self.config.homeostasis.memory_ema;
        let mut active_cells = vec![false; self.cells.len()];
        for (index, (cell, credit)) in self.cells.iter_mut().zip(window_credit).enumerate() {
            let previous_credit = cell.credit_ema;
            active_cells[index] = credit != 0.0
                && (previous_credit == 0.0 || (credit < 0.0) != (previous_credit < 0.0));
            let innovation = (credit - previous_credit).abs();
            cell.surprise_ema =
                surprise_ema * cell.surprise_ema + (1.0 - surprise_ema) * innovation;
            cell.credit_ema = credit_ema * previous_credit + (1.0 - credit_ema) * credit;
            let memory_sample = cell.h * cell.h
                + self.graph.incident_eligibility_norm(cell.id);
            cell.memory = memory_ema * cell.memory + (1.0 - memory_ema) * memory_sample;
        }

        let mut active_outputs = vec![false; self.graph.output_dim];
        for out in 0..self.graph.output_dim {
            for contact in self.graph.readout_start[out]..self.graph.readout_start[out + 1] {
                if active_cells[self.graph.readout_cell[contact] as usize] {
                    active_outputs[out] = true;
                    break;
                }
            }
        }
        LearningGate {
            cells: active_cells,
            outputs: active_outputs,
        }
    }

    /// Read the current output without advancing any cell or clock.
    pub fn predictions(&self) -> Vec<f64> {
        self.readout_logits
            .iter()
            .copied()
            .enumerate()
            .map(|(out, logit)| match self.output_kinds[out] {
                OutputKind::Logistic => stable_sigmoid(logit),
                OutputKind::Linear => logit,
            })
            .collect()
    }

    fn validate_step(
        &self,
        x: &[f64],
        target: &[f64],
        target_mask: &[bool],
    ) -> Result<(), ForwardError> {
        if x.len() != self.graph.input_dim {
            return Err(ForwardError::new("input dimension does not match model"));
        }
        if target.len() != self.graph.output_dim || target_mask.len() != self.graph.output_dim {
            return Err(ForwardError::new("target dimensions do not match model"));
        }
        if x.iter().any(|value| !value.is_finite()) || target.iter().any(|value| !value.is_finite()) {
            return Err(ForwardError::new("inputs and targets must be finite"));
        }
        for out in 0..self.graph.output_dim {
            if self.output_kinds[out] == OutputKind::Logistic
                && target[out] != 0.0
                && target[out] != 1.0
            {
                return Err(ForwardError::new("logistic targets must be binary values in {0, 1}"));
            }
        }
        Ok(())
    }
}

pub fn stable_sigmoid(logit: f64) -> f64 {
    if logit >= 0.0 {
        1.0 / (1.0 + (-logit).exp())
    } else {
        let exponential = logit.exp();
        exponential / (1.0 + exponential)
    }
}

pub fn softplus(logit: f64) -> f64 {
    logit.max(0.0) + (1.0 + (-logit.abs()).exp()).ln()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardError {
    message: String,
}

impl ForwardError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ForwardError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ForwardError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::model::{Model, OutputKind};

    fn error_record(output_dim: usize, error: f64) -> StepRecord {
        StepRecord {
            due_ids: Vec::new(),
            fire_ids: Vec::new(),
            due_z: Vec::new(),
            q: Vec::new(),
            pre_state: SparseState { ids: Vec::new(), values: Vec::new() },
            fired_after: Vec::new(),
            x: vec![0.0; output_dim],
            target: vec![0.0; output_dim],
            target_mask: vec![true; output_dim],
            prediction: vec![0.5; output_dim],
            readout_error: vec![error; output_dim],
            loss: error,
        }
    }

    #[test]
    fn learning_gate_uses_credit_sign_innovation_without_a_threshold() {
        let mut config = Config::default();
        config.birth_cells = 3;
        config.byte_dim = 1;
        config.sensor_dim = 1;
        config.input_contacts_per_modality = 1;
        let mut model = Model::birth(config).unwrap();
        model.graph.readout_weight.fill(1.0);
        model.cells[0].credit_ema = 0.0;
        model.cells[1].credit_ema = 1.0;
        model.cells[2].credit_ema = -1.0;
        let mut record = error_record(model.output_dim(), 0.0);
        record.readout_error[0] = 1.0;

        let gate = model.update_window_growth_signals(&[record]);

        assert_eq!(gate.cells, vec![true, false, true]);
        assert_eq!(gate.outputs, vec![true, true]);
        assert!(gate.any());
    }

    #[test]
    fn causal_mdl_gate_uses_validation_nll_gain() {
        let positive: Vec<StepRecord> = (0..4)
            .map(|_| StepRecord {
                prediction: vec![0.0],
                target: vec![1.0],
                ..error_record(1, 0.0)
            })
            .collect();
        assert!(causal_mdl_gate(&positive, &[OutputKind::Linear]));

        let mut negative = positive.clone();
        negative[2].target[0] = -1.0;
        negative[3].target[0] = -1.0;
        assert!(!causal_mdl_gate(&negative, &[OutputKind::Linear]));

        let logistic: Vec<StepRecord> = (0..4)
            .map(|_| StepRecord {
                prediction: vec![0.5],
                target: vec![1.0],
                ..error_record(1, 0.0)
            })
            .collect();
        assert!(causal_mdl_gate(&logistic, &[OutputKind::Logistic]));
    }
}
