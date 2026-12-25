use std::fmt;

use crate::forward::{ForwardWindow, LearningGate};
use crate::graph::GraphError;
use crate::model::{Model, OutputKind};

#[derive(Clone, Debug, PartialEq)]
pub struct GradientGroups {
    pub input: Vec<f64>,
    pub bias: Vec<f64>,
    pub recurrent: Vec<f64>,
    pub readout: Vec<f64>,
    pub readout_bias: Vec<f64>,
}

impl GradientGroups {
    pub fn zero_like(graph: &crate::graph::SparseGraph, cell_count: usize, output_dim: usize) -> Self {
        Self {
            input: vec![0.0; graph.input_weight.len()],
            bias: vec![0.0; cell_count],
            recurrent: vec![0.0; graph.in_weight.len()],
            readout: vec![0.0; graph.readout_weight.len()],
            readout_bias: vec![0.0; output_dim],
        }
    }

    pub fn clear(&mut self) {
        self.input.fill(0.0);
        self.bias.fill(0.0);
        self.recurrent.fill(0.0);
        self.readout.fill(0.0);
        self.readout_bias.fill(0.0);
    }

    pub fn is_zero(&self) -> bool {
        self.input.iter().chain(&self.bias).chain(&self.recurrent).chain(&self.readout).chain(&self.readout_bias)
            .all(|value| *value == 0.0)
    }

    pub fn packed(&self) -> Vec<f64> {
        let mut packed = Vec::with_capacity(self.parameter_count());
        packed.extend_from_slice(&self.input);
        packed.extend_from_slice(&self.bias);
        packed.extend_from_slice(&self.recurrent);
        packed.extend_from_slice(&self.readout);
        packed.extend_from_slice(&self.readout_bias);
        packed
    }

    pub fn parameter_count(&self) -> usize {
        self.input.len()
            + self.bias.len()
            + self.recurrent.len()
            + self.readout.len()
            + self.readout_bias.len()
    }

    pub fn max_abs_diff(&self, other: &Self) -> f64 {
        if self.input.len() != other.input.len()
            || self.bias.len() != other.bias.len()
            || self.recurrent.len() != other.recurrent.len()
            || self.readout.len() != other.readout.len()
            || self.readout_bias.len() != other.readout_bias.len()
        {
            return f64::INFINITY;
        }
        self.input
            .iter()
            .chain(&self.bias)
            .chain(&self.recurrent)
            .chain(&self.readout)
            .chain(&self.readout_bias)
            .zip(
                other
                    .input
                    .iter()
                    .chain(&other.bias)
                    .chain(&other.recurrent)
                    .chain(&other.readout)
                    .chain(&other.readout_bias),
            )
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowBuffers {
    pub adjoint: Vec<f64>,
    pub delta: Vec<f64>,
    /// Sum of |delta| in this window, consumed by the local energy rule.
    pub pending_delta: Vec<f64>,
}

impl WindowBuffers {
    pub fn zero(cell_count: usize) -> Self {
        Self {
            adjoint: vec![0.0; cell_count],
            delta: vec![0.0; cell_count],
            pending_delta: vec![0.0; cell_count],
        }
    }

    pub fn clear(&mut self) {
        self.adjoint.fill(0.0);
        self.delta.fill(0.0);
        self.pending_delta.fill(0.0);
    }

    pub fn is_zero(&self) -> bool {
        self.adjoint.iter().chain(&self.delta).chain(&self.pending_delta).all(|value| *value == 0.0)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClipScales {
    pub input: f64,
    pub bias: f64,
    pub recurrent: f64,
    pub readout: f64,
    pub readout_bias: f64,
}

impl ClipScales {
    fn all_one() -> Self {
        Self {
            input: 1.0,
            bias: 1.0,
            recurrent: 1.0,
            readout: 1.0,
            readout_bias: 1.0,
        }
    }
}

pub fn fair_clip_gradient_groups(
    gradients: &GradientGroups,
    readout_parameter_count: usize,
    clip_ref: f64,
) -> Result<(GradientGroups, ClipScales), CreditError> {
    if readout_parameter_count == 0 {
        return Err(CreditError::new("M_R must be positive"));
    }
    if !clip_ref.is_finite() || clip_ref < 0.0 {
        return Err(CreditError::new("clip_ref must be finite and nonnegative"));
    }
    let mut clipped = gradients.clone();
    let mut scales = ClipScales::all_one();
    scales.input = clip_group(&gradients.input, &mut clipped.input, readout_parameter_count, clip_ref)?;
    scales.bias = clip_group(&gradients.bias, &mut clipped.bias, readout_parameter_count, clip_ref)?;
    scales.recurrent = clip_group(&gradients.recurrent, &mut clipped.recurrent, readout_parameter_count, clip_ref)?;
    scales.readout = clip_group(&gradients.readout, &mut clipped.readout, readout_parameter_count, clip_ref)?;
    scales.readout_bias = clip_group(
        &gradients.readout_bias,
        &mut clipped.readout_bias,
        readout_parameter_count,
        clip_ref,
    )?;
    Ok((clipped, scales))
}

fn clip_group(
    gradient: &[f64],
    output: &mut [f64],
    readout_parameter_count: usize,
    clip_ref: f64,
) -> Result<f64, CreditError> {
    let mut squared_norm = 0.0;
    for value in gradient {
        if !value.is_finite() {
            return Err(CreditError::new("gradient contains a non-finite value"));
        }
        squared_norm += value * value;
    }
    let norm = squared_norm.sqrt();
    if gradient.is_empty() || norm == 0.0 {
        return Ok(1.0);
    }
    let threshold = clip_ref * (gradient.len() as f64 / readout_parameter_count as f64).sqrt();
    let scale = (threshold / norm).min(1.0);
    for (destination, source) in output.iter_mut().zip(gradient) {
        *destination = source * scale;
    }
    Ok(scale)
}

impl Model {
    pub fn packed_parameters(&self) -> Vec<f64> {
        let mut packed = Vec::with_capacity(self.gradients.parameter_count());
        packed.extend_from_slice(&self.graph.input_weight);
        packed.extend(self.cells.iter().map(|cell| cell.b));
        packed.extend_from_slice(&self.graph.in_weight);
        packed.extend_from_slice(&self.graph.readout_weight);
        packed.extend_from_slice(&self.readout_bias);
        packed
    }

    pub fn set_packed_parameters(&mut self, packed: &[f64]) -> Result<(), CreditError> {
        if packed.len() != self.gradients.parameter_count() {
            return Err(CreditError::new("packed parameter length does not match model"));
        }
        if packed.iter().any(|value| !value.is_finite()) {
            return Err(CreditError::new("packed parameters must be finite"));
        }
        let mut offset = 0usize;
        copy_slice(packed, &mut offset, &mut self.graph.input_weight)?;
        for cell in &mut self.cells {
            copy_slice(packed, &mut offset, std::slice::from_mut(&mut cell.b))?;
        }
        copy_slice(packed, &mut offset, &mut self.graph.in_weight)?;
        copy_slice(packed, &mut offset, &mut self.graph.readout_weight)?;
        copy_slice(packed, &mut offset, &mut self.readout_bias)?;
        self.rebuild_readout_logits();
        Ok(())
    }

    /// Exact reverse pass for one immutable sparse forward tape. Readout
    /// credit is the actual `V^T` suffix error; no fixed random feedback matrix
    /// is used. Per-event work visits only `fire_ids` and their incident edges.
    pub fn backward_window(&mut self, window: &ForwardWindow) -> Result<(), CreditError> {
        if self.graph.cell_count != self.cells.len() {
            return Err(CreditError::new("cell/graph size mismatch"));
        }
        self.buffers.clear();
        let mut adjoint = std::mem::take(&mut self.buffers.adjoint);
        adjoint.fill(0.0);

        let event_count = window.records.len();
        let mut suffix_error = vec![vec![0.0; event_count + 1]; self.graph.output_dim];
        for (time, record) in window.records.iter().enumerate().rev() {
            self.validate_sparse_record(record)?;
            for out in 0..self.graph.output_dim {
                let error = record.readout_error[out];
                suffix_error[out][time] = suffix_error[out][time + 1] + error;
                self.gradients.readout_bias[out] += error;
            }
        }

        // At the reverse window boundary these are h(T). Crossing a fire in
        // reverse restores h(t^-), so the initial readout span needs no dense
        // per-event state tape.
        let mut readout_h: Vec<f64> = self.cells.iter().map(|cell| cell.h).collect();
        let mut next_fire = vec![event_count; self.cells.len()];

        for (time, record) in window.records.iter().enumerate().rev() {
            for (&id, &raw) in record.fire_ids.iter().zip(&record.q) {
                let cell = id as usize;
                let mut credit = 0.0;
                let next_fire_time = next_fire[cell];
                for (out, contact) in self.graph.readout_contacts_for_cell(id) {
                    credit += self.graph.readout_weight[contact]
                        * (suffix_error[out][time] - suffix_error[out][next_fire_time]);
                }
                let delta = (1.0 - raw * raw) * (adjoint[cell] + credit);
                self.buffers.delta[cell] = delta;
                self.gradients.bias[cell] += delta;
                self.buffers.pending_delta[cell] += delta.abs();

                settle_readout_span(
                    &self.graph,
                    &mut self.gradients,
                    &suffix_error,
                    cell,
                    record.fired_after_for(id).expect("validated fired_after"),
                    time,
                    next_fire[cell],
                );
                next_fire[cell] = time;
            }

            // Clear the identity path before any scatter, including self-edges.
            for &id in &record.fire_ids {
                adjoint[id as usize] = 0.0;
            }
            for &id in &record.fire_ids {
                let cell = id as usize;
                let delta = self.buffers.delta[cell];
                for edge in self.graph.in_start[cell]..self.graph.in_start[cell + 1] {
                    let src = self.graph.in_src[edge] as usize;
                    let source_h = record
                        .pre_state
                        .get(src as u32)
                        .expect("validated recurrent pre-state");
                    self.gradients.recurrent[edge] += delta * source_h;
                    adjoint[src] += self.graph.in_weight[edge] * delta;
                }
                for contact in self.graph.input_start[cell]..self.graph.input_start[cell + 1] {
                    let dim = self.graph.input_dim_index[contact];
                    self.gradients.input[contact] += delta * record.x[dim];
                }
                readout_h[cell] = record
                    .pre_state
                    .get(id)
                    .expect("validated fired-cell pre-state");
                self.buffers.delta[cell] = 0.0;
            }
        }

        for cell in 0..self.cells.len() {
            if next_fire[cell] > 0 {
                settle_readout_span(
                    &self.graph,
                    &mut self.gradients,
                    &suffix_error,
                    cell,
                    readout_h[cell],
                    0,
                    next_fire[cell],
                );
            }
        }

        self.buffers.adjoint = adjoint;
        Ok(())
    }

    fn validate_sparse_record(
        &self,
        record: &crate::forward::StepRecord,
    ) -> Result<(), CreditError> {
        let outputs = self.graph.output_dim;
        if record.due_z.len() != record.due_ids.len()
            || record.q.len() != record.fire_ids.len()
            || record.fired_after.len() != record.fire_ids.len()
            || record.pre_state.ids.len() != record.pre_state.values.len()
            || record.x.len() != self.graph.input_dim
            || record.target.len() != outputs
            || record.target_mask.len() != outputs
            || record.prediction.len() != outputs
            || record.readout_error.len() != outputs
        {
            return Err(CreditError::new("window record dimensions do not match model"));
        }
        if !record.due_ids.windows(2).all(|pair| pair[0] < pair[1])
            || !record.fire_ids.windows(2).all(|pair| pair[0] < pair[1])
            || !record
                .pre_state
                .ids
                .windows(2)
                .all(|pair| pair[0] < pair[1])
        {
            return Err(CreditError::new("sparse record ids must be sorted and unique"));
        }
        for &id in record.due_ids.iter().chain(&record.fire_ids) {
            if id as usize >= self.cells.len() {
                return Err(CreditError::new("sparse record cell id is out of range"));
            }
        }
        for &id in &record.fire_ids {
            if record.due_ids.binary_search(&id).is_err() {
                return Err(CreditError::new("fired cell is not due"));
            }
            if record.pre_state.get(id).is_none() {
                return Err(CreditError::new("fired cell pre-state is missing"));
            }
            let cell = id as usize;
            for edge in self.graph.in_start[cell]..self.graph.in_start[cell + 1] {
                if record.pre_state.get(self.graph.in_src[edge]).is_none() {
                    return Err(CreditError::new("fired input source pre-state is missing"));
                }
            }
        }
        Ok(())
    }

    pub fn apply_gradients(
        &mut self,
        learning_rate: f64,
        clip: bool,
        clip_ref: f64,
        gate: &LearningGate,
    ) -> Result<ClipScales, CreditError> {
        if !learning_rate.is_finite() || learning_rate < 0.0 {
            return Err(CreditError::new("learning_rate must be finite and nonnegative"));
        }
        if gate.cells.len() != self.cells.len() || gate.outputs.len() != self.graph.output_dim {
            return Err(CreditError::new("learning gate dimensions do not match model"));
        }
        let input_active: Vec<bool> = self
            .graph
            .input_contacts()
            .map(|contact| gate.cells[contact.dst as usize])
            .collect();
        let recurrent_active: Vec<bool> = self
            .graph
            .recurrent_edges()
            .map(|edge| gate.cells[edge.dst as usize])
            .collect();
        let readout_active: Vec<bool> = self
            .graph
            .readout_contacts()
            .map(|contact| gate.cells[contact.cell as usize] && gate.outputs[contact.out])
            .collect();
        let mut masked_gradients = self.gradients.clone();
        mask_group(&mut masked_gradients.input, &input_active);
        mask_group(&mut masked_gradients.bias, &gate.cells);
        mask_group(&mut masked_gradients.recurrent, &recurrent_active);
        mask_group(&mut masked_gradients.readout, &readout_active);
        mask_group(&mut masked_gradients.readout_bias, &gate.outputs);
        let (gradients, scales) = if clip {
            fair_clip_gradient_groups(
                &masked_gradients,
                self.graph.readout_parameter_count(),
                clip_ref,
            )?
        } else {
            (masked_gradients, ClipScales::all_one())
        };

        let input_gains: Vec<f64> = self
            .graph
            .input_contacts()
            .map(|contact| self.cells[contact.dst as usize].program.plasticity_gain)
            .collect();
        let bias_gains: Vec<f64> = self
            .cells
            .iter()
            .map(|cell| cell.program.plasticity_gain)
            .collect();
        let recurrent_gains: Vec<f64> = self
            .graph
            .recurrent_edges()
            .map(|edge| self.cells[edge.dst as usize].program.plasticity_gain)
            .collect();

        update_group(
            &gradients.input,
            &mut self.importance.input,
            self.graph.input_weight.iter_mut(),
            Some(&input_gains),
            Some(&input_active),
            learning_rate,
            self.config.importance_decay,
            self.config.importance_gain,
            self.config.importance_lambda,
            0.0,
        )?;
        update_group(
            &gradients.bias,
            &mut self.importance.bias,
            self.cells.iter_mut().map(|cell| &mut cell.b),
            Some(&bias_gains),
            Some(&gate.cells),
            learning_rate,
            self.config.importance_decay,
            self.config.importance_gain,
            self.config.importance_lambda,
            0.0,
        )?;
        update_group(
            &gradients.recurrent,
            &mut self.importance.recurrent,
            self.graph.in_weight.iter_mut(),
            Some(&recurrent_gains),
            Some(&recurrent_active),
            learning_rate,
            self.config.importance_decay,
            self.config.importance_gain,
            self.config.importance_lambda,
            0.0,
        )?;
        update_group(
            &gradients.readout,
            &mut self.importance.readout,
            self.graph.readout_weight.iter_mut(),
            None,
            Some(&readout_active),
            learning_rate,
            self.config.importance_decay,
            self.config.importance_gain,
            self.config.importance_lambda,
            self.config.readout_weight_decay,
        )?;
        update_group(
            &gradients.readout_bias,
            &mut self.importance.readout_bias,
            self.readout_bias.iter_mut(),
            None,
            Some(&gate.outputs),
            learning_rate,
            self.config.importance_decay,
            self.config.importance_gain,
            self.config.importance_lambda,
            0.0,
        )?;

        self.rebuild_readout_logits();
        self.gradients.clear();
        Ok(scales)
    }

    /// Delayed feedback uses only the persistent eligibility trace and never
    /// enters the exact window gradient buffers.
    pub fn delayed_feedback_update(
        &mut self,
        readout_error: &[f64],
        eta_long: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), CreditError> {
        if readout_error.len() != self.graph.output_dim {
            return Err(CreditError::new("readout error dimension does not match model"));
        }
        if readout_error.iter().any(|value| !value.is_finite()) {
            return Err(CreditError::new("readout error must be finite"));
        }
        if !eta_long.is_finite() || eta_long < 0.0 {
            return Err(CreditError::new("eta_long must be finite and nonnegative"));
        }
        self.materialize_eligibility();
        let mut local_credit = vec![0.0; self.cells.len()];
        for cell in 0..self.cells.len() {
            for (out, contact) in self.graph.readout_contacts_for_cell(cell as u32) {
                local_credit[cell] += self.graph.readout_weight[contact] * readout_error[out];
            }
        }
        let mut delta_weight = vec![0.0; self.graph.in_weight.len()];
        for edge_index in 0..self.graph.in_weight.len() {
            let dst = self.graph.in_edge_dst(edge_index) as usize;
            let delta = eta_long * local_credit[dst] * self.graph.in_eligibility[edge_index];
            self.graph.in_weight[edge_index] += delta;
            delta_weight[edge_index] = delta;
        }
        Ok((local_credit, delta_weight))
    }

    pub fn apply_plasticity_energy(&mut self) {
        self.settle_energy();
        for (index, cell) in self.cells.iter_mut().enumerate() {
            let cost = cell.program.plasticity_cost * self.buffers.pending_delta[index];
            cell.energy = (cell.energy - cost).max(0.0);
        }
        self.buffers.clear();
    }

    pub fn update_theta_homeostasis(&mut self, active_cells: &[bool]) {
        debug_assert_eq!(active_cells.len(), self.cells.len());
        for (cell, active) in self.cells.iter_mut().zip(active_cells) {
            if *active && cell.checks > 0 && !cell.is_anchor() {
                let rate = cell.fires as f64 / cell.checks as f64;
                cell.theta += self.config.homeostasis.theta_mu * (rate - cell.program.target_rate);
            }
        }
    }

    /// v16b: decay an output bias only while its prediction variance is below
    /// the configured threshold. There is no unconditional clamp and V is not
    /// touched.
    pub fn apply_output_bias_homeostasis(&mut self, window: &ForwardWindow) {
        for out in 0..self.graph.output_dim {
            let mut count = 0usize;
            let mut mean = 0.0;
            let mut m2 = 0.0;
            for record in &window.records {
                if self.output_kinds[out] != OutputKind::Logistic {
                    continue;
                }
                let value = record.prediction[out];
                count += 1;
                let delta = value - mean;
                mean += delta / count as f64;
                m2 += delta * (value - mean);
            }
            if count > 0 {
                let variance = m2 / count as f64;
                if variance < self.config.homeostasis.output_variance_threshold {
                    self.readout_bias[out] *= self.config.homeostasis.output_bias_decay;
                }
            }
        }
    }
}

fn settle_readout_span(
    graph: &crate::graph::SparseGraph,
    gradients: &mut GradientGroups,
    suffix_error: &[Vec<f64>],
    cell: usize,
    state: f64,
    start: usize,
    end: usize,
) {
    if start == end {
        return;
    }
    for (out, contact) in graph.readout_contacts_for_cell(cell as u32) {
        gradients.readout[contact] +=
            state * (suffix_error[out][start] - suffix_error[out][end]);
    }
}

fn mask_group(values: &mut [f64], active: &[bool]) {
    debug_assert_eq!(values.len(), active.len());
    for (value, active) in values.iter_mut().zip(active) {
        if !active {
            *value = 0.0;
        }
    }
}

fn update_group<'a>(
    gradient: &[f64],
    importance: &mut [f64],
    parameters: impl IntoIterator<Item = &'a mut f64>,
    plasticity_gains: Option<&[f64]>,
    active: Option<&[bool]>,
    learning_rate: f64,
    importance_decay: f64,
    importance_gain: f64,
    importance_lambda: f64,
    weight_decay: f64,
) -> Result<(), CreditError> {
    if gradient.len() != importance.len() {
        return Err(CreditError::new("gradient group dimensions do not match importance"));
    }
    if plasticity_gains.is_some_and(|gains| gains.len() != gradient.len()) {
        return Err(CreditError::new("plasticity gain dimensions do not match gradient"));
    }
    if active.is_some_and(|active| active.len() != gradient.len()) {
        return Err(CreditError::new("active mask dimensions do not match gradient"));
    }
    let mut parameter_count = 0usize;
    for (index, parameter) in parameters.into_iter().enumerate() {
        parameter_count += 1;
        if active.is_some_and(|active| !active[index]) {
            continue;
        }
        let raw = gradient[index];
        if !raw.is_finite() {
            return Err(CreditError::new("gradient contains a non-finite value"));
        }
        importance[index] = importance_decay * importance[index] + importance_gain * raw.abs();
        let gain = plasticity_gains.map_or(1.0, |gains| gains[index]);
        let eta = learning_rate * gain / (1.0 + importance_lambda * importance[index]);
        *parameter *= (1.0 - learning_rate * weight_decay).max(0.0);
        *parameter -= eta * raw;
        if !parameter.is_finite() {
            return Err(CreditError::new("parameter update produced a non-finite value"));
        }
    }
    if parameter_count != gradient.len() {
        return Err(CreditError::new("gradient group dimensions do not match parameters"));
    }
    Ok(())
}

fn copy_slice(source: &[f64], offset: &mut usize, destination: &mut [f64]) -> Result<(), CreditError> {
    if *offset + destination.len() > source.len() {
        return Err(CreditError::new("packed parameter vector is too short"));
    }
    destination.copy_from_slice(&source[*offset..*offset + destination.len()]);
    *offset += destination.len();
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CreditError {
    message: String,
}

impl CreditError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into() }
    }
}

impl fmt::Display for CreditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CreditError {}

impl From<GraphError> for CreditError {
    fn from(error: GraphError) -> Self {
        Self::new(error.to_string())
    }
}
