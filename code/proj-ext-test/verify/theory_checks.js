const fs = require('fs');

function rank(matrix) {
  const a = matrix.map(row => row.slice());
  const rows = a.length;
  const cols = a[0].length;
  let r = 0;
  for (let c = 0; c < cols && r < rows; c++) {
    let pivot = r;
    while (pivot < rows && Math.abs(a[pivot][c]) < 1e-12) pivot++;
    if (pivot === rows) continue;
    [a[r], a[pivot]] = [a[pivot], a[r]];
    const d = a[r][c];
    for (let j = c; j < cols; j++) a[r][j] /= d;
    for (let i = 0; i < rows; i++) {
      if (i === r) continue;
      const f = a[i][c];
      for (let j = c; j < cols; j++) a[i][j] -= f * a[r][j];
    }
    r++;
  }
  return r;
}

function solveLinear(matrix, rhs) {
  const n = rhs.length;
  const a = matrix.map((row, i) => [...row, rhs[i]]);
  for (let c = 0; c < n; c++) {
    let pivot = c;
    while (pivot < n && Math.abs(a[pivot][c]) < 1e-12) pivot++;
    if (pivot === n) throw new Error('singular matrix');
    [a[c], a[pivot]] = [a[pivot], a[c]];
    const d = a[c][c];
    for (let j = c; j <= n; j++) a[c][j] /= d;
    for (let i = 0; i < n; i++) {
      if (i === c) continue;
      const f = a[i][c];
      for (let j = c; j <= n; j++) a[i][j] -= f * a[c][j];
    }
  }
  return a.map(row => row[n]);
}

function matmul(a, b) {
  return a.map(row => b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)));
}

function transpose(a) {
  return a[0].map((_, j) => a.map(row => row[j]));
}

const results = {};

{
  const identity = Array.from({ length: 8 }, (_, i) => Array.from({ length: 8 }, (_, j) => i === j ? 1 : 0));
  const bottleneck = Array.from({ length: 8 }, (_, i) => Array.from({ length: 4 }, (_, j) => i === j ? 1 : (i + j + 1) / 10));
  const decoder = Array.from({ length: 8 }, (_, i) => Array.from({ length: 4 }, (_, j) => i === j ? 1 : ((i + 3) * (j + 1) % 7) - 3));
  const composite = matmul(decoder, bottleneck);
  results.linear_rank_bound = {
    target_rank: rank(identity),
    bottleneck_rank: rank(bottleneck),
    composite_rank: rank(composite),
    theorem: 'rank(WB) <= min(rank(W), rank(B))',
    identity_not_representable: rank(composite) < rank(identity),
  };
}

{
  const x = [[1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]];
  const y = [-1, 1, 1, -1];
  const xt = transpose(x);
  const xtx = matmul(xt, x);
  const xty = xt.map(row => row.reduce((s, v, i) => s + v * y[i], 0));
  const coefficients = solveLinear(xtx, xty);
  const fitted = x.map(row => row.reduce((s, v, i) => s + v * coefficients[i], 0));
  const residual = fitted.map((v, i) => y[i] - v);
  const residualEnergy = residual.reduce((s, v) => s + v * v, 0);
  results.xor_needs_interaction = {
    design_rank: rank(x),
    xtx,
    xty,
    best_additive_fit: fitted,
    residual_energy: residualEnergy,
    linear_additive_impossible: residualEnergy > 1e-12,
    exact_reason: 'With labels +/-1, XOR is orthogonal to span{1,x1,x2}; the x1*x2 interaction is required.',
  };
}

{
  const early = [0, 1];
  const recent = [1, 1, 1];
  const stateAfter = early.map(e => recent.reduce((s, x) => x, 0));
  const requiredAction = [0, 1];
  results.memory_reset_counterexample = {
    early,
    recent,
    state_after_reset: stateAfter,
    states_indistinguishable: stateAfter[0] === stateAfter[1],
    required_actions_differ: requiredAction[0] !== requiredAction[1],
    guaranteed_policy_exists: false,
  };
}

{
  const lambda = 0.5;
  const k = 8;
  const sensitivity = 1;
  const threshold = 0.01;
  const credit = sensitivity * lambda ** k;
  results.delayed_credit_bound = {
    lambda,
    k,
    credit,
    threshold,
    above_threshold: credit >= threshold,
    exact_credit: '1/256',
  };
}

{
  const initialEnergy = 5;
  const intake = 0;
  const cost = 1;
  let energy = initialEnergy;
  let t = 0;
  while (energy > 0) {
    energy += intake - cost;
    t++;
  }
  results.energy_feasibility = {
    initialEnergy,
    intake,
    cost,
    death_after_ticks: t,
    infinite_life_possible: false,
    necessary_condition: 'average intake >= average computation + repair + growth cost',
  };
}

{
  const policies = {
    always_wait: Array(100).fill(0),
    always_flip: Array(100).fill(1),
    alternate: Array.from({ length: 100 }, (_, i) => i % 2),
  };
  const resource = actions => actions.reduce((s, a) => s + (a === 0 ? 0 : 0), 0);
  results.sensor_relabel_is_not_agency = {
    resources: Object.fromEntries(Object.entries(policies).map(([k, v]) => [k, resource(v)])),
    all_policies_same_resource: new Set(Object.values(policies).map(resource)).size === 1,
    conclusion: 'If action only renames the observation, it changes no future resource or opportunity.',
  };
}

{
  const options = [
    { name: 'dark_room', prediction_loss: 0, resource: 0 },
    { name: 'forage', prediction_loss: 1, resource: 2 },
  ];
  const predictionReward = options.map(o => ({ name: o.name, reward: -o.prediction_loss }));
  const viabilityReward = options.map(o => ({ name: o.name, reward: o.resource - o.prediction_loss }));
  results.prediction_reward_dark_room = {
    prediction_reward: predictionReward,
    prediction_reward_choice: predictionReward.reduce((a, b) => a.reward > b.reward ? a : b).name,
    viability_reward: viabilityReward,
    viability_reward_choice: viabilityReward.reduce((a, b) => a.reward > b.reward ? a : b).name,
  };
}

{
  const observations = [0, 0];
  const optimalActions = [0, 1];
  results.identifiability_counterexample = {
    observations,
    optimalActions,
    deterministic_policy_best_accuracy: 0.5,
    information_sufficient: false,
  };
}

{
  const hypotheses = 1024;
  const delta = 0.05;
  const epsilon = 0.1;
  results.pac_information_bound = {
    hypotheses,
    delta,
    epsilon,
    realizable_consistency_samples: Math.ceil(Math.log(hypotheses / delta) / epsilon),
    agnostic_samples: Math.ceil(Math.log(2 * hypotheses / delta) / (2 * epsilon * epsilon)),
    note: 'Finite-hypothesis bounds; sample count alone does not create observability or expressivity.',
  };
}

{
  const objects = { A: 0, B: 1 };
  const flip = x => 1 - x;
  const combine = (x, y) => x ^ y;
  const internal = { A: ['obj', 0], B: ['obj', 1], flip: x => ['obj', flip(x[1])], combine: (x, y) => ['obj', combine(x[1], y[1])] };
  const expression = ['combine', internal.flip(internal.A), internal.B];
  const decoded = internal.combine(expression[1], expression[2])[1];
  const world = combine(flip(objects.A), objects.B);
  results.algebra_homomorphism = {
    expression: 'combine(flip(A), B)',
    internal_result: decoded,
    world_result: world,
    preserved: decoded === world,
    condition: 'Generators and operations must be identifiable; novel expressions then evaluate by the same homomorphism.',
  };
}

{
  const trueLosses = [5, 4, 4.5, 3, 3.5, 2.8];
  let best = Infinity;
  const bestSequence = [];
  const accepted = [];
  for (let i = 0; i < trueLosses.length; i++) {
    if (trueLosses[i] < best) {
      best = trueLosses[i];
      accepted.push(i);
    }
    bestSequence.push(best);
  }
  results.unbiased_selection_monotonicity = {
    trueLosses,
    accepted,
    bestSequence,
    nonincreasing: bestSequence.every((v, i) => i === 0 || v <= bestSequence[i - 1]),
    condition: 'Selection must observe true consequence, not a biased short-horizon proxy.',
  };
}

{
  const horizon = 10;
  const shortHorizon = 5;
  const baseline = Array(horizon).fill(0);
  const variantCost = -1;
  const variantBenefit = Array(horizon).fill(0);
  variantBenefit[8] = 10;
  const shortConfirm = baseline.slice(0, shortHorizon).reduce((s, v) => s + v, 0);
  const variantShort = variantBenefit.slice(0, shortHorizon).reduce((s, v) => s + v, 0) + variantCost;
  const lifetime = variantBenefit.reduce((s, v) => s + v, 0) + variantCost;
  results.delayed_benefit_selection = {
    horizon,
    short_horizon: shortHorizon,
    baseline,
    variant_cost: variantCost,
    variant_benefit: variantBenefit,
    short_confirm_variant_minus_baseline: variantShort - shortConfirm,
    lifetime_variant_minus_baseline: lifetime,
    short_horizon_rejects_useful_variant: variantShort < shortConfirm && lifetime > 0,
  };
}

{
  const seen = [{ objects: [0], result: 0 }, { objects: [1], result: 1 }];
  const novel = { objects: [0, 1], compositional: 1, lookup: undefined };
  const hypotheses = {
    compositional: x => x.reduce((a, b) => a ^ b, 0),
    lookup: x => x.length === 1 ? x[0] : undefined,
  };
  const agreeOnSeen = hypotheses.compositional(seen[0].objects) === hypotheses.lookup(seen[0].objects)
    && hypotheses.compositional(seen[1].objects) === hypotheses.lookup(seen[1].objects);
  results.composition_coverage = {
    seen,
    novel,
    hypotheses_agree_on_seen: agreeOnSeen,
    differ_on_novel: hypotheses.compositional(novel.objects) !== hypotheses.lookup(novel.objects),
    novel_identifiable_without_composition_examples: !agreeOnSeen,
  };
}

{
  const variants = [
    { name: 'useful_growth', immediate_cost: 2, future_benefit: 9 },
    { name: 'tumor', immediate_cost: 2, future_benefit: 1 },
  ];
  results.growth_lifetime_roi = {
    variants: variants.map(v => ({ ...v, net_lifetime_energy: v.future_benefit - v.immediate_cost })),
    accepted_by_lifetime_roi: variants.filter(v => v.future_benefit > v.immediate_cost).map(v => v.name),
  };
}

{
  const sameObservedGap = 0.29;
  const explanations = [
    'joint nonconvex optimization did not converge',
    'training and diagnostic distributions differ',
    'native features are less informative under the diagnostic ruler',
  ];
  results.readout_gap_nonidentifiability = {
    observed_gap: sameObservedGap,
    explanations,
    unique_cause_identified: false,
    required_to_identify: 'same states, same targets, same split, correct gradient, controlled optimizer convergence',
  };
}

{
  const roles = [[1, 0], [0, 1]];
  const value = [0.3, -0.7, 1.1];
  const bind = (role, val) => role.flatMap(r => val.map(v => r * v));
  const bound = roles.map((role, i) => bind(role, value));
  const query = role => value.map((_, j) => roles.reduce((sum, r, k) => sum + r[k] * bound[k][j], 0));
  const additive = bound[0].map((x, i) => x + bound[1][i]);
  results.relational_binding = {
    roles,
    query_role_0: query([1, 0]),
    query_role_1: query([0, 1]),
    exact_unbind_role_0: query([1, 0]).every((x, i) => Math.abs(x - value[i]) < 1e-12),
    exact_unbind_role_1: query([0, 1]).every((x, i) => Math.abs(x - value[i]) < 1e-12),
    additive_binding_loses_order: JSON.stringify(additive) === JSON.stringify(bind([1, 1], value)),
    condition: 'Orthogonal role codes plus tensor binding permit exact relational query; unordered addition does not.',
  };
}

{
  const known = [{ x: 0, y: 0 }, { x: 1, y: 1 }];
  const repeat = { x: 0, y: 0 };
  const novel = { x: 2, y: 2 };
  const consistentFunctions = [x => x, x => x <= 1 ? x : 99];
  results.active_information_gain = {
    known,
    repeated_point_has_zero_new_information: true,
    novel_point_separates_hypotheses: consistentFunctions[0](novel.x) !== consistentFunctions[1](novel.x),
    best_next_experiment: 'intervene on x=2',
  };
}

{
  const train = [{ x: 1, y: 1 }, { x: 2, y: 2 }, { x: 3, y: 3 }];
  const target = [{ x: -1, y: 1 }, { x: -2, y: 2 }];
  const observational = x => x;
  const causal = x => Math.abs(x);
  const observational_loss = target.reduce((s, p) => s + Math.abs(observational(p.x) - p.y), 0) / target.length;
  const causal_loss = target.reduce((s, p) => s + Math.abs(causal(p.x) - p.y), 0) / target.length;
  results.causal_invariance_counterexample = {
    train,
    target,
    observational_loss,
    causal_loss,
    observational_rule_fails_ood: observational_loss > 0,
    note: 'A rule invariant under the relevant intervention, not mere observational fit, is required.',
  };
}

{
  const sequences = [[1, 0, 1], [1, 1, 0]];
  const sufficientCount = seq => seq.reduce((a, b) => a + b, 0);
  const positional = seq => seq.join(',');
  results.sufficient_statistic_limit = {
    sequences,
    counts: sequences.map(sufficientCount),
    count_distinguishes_position: sufficientCount(sequences[0]) !== sufficientCount(sequences[1]),
    position_distinguishes: positional(sequences[0]) !== positional(sequences[1]),
    conclusion: 'A sufficient statistic for one parameter family need not preserve relational/positional information.',
  };
}

{
  const pMin = 0.01;
  const delta = 0.05;
  results.structure_search_bound = {
    p_min: pMin,
    delta,
    trials_for_optimal_with_probability_1_minus_delta: Math.ceil(Math.log(delta) / Math.log(1 - pMin)),
    assumptions: 'finite stationary structural class, independent positive-probability proposals, exact true-utility acceptance',
  };
}

{
  const x = [[1, 0], [1, 1], [1, 2]];
  const xt = transpose(x);
  const xtx = matmul(xt, x);
  const h = xtx.map(row => row.map(v => v / 4));
  let v = [1, 1];
  let lambda = 0;
  for (let i = 0; i < 100; i++) {
    const next = [h[0][0] * v[0] + h[0][1] * v[1], h[1][0] * v[0] + h[1][1] * v[1]];
    lambda = Math.hypot(...next);
    v = next.map(x => x / lambda);
  }
  results.logistic_step_derivation = {
    X: x,
    XtX: xtx,
    hessian_bound_matrix: h,
    lipschitz_lambda_max: lambda,
    guaranteed_gradient_step_upper_bound: 1 / lambda,
    note: 'Step size is derived from feature curvature, not hand-tuned.',
  };
}

{
  const gains = [2, -3, 2];
  let energy = 0;
  const prefix = [];
  let survives = true;
  for (const gain of gains) {
    energy += gain;
    prefix.push(energy);
    if (energy < 0) survives = false;
  }
  results.pathwise_energy_counterexample = {
    gains,
    prefix_energy: prefix,
    total_gain: energy,
    survives_all_prefixes: survives,
    conclusion: 'Positive total gain does not guarantee survival when an intermediate prefix is negative.',
  };
}

{
  const firstObservations = [0, 0];
  const firstConsequences = [1, 1];
  const secondObservations = [0, 1];
  results.finite_history_observability = {
    firstObservations,
    firstConsequences,
    secondObservations,
    distinguishable_at_step_1: firstObservations[0] !== firstObservations[1] || firstConsequences[0] !== firstConsequences[1],
    distinguishable_at_step_2: secondObservations[0] !== secondObservations[1],
    conclusion: 'One-step equality does not imply unidentifiability; finite-horizon trajectory separation is the correct condition.',
  };
}

{
  const hypotheses = 2;
  const delta = 0.05;
  const epsilon = 0.1;
  const range = 1;
  results.joint_confidence_bound = {
    hypotheses,
    delta,
    epsilon,
    utility_range: range,
    independent_evaluations_per_candidate: Math.ceil(2 * range * range * Math.log(2 * hypotheses / delta) / (epsilon * epsilon)),
    note: 'Union bound controls simultaneous candidate comparison; single-candidate Hoeffding does not.',
  };
}

{
  const initial = 1;
  const a = [100, -102];
  const b = [0.1, 0.1];
  const gamma = 0.9;
  const trace = gains => {
    let e = initial;
    const values = [];
    let feasible = true;
    for (const gain of gains) {
      e += gain;
      values.push(e);
      if (e < 0) feasible = false;
    }
    return { energy: values, feasible };
  };
  const utility = gains => gains.reduce((s, gain, t) => s + Math.pow(gamma, t) * gain, 0);
  const ta = trace(a);
  const tb = trace(b);
  results.hard_survival_constraint = {
    initial_energy: initial,
    action_A: { gains: a, ...ta, discounted_utility: utility(a) },
    action_B: { gains: b, ...tb, discounted_utility: utility(b) },
    unconstrained_choice: utility(a) > utility(b) ? 'A' : 'B',
    feasible_choice: ta.feasible && !tb.feasible ? 'A' : tb.feasible ? 'B' : 'none',
    conclusion: 'Discounted utility must be optimized only inside the hard survival-feasible action set.',
  };
}

{
  const horizon = 10;
  const firstBenefitAt = 100;
  results.finite_horizon_unknown = {
    horizon,
    first_benefit_at: firstBenefitAt,
    benefit_observable_within_horizon: firstBenefitAt <= horizon,
    candidate_status: firstBenefitAt <= horizon ? 'evaluable' : 'provisional',
    conclusion: 'Finite early experience cannot certify a benefit that first appears beyond the evaluation horizon.',
  };
}

{
  const totalDelta = 0.05;
  const budgets = { prop: 0.01, select: 0.01, safe: 0.01, opt: 0.01, stable: 0.01 };
  const sum = Object.values(budgets).reduce((a, b) => a + b, 0);
  const horizon = 100;
  results.failure_budget_allocation = {
    total_delta: totalDelta,
    stage_budgets: budgets,
    sum,
    within_total: sum <= totalDelta,
    per_step_safe_delta: budgets.safe / horizon,
    conclusion: 'Stage and time failure budgets must be allocated explicitly; one delta cannot be reused.',
  };
}

{
  const priorSafe = ['wait', 'probe_move'];
  const threshold = 0.95;
  const candidate = { name: 'move', survival_lower_bound: 0.99 };
  const unknown = { name: 'jump', survival_lower_bound: null };
  const safe = [...priorSafe];
  if (candidate.survival_lower_bound !== null && candidate.survival_lower_bound >= threshold) safe.push(candidate.name);
  if (unknown.survival_lower_bound !== null && unknown.survival_lower_bound >= threshold) safe.push(unknown.name);
  results.safe_exploration_domain = {
    prior_safe: priorSafe,
    survival_threshold: threshold,
    certified_candidate_included: safe.includes('move'),
    uncertified_candidate_excluded: !safe.includes('jump'),
    safe_action_set: safe,
    conclusion: 'Exploration is confined to prior-safe plus conservatively certified actions; no oracle transition access is needed.',
  };
}

{
  const intensities = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
  const maxSafeStep = 0.1000001;
  const steps = intensities.slice(1).map((x, i) => x - intensities[i]);
  results.safe_action_bootstrapping = {
    intensities,
    max_safe_step: maxSafeStep,
    steps,
    all_steps_inside_envelope: steps.every(x => x <= maxSafeStep),
    fast_action_reachable_without_fatal_exploration: intensities[intensities.length - 1] === 1 && steps.every(x => x <= maxSafeStep),
    condition: 'Continuous intensity plus a known safety envelope permits gradual certification; otherwise global optimality is not guaranteed.',
  };
}

fs.writeFileSync('D:/试验/verify/theory_certificates.json', JSON.stringify(results, null, 2));
console.log(JSON.stringify(results, null, 2));
