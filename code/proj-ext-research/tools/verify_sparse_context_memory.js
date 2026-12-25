// Non-Python end-to-end audit of append-only sparse context memory.
const { readEvents } = require("./verify_temporal_git.js");

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
class SparseContextMemory {
  constructor(order, categories, alpha = 0.5, hotCapacity = 64) {
    this.order = order; this.categories = categories; this.alpha = alpha; this.hotCapacity = hotCapacity;
    this.tables = Array.from({ length: order + 1 }, () => new Map());
    this.tables[0].set("", Array(categories).fill(0));
    this.hot = new Map(); this.evictions = 0; this.entries = 0;
  }
  key(context, depth) { return context.slice(context.length - depth).join(","); }
  counts(context, depth) { return this.tables[depth].get(this.key(context, depth)); }
  predict(context) {
    for (let depth = this.order; depth >= 0; depth--) {
      const row = this.counts(context, depth);
      if (!row) continue;
      const total = row.reduce((s, x) => s + x, 0);
      const probs = row.map(x => (x + this.alpha) / (total + this.alpha * this.categories));
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      this.hot.set(`${depth}:${this.key(context, depth)}`, true);
      while (this.hot.size > this.hotCapacity) this.hot.delete(this.hot.keys().next().value);
      return { probs, top: best, depth };
    }
    throw new Error("missing unigram row");
  }
  observe(context, target) {
    for (let depth = 0; depth < this.tables.length; depth++) {
      const key = this.key(context, depth);
      let row = this.tables[depth].get(key);
      if (!row) { row = Array(this.categories).fill(0); this.tables[depth].set(key, row); this.entries++; }
      row[target]++;
    }
  }
}
class VariableOrderBayesMemory {
  constructor(maxOrder, categories, alpha = 0.5, hotCapacity = 64) {
    this.order = maxOrder; this.categories = categories; this.alpha = alpha; this.hotCapacity = hotCapacity;
    this.tables = Array.from({ length: maxOrder + 1 }, () => new Map());
    this.tables[0].set("", Array(categories).fill(0));
    this.logWeights = Array(maxOrder + 1).fill(-Math.log(maxOrder + 1));
    this.hot = new Map(); this.evictions = 0; this.entries = 0;
  }
  key(context, depth) { return context.slice(context.length - depth).join(","); }
  counts(context, depth) { return this.tables[depth].get(this.key(context, depth)); }
  componentProbabilities(context, depth) {
    const row = this.counts(context, depth) || Array(this.categories).fill(0);
    const total = row.reduce((s, x) => s + x, 0);
    return row.map(x => (x + this.alpha) / (total + this.alpha * this.categories));
  }
  weights() {
    const max = Math.max(...this.logWeights), raw = this.logWeights.map(x => Math.exp(x - max)), total = raw.reduce((s, x) => s + x, 0);
    return raw.map(x => x / total);
  }
  predict(context) {
    const components = Array.from({ length: this.order + 1 }, (_, depth) => this.componentProbabilities(context, depth));
    const weights = this.weights();
    const probs = Array.from({ length: this.categories }, (_, x) => components.reduce((s, p, depth) => s + weights[depth] * p[x], 0));
    let top = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
    for (let depth = 0; depth < this.tables.length; depth++) {
      this.hot.set(`${depth}:${this.key(context, depth)}`, true);
      while (this.hot.size > this.hotCapacity) this.hot.delete(this.hot.keys().next().value);
    }
    return { probs, top, components, weights };
  }
  observe(context, target) {
    for (let depth = 0; depth < this.tables.length; depth++) {
      const probs = this.componentProbabilities(context, depth);
      this.logWeights[depth] += Math.log(probs[target]);
      const key = this.key(context, depth);
      let row = this.tables[depth].get(key);
      if (!row) { row = Array(this.categories).fill(0); this.tables[depth].set(key, row); this.entries++; }
      row[target]++;
    }
    const max = Math.max(...this.logWeights);
    const total = this.logWeights.reduce((s, x) => s + Math.exp(x - max), 0);
    const normalizer = max + Math.log(total);
    this.logWeights = this.logWeights.map(x => x - normalizer);
  }
}
class ContinuousShareContextMemory {
  constructor(maxOrder, categories, alpha = 0.5, hotCapacity = 64, growing = false) {
    this.order = maxOrder; this.categories = categories; this.alpha = alpha; this.hotCapacity = hotCapacity; this.growing = growing;
    this.tables = Array.from({ length: maxOrder + 1 }, () => new Map());
    this.tables[0].set("", Array(categories).fill(0));
    this.coeff = Array.from({ length: maxOrder + 1 }, () => Float64Array.of(1 / (maxOrder + 1)));
    this.steps = 0; this.normalizationError = 0;
    this.hot = new Map(); this.evictions = 0; this.entries = 0;
  }
  key(context, depth) { return context.slice(context.length - depth).join(","); }
  counts(context, depth) { return this.tables[depth].get(this.key(context, depth)); }
  componentProbabilities(context, depth) {
    const row = this.counts(context, depth) || Array(this.categories).fill(0);
    const total = row.reduce((s, x) => s + x, 0);
    return row.map(x => (x + this.alpha) / (total + this.alpha * this.categories));
  }
  transition() {
    const states = this.tables.length, degree = this.coeff[0].length - 1, mass = new Float64Array(degree + 1);
    for (const row of this.coeff) for (let r = 0; r <= degree; r++) mass[r] += row[r];
    const next = Array.from({ length: states }, () => new Float64Array(degree + 2));
    for (let i = 0; i < states; i++) for (let r = 0; r <= degree; r++) {
      const c = this.coeff[i][r], stay = (degree + 1 - r) / (degree + 1), share = mass[r] / states;
      next[i][r] += c * stay;
      next[i][r + 1] += share * (r + 1) / (degree + 1);
    }
    this.coeff = next;
  }
  weights() {
    const degree = this.coeff[0].length - 1;
    return this.coeff.map(row => row.reduce((s, x) => s + x, 0) / (degree + 1));
  }
  predict(context) {
    if (this.growing && this.steps > 0 && this.tables.length <= this.steps) {
      this.tables.push(new Map());
      this.coeff.push(new Float64Array(this.coeff[0].length).fill(0));
    }
    if (this.steps > 0) this.transition();
    const components = Array.from({ length: this.tables.length }, (_, depth) => this.componentProbabilities(context, depth));
    const weights = this.weights();
    const probs = Array.from({ length: this.categories }, (_, x) => components.reduce((s, p, depth) => s + weights[depth] * p[x], 0));
    let top = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
    for (let depth = 0; depth < this.tables.length; depth++) {
      this.hot.set(`${depth}:${this.key(context, depth)}`, true);
      while (this.hot.size > this.hotCapacity) this.hot.delete(this.hot.keys().next().value);
    }
    return { probs, top, components, weights };
  }
  observe(context, target) {
    for (let depth = 0; depth < this.tables.length; depth++) {
      const probs = this.componentProbabilities(context, depth), likelihood = probs[target];
      for (let r = 0; r < this.coeff[depth].length; r++) this.coeff[depth][r] *= likelihood;
      const key = this.key(context, depth);
      let row = this.tables[depth].get(key);
      if (!row) { row = Array(this.categories).fill(0); this.tables[depth].set(key, row); this.entries++; }
      row[target]++;
    }
    let total = 0;
    for (const row of this.coeff) for (const x of row) total += x;
    const degree = this.coeff[0].length - 1, normalizer = total / (degree + 1);
    for (const row of this.coeff) for (let r = 0; r < row.length; r++) row[r] /= normalizer;
    let mass = 0;
    for (const row of this.coeff) for (const x of row) mass += x;
    this.normalizationError = Math.max(this.normalizationError, Math.abs(mass / (degree + 1) - 1));
    this.steps++;
  }
}
class GrowingGridContextMemory {
  constructor(categories, alphas = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25], alpha = 0.5, hotCapacity = 64) {
    this.categories = categories; this.alphas = alphas; this.alpha = alpha; this.hotCapacity = hotCapacity;
    this.tables = [new Map()]; this.tables[0].set("", Array(categories).fill(0));
    this.joint = alphas.map(() => Float64Array.of(1 / alphas.length));
    this.steps = 0; this.normalizationError = 0;
    this.hot = new Map(); this.entries = 0;
  }
  key(context, depth) { return context.slice(context.length - depth).join(","); }
  counts(context, depth) { return this.tables[depth].get(this.key(context, depth)); }
  componentProbabilities(context, depth) {
    const row = this.counts(context, depth) || Array(this.categories).fill(0);
    const total = row.reduce((s, x) => s + x, 0);
    return row.map(x => (x + this.alpha) / (total + this.alpha * this.categories));
  }
  ensureDepth() {
    if (this.steps > 0 && this.tables.length <= this.steps) {
      this.tables.push(new Map());
      this.joint = this.joint.map(row => { const next = new Float64Array(row.length + 1); next.set(row); return next; });
    }
  }
  transition() {
    const states = this.tables.length;
    this.joint = this.joint.map((row, j) => {
      const mass = row.reduce((s, x) => s + x, 0), alpha = this.alphas[j], next = new Float64Array(states);
      for (let depth = 0; depth < states; depth++) next[depth] = (1 - alpha) * row[depth] + alpha * mass / states;
      return next;
    });
  }
  weights() {
    const weights = Array(this.tables.length).fill(0);
    for (const row of this.joint) for (let depth = 0; depth < weights.length; depth++) weights[depth] += row[depth];
    return weights;
  }
  predict(context) {
    this.ensureDepth();
    if (this.steps > 0) this.transition();
    const components = Array.from({ length: this.tables.length }, (_, depth) => this.componentProbabilities(context, depth));
    const weights = this.weights();
    const probs = Array.from({ length: this.categories }, (_, x) => components.reduce((s, p, depth) => s + weights[depth] * p[x], 0));
    let top = 0;
    for (let i = 1; i < probs.length; i++) if (probs[i] > probs[top]) top = i;
    for (let depth = 0; depth < this.tables.length; depth++) {
      this.hot.set(`${depth}:${this.key(context, depth)}`, true);
      while (this.hot.size > this.hotCapacity) this.hot.delete(this.hot.keys().next().value);
    }
    return { probs, top, components, weights };
  }
  observe(context, target) {
    for (let depth = 0; depth < this.tables.length; depth++) {
      const likelihood = this.componentProbabilities(context, depth)[target];
      for (const row of this.joint) row[depth] *= likelihood;
      const key = this.key(context, depth);
      let row = this.tables[depth].get(key);
      if (!row) { row = Array(this.categories).fill(0); this.tables[depth].set(key, row); this.entries++; }
      row[target]++;
    }
    const total = this.joint.reduce((s, row) => s + row.reduce((v, x) => v + x, 0), 0);
    for (const row of this.joint) for (let depth = 0; depth < row.length; depth++) row[depth] /= total;
    const mass = this.joint.reduce((s, row) => s + row.reduce((v, x) => v + x, 0), 0);
    this.normalizationError = Math.max(this.normalizationError, Math.abs(mass - 1));
    this.steps++;
  }
}
class SuffixAutomaton {
  constructor(sequence = []) {
    this.next = [new Map()]; this.link = [-1]; this.len = [0]; this.last = 0; this.prefixState = [];
    for (const symbol of sequence) this.extend(symbol);
  }
  extend(symbol) {
    const cur = this.next.length;
    this.next.push(new Map()); this.link.push(0); this.len.push(this.len[this.last] + 1);
    let p = this.last;
    while (p !== -1 && !this.next[p].has(symbol)) { this.next[p].set(symbol, cur); p = this.link[p]; }
    if (p === -1) this.link[cur] = 0;
    else {
      const q = this.next[p].get(symbol);
      if (this.len[p] + 1 === this.len[q]) this.link[cur] = q;
      else {
        const clone = this.next.length;
        this.next.push(new Map(this.next[q])); this.link.push(this.link[q]); this.len.push(this.len[p] + 1);
        while (p !== -1 && this.next[p].get(symbol) === q) { this.next[p].set(symbol, clone); p = this.link[p]; }
        this.link[q] = this.link[cur] = clone;
      }
    }
    this.last = cur;
    this.prefixState.push(cur);
  }
  followingCounts(sequence) {
    const direct = this.next.map(() => new Map());
    for (let position = 0; position + 1 < sequence.length; position++) {
      const row = direct[this.prefixState[position]], symbol = sequence[position + 1];
      row.set(symbol, (row.get(symbol) || 0) + 1);
    }
    const buckets = new Int32Array(sequence.length + 1);
    for (let state = 0; state < this.next.length; state++) buckets[this.len[state]]++;
    for (let length = 1; length < buckets.length; length++) buckets[length] += buckets[length - 1];
    const order = new Int32Array(this.next.length);
    for (let state = this.next.length - 1; state >= 0; state--) order[--buckets[this.len[state]]] = state;
    for (let index = order.length - 1; index >= 0; index--) {
      const state = order[index];
      if (this.link[state] >= 0) {
        const target = direct[this.link[state]];
        for (const [symbol, count] of direct[state]) target.set(symbol, (target.get(symbol) || 0) + count);
      }
    }
    return direct;
  }
  depthCounts(sequence) {
    const following = this.followingCounts(sequence), unigram = new Map();
    for (const symbol of sequence) unigram.set(symbol, (unigram.get(symbol) || 0) + 1);
    const counts = Array(sequence.length + 1);
    counts[0] = unigram;
    let state = this.last;
    while (state > 0) {
      const minimum = this.len[this.link[state]] + 1, maximum = this.len[state];
      for (let depth = minimum; depth <= maximum; depth++) counts[depth] = following[state];
      state = this.link[state];
    }
    return counts;
  }
}
class OnlineSuffixAutomaton {
  constructor() {
    this.next = [new Map()]; this.link = [-1]; this.len = [0]; this.last = 0;
    this.following = [new Map()]; this.unigram = new Map(); this.followingUpdates = 0;
  }
  addFollowing(symbol) {
    for (let state = this.last; state !== -1; state = this.link[state]) {
      const row = this.following[state];
      row.set(symbol, (row.get(symbol) || 0) + 1);
      this.followingUpdates++;
    }
  }
  extend(symbol) {
    const cur = this.next.length;
    this.next.push(new Map()); this.link.push(0); this.len.push(this.len[this.last] + 1); this.following.push(new Map());
    let p = this.last;
    while (p !== -1 && !this.next[p].has(symbol)) { this.next[p].set(symbol, cur); p = this.link[p]; }
    if (p === -1) this.link[cur] = 0;
    else {
      const q = this.next[p].get(symbol);
      if (this.len[p] + 1 === this.len[q]) this.link[cur] = q;
      else {
        const clone = this.next.length;
        this.next.push(new Map(this.next[q])); this.link.push(this.link[q]); this.len.push(this.len[p] + 1); this.following.push(new Map(this.following[q]));
        while (p !== -1 && this.next[p].get(symbol) === q) { this.next[p].set(symbol, clone); p = this.link[p]; }
        this.link[q] = this.link[cur] = clone;
      }
    }
    this.last = cur;
    this.unigram.set(symbol, (this.unigram.get(symbol) || 0) + 1);
  }
  observe(symbol) { this.addFollowing(symbol); this.extend(symbol); }
  depthCounts() {
    const counts = Array(this.len[this.last] + 1);
    counts[0] = this.unigram;
    let state = this.last;
    while (state > 0) {
      const minimum = this.len[this.link[state]] + 1, maximum = this.len[state];
      for (let depth = minimum; depth <= maximum; depth++) counts[depth] = this.following[state];
      state = this.link[state];
    }
    return counts;
  }
  depthGroups() {
    const groups = [{ minimum: 0, maximum: 0, row: this.unigram }];
    let state = this.last;
    while (state > 0) {
      groups.push({ minimum: this.len[this.link[state]] + 1, maximum: this.len[state], row: this.following[state] });
      state = this.link[state];
    }
    return groups.sort((a, b) => a.minimum - b.minimum);
  }
}
function verifyOnlineSamCounts() {
  let maxError = 0, checks = 0, maxFollowingUpdates = 0;
  for (let seed = 1; seed <= 10; seed++) {
    const rng = mulberry32(20261126 + seed), sequence = Array.from({ length: 80 }, () => Math.floor(rng() * 4)), online = new OnlineSuffixAutomaton();
    for (let length = 1; length <= sequence.length; length++) {
      online.observe(sequence[length - 1]);
      const expected = new SuffixAutomaton(sequence.slice(0, length)).depthCounts(sequence.slice(0, length)), actual = online.depthCounts();
      for (let depth = 0; depth <= length; depth++) for (let symbol = 0; symbol < 4; symbol++) {
        maxError = Math.max(maxError, Math.abs((actual[depth].get(symbol) || 0) - (expected[depth].get(symbol) || 0)));
        checks++;
      }
    }
    maxFollowingUpdates = Math.max(maxFollowingUpdates, online.followingUpdates);
  }
  if (maxError !== 0) throw new Error("online suffix automaton counts disagree with exact offline rebuild");
  return { maxError, checks, maxFollowingUpdates };
}
class LinkCutForest {
  constructor() {
    this.fa = [-1]; this.ch = [[-1, -1]]; this.val = [new Map()]; this.lazy = [new Map()];
  }
  newNode(copy = null) {
    const node = this.fa.length;
    this.fa.push(-1); this.ch.push([-1, -1]);
    this.val.push(copy instanceof Map ? new Map(copy) : new Map());
    this.lazy.push(new Map());
    return node;
  }
  isRoot(node) { const parent = this.fa[node]; return parent < 0 || (this.ch[parent][0] !== node && this.ch[parent][1] !== node); }
  apply(node, symbol) { this.applyCount(node, symbol, 1); }
  applyCount(node, symbol, count) {
    this.val[node].set(symbol, (this.val[node].get(symbol) || 0) + count);
    this.lazy[node].set(symbol, (this.lazy[node].get(symbol) || 0) + count);
  }
  push(node) {
    if (this.lazy[node].size) {
      for (const [symbol, count] of this.lazy[node]) {
        if (this.ch[node][0] >= 0) this.applyCount(this.ch[node][0], symbol, count);
        if (this.ch[node][1] >= 0) this.applyCount(this.ch[node][1], symbol, count);
      }
      this.lazy[node].clear();
    }
  }
  rotate(node) {
    const parent = this.fa[node], grand = this.fa[parent];
    if (!this.isRoot(parent)) {
      if (this.ch[grand][0] === parent) this.ch[grand][0] = node;
      else this.ch[grand][1] = node;
    }
    this.fa[node] = grand;
    if (this.ch[parent][0] === node) {
      this.ch[parent][0] = this.ch[node][1];
      if (this.ch[parent][0] >= 0) this.fa[this.ch[parent][0]] = parent;
      this.ch[node][1] = parent;
    } else {
      this.ch[parent][1] = this.ch[node][0];
      if (this.ch[parent][1] >= 0) this.fa[this.ch[parent][1]] = parent;
      this.ch[node][0] = parent;
    }
    this.fa[parent] = node;
  }
  splay(node) {
    const stack = [];
    for (let current = node; current >= 0; current = this.fa[current]) {
      if (stack.length > this.fa.length) throw new Error(`Link-Cut parent cycle at node ${node}`);
      stack.push(current); if (this.isRoot(current)) break;
    }
    for (let i = stack.length - 1; i >= 0; i--) this.push(stack[i]);
    while (!this.isRoot(node)) {
      const parent = this.fa[node], grand = this.fa[parent];
      if (!this.isRoot(parent)) {
        if ((this.ch[parent][0] === node) === (this.ch[grand][0] === parent)) this.rotate(parent);
        else this.rotate(node);
      }
      this.rotate(node);
    }
  }
  access(node) {
    let last = -1;
    for (let current = node; current >= 0; current = this.fa[current]) {
      this.splay(current);
      this.ch[current][1] = last;
      if (last >= 0) this.fa[last] = current;
      last = current;
    }
    this.splay(node);
  }
  link(child, parent) { this.splay(child); this.fa[child] = parent; }
  cut(child, parent) {
    this.access(child); this.splay(parent);
    if (this.ch[parent][1] !== child) throw new Error("Link-Cut cut edge missing");
    this.ch[parent][1] = -1; this.fa[child] = parent;
  }
  addToRoot(node, symbol) { this.access(node); this.apply(node, symbol); }
  point(node, symbol) { this.access(node); this.push(node); return this.val[node].get(symbol) || 0; }
  pointMap(node) { this.access(node); this.push(node); return new Map(this.val[node]); }
}
class LctSuffixAutomaton {
  constructor() {
    this.next = [new Map()]; this.link = [-1]; this.len = [0]; this.last = 0; this.forest = new LinkCutForest();
    this.unigram = new Map(); this.pathUpdates = 0;
  }
  addFollowing(symbol) { this.forest.addToRoot(this.last, symbol); this.pathUpdates++; }
  extend(symbol) {
    const cur = this.next.length;
    this.next.push(new Map()); this.link.push(0); this.len.push(this.len[this.last] + 1); this.forest.newNode();
    let p = this.last;
    while (p !== -1 && !this.next[p].has(symbol)) { this.next[p].set(symbol, cur); p = this.link[p]; }
    if (p === -1) this.link[cur] = 0;
    else {
      const q = this.next[p].get(symbol);
      if (this.len[p] + 1 === this.len[q]) this.link[cur] = q;
      else {
        const clone = this.next.length, oldParent = this.link[q];
        this.next.push(new Map(this.next[q])); this.link.push(oldParent); this.len.push(this.len[p] + 1);
        this.forest.newNode(this.forest.pointMap(q));
        if (oldParent >= 0) { this.forest.cut(q, oldParent); this.forest.link(clone, oldParent); }
        this.forest.link(q, clone);
        while (p !== -1 && this.next[p].get(symbol) === q) { this.next[p].set(symbol, clone); p = this.link[p]; }
        this.link[q] = this.link[cur] = clone;
      }
    }
    this.forest.link(cur, this.link[cur]);
    this.last = cur;
    this.unigram.set(symbol, (this.unigram.get(symbol) || 0) + 1);
  }
  observe(symbol) { this.addFollowing(symbol); this.extend(symbol); }
  depthCounts() {
    const counts = Array(this.len[this.last] + 1);
    counts[0] = this.unigram;
    let state = this.last;
    while (state > 0) {
      const minimum = this.len[this.link[state]] + 1, maximum = this.len[state];
      for (let depth = minimum; depth <= maximum; depth++) counts[depth] = this.forest.pointMap(state);
      state = this.link[state];
    }
    return counts;
  }
  depthGroups() {
    const groups = [{ minimum: 0, maximum: 0, row: this.unigram }];
    let state = this.last;
    while (state > 0) {
      groups.push({ minimum: this.len[this.link[state]] + 1, maximum: this.len[state], row: this.forest.pointMap(state) });
      state = this.link[state];
    }
    return groups.sort((a, b) => a.minimum - b.minimum);
  }
}
function verifyLctSamCounts() {
  let maxError = 0, checks = 0, stateChecks = 0, transitionChecks = 0;
  for (let seed = 1; seed <= 10; seed++) {
    const rng = mulberry32(20261126 + seed), sequence = Array.from({ length: 80 }, () => Math.floor(rng() * 4));
    const lct = new LctSuffixAutomaton(), online = new OnlineSuffixAutomaton();
    for (let length = 1; length <= sequence.length; length++) {
      const symbol = sequence[length - 1];
      lct.addFollowing(symbol); online.addFollowing(symbol);
      for (let state = 0; state < online.following.length; state++) {
        const actual = lct.forest.pointMap(state);
        for (let value = 0; value < 4; value++) {
          stateChecks++;
          if ((actual.get(value) || 0) !== (online.following[state].get(value) || 0)) throw new Error(`Link-Cut path-add mismatch seed=${seed} length=${length} state=${state} symbol=${value}`);
        }
      }
      lct.extend(symbol); online.extend(symbol);
      if (lct.len.join(",") !== online.len.join(",") || lct.link.join(",") !== online.link.join(",")) throw new Error(`Link-Cut SAM structure mismatch seed=${seed} length=${length}`);
      for (let state = 0; state < online.next.length; state++) {
        const actual = lct.forest.pointMap(state), actualNext = lct.next[state], expectedNext = online.next[state];
        for (let value = 0; value < 4; value++) {
          stateChecks++;
          if ((actual.get(value) || 0) !== (online.following[state].get(value) || 0)) throw new Error(`Link-Cut state mismatch seed=${seed} length=${length} state=${state} symbol=${value}`);
          transitionChecks++;
          if ((actualNext.get(value) ?? -1) !== (expectedNext.get(value) ?? -1)) throw new Error(`Link-Cut transition mismatch seed=${seed} length=${length} state=${state} symbol=${value}`);
        }
      }
      const expected = new SuffixAutomaton(sequence.slice(0, length)).depthCounts(sequence.slice(0, length)), actual = lct.depthCounts();
      for (let depth = 0; depth <= length; depth++) for (let value = 0; value < 4; value++) {
        checks++;
        const difference = Math.abs((actual[depth].get(value) || 0) - (expected[depth].get(value) || 0));
        maxError = Math.max(maxError, difference);
        if (difference !== 0) throw new Error(`Link-Cut offline mismatch seed=${seed} length=${length} depth=${depth} symbol=${value}`);
      }
    }
  }
  return { maxError, checks, stateChecks, transitionChecks };
}
function verifyLinkCutForest() {
  const rng = mulberry32(20261126), forest = new LinkCutForest(), parent = [-1], values = [new Map()];
  let checks = 0;
  for (let step = 0; step < 2000; step++) {
    const choice = rng();
    if (parent.length === 1) {
      const node = forest.newNode();
      parent.push(0); values.push(new Map()); forest.link(node, 0);
    } else if (choice < 0.45) {
      const node = Math.floor(rng() * parent.length), symbol = Math.floor(rng() * 4);
      forest.addToRoot(node, symbol);
      for (let current = node; current >= 0; current = parent[current]) values[current].set(symbol, (values[current].get(symbol) || 0) + 1);
    } else if (choice < 0.7) {
      const p = Math.floor(rng() * parent.length), node = forest.newNode();
      parent.push(p); values.push(new Map()); forest.link(node, p);
    } else {
      const q = 1 + Math.floor(rng() * (parent.length - 1)), oldParent = parent[q], copy = forest.pointMap(q), clone = forest.newNode(copy);
      forest.cut(q, oldParent); forest.link(clone, oldParent); forest.link(q, clone);
      parent.push(oldParent); values.push(new Map(copy)); parent[q] = clone;
    }
    for (let node = 0; node < parent.length; node++) {
      const actual = forest.pointMap(node);
      for (let symbol = 0; symbol < 4; symbol++) {
        checks++;
        if ((actual.get(symbol) || 0) !== (values[node].get(symbol) || 0)) throw new Error(`Link-Cut forest mismatch step=${step} node=${node} symbol=${symbol}`);
      }
    }
  }
  return { nodes: parent.length, checks };
}
function benchmarkLctSamUpdates() {
  const runOnline = size => {
    const sam = new OnlineSuffixAutomaton(), start = performance.now();
    for (let i = 0; i < size; i++) sam.observe(0);
    return { sam, ms: performance.now() - start };
  };
  const runLct = size => {
    const sam = new LctSuffixAutomaton(), start = performance.now();
    for (let i = 0; i < size; i++) sam.observe(0);
    return { sam, ms: performance.now() - start };
  };
  runOnline(200); runLct(200);
  const rows = [];
  for (const size of [2000, 4000, 8000]) {
    const onlineTimes = [], lctTimes = [];
    let followingUpdates = 0, pathUpdates = 0;
    for (let round = 0; round < 3; round++) {
      const first = round % 2 === 0 ? runOnline(size) : runLct(size), second = round % 2 === 0 ? runLct(size) : runOnline(size);
      const online = round % 2 === 0 ? first : second, lct = round % 2 === 0 ? second : first;
      onlineTimes.push(online.ms); lctTimes.push(lct.ms);
      followingUpdates = online.sam.followingUpdates; pathUpdates = lct.sam.pathUpdates;
      if (online.sam.len.join(",") !== lct.sam.len.join(",") || online.sam.link.join(",") !== lct.sam.link.join(",")) throw new Error(`Link-Cut unary SAM structure mismatch T=${size}`);
    }
    const median = values => values.slice().sort((a, b) => a - b)[1];
    const row = { size, onlineMs: median(onlineTimes), lctMs: median(lctTimes), onlineRangeMs: onlineTimes, lctRangeMs: lctTimes, followingUpdates, pathUpdates };
    rows.push(row);
    console.log(`unary SAM update T=${size}: OnlineSAM median=${row.onlineMs.toFixed(3)} ms range=${onlineTimes.map(x => x.toFixed(3)).join("/")}, node-updates=${followingUpdates}; LCT median=${row.lctMs.toFixed(3)} ms range=${lctTimes.map(x => x.toFixed(3)).join("/")}, path-updates=${pathUpdates}`);
  }
  return rows;
}
class DenseSamGridReference {
  constructor(categories, alphas = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25], alpha = 0.5, sam = new OnlineSuffixAutomaton()) {
    this.categories = categories; this.alphas = alphas; this.alpha = alpha;
    this.joint = alphas.map(() => Float64Array.of(1 / alphas.length));
    this.history = []; this.steps = 0; this.normalizationError = 0; this.components = null;
    this.sam = sam;
    this.samStates = 1; this.samTransitions = 0; this.followingUpdates = 0;
  }
  ensureDepth() {
    if (this.steps > 0 && this.joint[0].length <= this.steps) this.joint = this.joint.map(row => { const next = new Float64Array(row.length + 1); next.set(row); return next; });
  }
  transition() {
    const states = this.joint[0].length;
    this.joint = this.joint.map((row, j) => {
      const mass = row.reduce((s, x) => s + x, 0), alpha = this.alphas[j], next = new Float64Array(states);
      for (let depth = 0; depth < states; depth++) next[depth] = (1 - alpha) * row[depth] + alpha * mass / states;
      return next;
    });
  }
  weights() {
    const weights = Array(this.joint[0].length).fill(0);
    for (const row of this.joint) for (let depth = 0; depth < weights.length; depth++) weights[depth] += row[depth];
    return weights;
  }
  predict() {
    this.ensureDepth();
    if (this.steps > 0) this.transition();
    const counts = this.sam.depthCounts();
    this.samStates = this.sam.next.length;
    this.samTransitions = this.sam.next.reduce((s, row) => s + row.size, 0);
    this.followingUpdates = this.sam.followingUpdates ?? null;
    this.pathUpdates = this.sam.pathUpdates ?? null;
    const componentByRow = new Map(), weightByRow = new Map();
    this.components = counts.map(row => {
      let component = componentByRow.get(row);
      if (component === undefined) {
        const total = [...row.values()].reduce((s, x) => s + x, 0);
        component = Array.from({ length: this.categories }, (_, symbol) => ((row.get(symbol) || 0) + this.alpha) / (total + this.alpha * this.categories));
        componentByRow.set(row, component);
      }
      return component;
    });
    const weights = this.weights();
    for (let depth = 0; depth < weights.length; depth++) {
      const row = counts[depth];
      weightByRow.set(row, (weightByRow.get(row) || 0) + weights[depth]);
    }
    const probs = Array(this.categories).fill(0);
    for (const [row, mass] of weightByRow) {
      const component = componentByRow.get(row);
      for (let symbol = 0; symbol < this.categories; symbol++) probs[symbol] += mass * component[symbol];
    }
    let top = 0;
    for (let symbol = 1; symbol < probs.length; symbol++) if (probs[symbol] > probs[top]) top = symbol;
    return { probs, top, components: this.components, weights };
  }
  observe(target) {
    if (!this.components) this.predict();
    for (let depth = 0; depth < this.components.length; depth++) {
      const likelihood = this.components[depth][target];
      for (const row of this.joint) row[depth] *= likelihood;
    }
    const total = this.joint.reduce((s, row) => s + row.reduce((v, x) => v + x, 0), 0);
    for (const row of this.joint) for (let depth = 0; depth < row.length; depth++) row[depth] /= total;
    const mass = this.joint.reduce((s, row) => s + row.reduce((v, x) => v + x, 0), 0);
    this.normalizationError = Math.max(this.normalizationError, Math.abs(mass - 1));
    this.sam.observe(target); this.history.push(target); this.components = null; this.steps++;
  }
}
class LazyWeightTree {
  constructor(value = 0) {
    this.size = 1; this.length = 1;
    this.sum = new Float64Array(2); this.mul = new Float64Array(2); this.add = new Float64Array(2);
    this.sum[1] = value; this.mul[1] = 1;
  }
  ensureLength(length) {
    if (length <= this.size) { this.length = length; return; }
    const values = new Float64Array(length);
    this.materialize(1, 0, this.size, values);
    let size = 1;
    while (size < length) size *= 2;
    this.size = size; this.length = length;
    this.sum = new Float64Array(2 * size); this.mul = new Float64Array(2 * size); this.add = new Float64Array(2 * size);
    this.mul.fill(1);
    for (let i = 0; i < length; i++) this.sum[size + i] = values[i];
    for (let node = size - 1; node >= 1; node--) this.sum[node] = this.sum[node * 2] + this.sum[node * 2 + 1];
  }
  materialize(node, start, end, out) {
    if (end - start === 1) { out[start] = this.sum[node]; this.mul[node] = 1; this.add[node] = 0; return; }
    this.push(node, start, end);
    const middle = (start + end) >> 1;
    this.materialize(node * 2, start, middle, out); this.materialize(node * 2 + 1, middle, end, out);
  }
  appendZero() { this.ensureLength(this.length + 1); }
  apply(node, start, end, mul, add) {
    this.sum[node] = this.sum[node] * mul + add * (end - start);
    this.mul[node] *= mul; this.add[node] = this.add[node] * mul + add;
  }
  push(node, start, end) {
    if (this.mul[node] === 1 && this.add[node] === 0) return;
    const middle = (start + end) >> 1;
    this.apply(node * 2, start, middle, this.mul[node], this.add[node]);
    this.apply(node * 2 + 1, middle, end, this.mul[node], this.add[node]);
    this.mul[node] = 1; this.add[node] = 0;
  }
  rangeApply(left, right, mul, add, node = 1, start = 0, end = this.size) {
    if (right <= start || end <= left) return;
    if (left <= start && end <= right) { this.apply(node, start, end, mul, add); return; }
    this.push(node, start, end);
    const middle = (start + end) >> 1;
    this.rangeApply(left, right, mul, add, node * 2, start, middle);
    this.rangeApply(left, right, mul, add, node * 2 + 1, middle, end);
    this.sum[node] = this.sum[node * 2] + this.sum[node * 2 + 1];
  }
  rangeMultiply(left, right, value) { this.rangeApply(left, right, value, 0); }
  rangeSum(left, right, node = 1, start = 0, end = this.size) {
    if (right <= start || end <= left) return 0;
    if (left <= start && end <= right) return this.sum[node];
    this.push(node, start, end);
    const middle = (start + end) >> 1;
    return this.rangeSum(left, right, node * 2, start, middle) + this.rangeSum(left, right, node * 2 + 1, middle, end);
  }
  partitionSums(groups) {
    const sums = Array(groups.length).fill(0);
    let group = 0;
    const visit = (node, start, end) => {
      if (start >= this.length) return;
      if (end - start === 1) {
        while (start > groups[group].maximum) group++;
        sums[group] += this.sum[node];
        return;
      }
      this.push(node, start, end);
      const middle = (start + end) >> 1;
      visit(node * 2, start, middle); visit(node * 2 + 1, middle, end);
    };
    visit(1, 0, this.size);
    if (groups[group].maximum !== this.length - 1) throw new Error(`Lazy weight partition does not cover active depths: group=${group}, groups=${groups.length}, length=${this.length}, size=${this.size}`);
    return sums;
  }
  partitionMultiply(groups, values) {
    let group = 0;
    const visit = (node, start, end) => {
      if (start >= this.length) return;
      if (end - start === 1) {
        while (start > groups[group].maximum) group++;
        this.apply(node, start, end, values[group], 0);
        return;
      }
      this.push(node, start, end);
      const middle = (start + end) >> 1;
      visit(node * 2, start, middle); visit(node * 2 + 1, middle, end);
      this.sum[node] = this.sum[node * 2] + this.sum[node * 2 + 1];
    };
    visit(1, 0, this.size);
    if (groups[group].maximum !== this.length - 1) throw new Error(`Lazy weight partition does not cover active depths: group=${group}, groups=${groups.length}, length=${this.length}, size=${this.size}`);
  }
  total() { return this.sum[1]; }
}
class SamGridGrowingContextMemory {
  constructor(categories, alphas = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.25], alpha = 0.5, sam = new OnlineSuffixAutomaton()) {
    this.categories = categories; this.alphas = alphas; this.alpha = alpha;
    this.joint = alphas.map(() => new LazyWeightTree(1 / alphas.length));
    this.history = []; this.steps = 0; this.normalizationError = 0; this.components = null; this.groups = null; this.groupWeights = null;
    this.sam = sam;
    this.samStates = 1; this.samTransitions = 0; this.followingUpdates = 0;
  }
  ensureDepth() {
    if (this.steps > 0 && this.joint[0].length <= this.steps) for (const tree of this.joint) tree.appendZero();
  }
  transition() {
    const states = this.joint[0].length;
    for (let j = 0; j < this.joint.length; j++) {
      const mass = this.joint[j].total(), alpha = this.alphas[j];
      this.joint[j].rangeApply(0, states, 1 - alpha, alpha * mass / states);
    }
  }
  weights() { return this.groupWeights === null ? [] : this.groupWeights.slice(); }
  linearGroups(groups) { const tree = this.joint[0]; return groups.length * Math.max(1, Math.log2(tree.size)) > tree.length; }
  predict() {
    if (this.categories === 1) {
      this.groups = [{ minimum: 0, maximum: this.steps, row: this.sam.unigram }];
      this.components = [[1]]; this.groupWeights = [1];
      this.samStates = this.steps + 1;
      this.samTransitions = this.steps;
      this.followingUpdates = 0;
      this.pathUpdates = 0;
      return { probs: [1], top: 0, components: this.components, weights: this.groupWeights, intervals: [[0, this.steps]] };
    }
    this.ensureDepth();
    if (this.steps > 0) this.transition();
    const groups = this.sam.depthGroups();
    this.groups = groups;
    this.samStates = this.sam.next.length;
    this.samTransitions = this.sam.next.reduce((s, row) => s + row.size, 0);
    this.followingUpdates = this.sam.followingUpdates ?? null;
    this.pathUpdates = this.sam.pathUpdates ?? null;
    this.components = groups.map(group => {
      const row = group.row, total = [...row.values()].reduce((s, x) => s + x, 0);
      return Array.from({ length: this.categories }, (_, symbol) => ((row.get(symbol) || 0) + this.alpha) / (total + this.alpha * this.categories));
    });
    if (this.linearGroups(groups)) {
      this.groupWeights = Array(groups.length).fill(0);
      for (const tree of this.joint) {
        const sums = tree.partitionSums(groups);
        for (let group = 0; group < groups.length; group++) this.groupWeights[group] += sums[group];
      }
    } else {
      this.groupWeights = groups.map(group => this.joint.reduce((s, tree) => s + tree.rangeSum(group.minimum, group.maximum + 1), 0));
    }
    const probs = Array(this.categories).fill(0);
    for (let i = 0; i < groups.length; i++) for (let symbol = 0; symbol < this.categories; symbol++) probs[symbol] += this.groupWeights[i] * this.components[i][symbol];
    let top = 0;
    for (let symbol = 1; symbol < probs.length; symbol++) if (probs[symbol] > probs[top]) top = symbol;
    return { probs, top, components: this.components, weights: this.groupWeights, intervals: groups.map(group => [group.minimum, group.maximum]) };
  }
  observe(target) {
    if (this.categories === 1) {
      if (target !== 0) throw new Error("invalid unary symbol");
      if (!this.components) this.predict();
      this.history.push(0); this.components = null; this.steps++;
      return;
    }
    if (!this.components) this.predict();
    if (this.linearGroups(this.groups)) {
      const likelihoods = this.components.map(component => component[target]);
      for (const tree of this.joint) tree.partitionMultiply(this.groups, likelihoods);
    } else {
      for (let i = 0; i < this.groups.length; i++) {
        const likelihood = this.components[i][target], group = this.groups[i];
        for (const tree of this.joint) tree.rangeMultiply(group.minimum, group.maximum + 1, likelihood);
      }
    }
    const total = this.joint.reduce((s, tree) => s + tree.total(), 0), states = this.joint[0].length;
    for (const tree of this.joint) tree.rangeApply(0, states, 1 / total, 0);
    const mass = this.joint.reduce((s, tree) => s + tree.total(), 0);
    this.normalizationError = Math.max(this.normalizationError, Math.abs(mass - 1));
    this.sam.observe(target); this.history.push(target); this.components = null; this.steps++;
  }
}
function denseSamGridPredict(memory) {
  memory.ensureDepth();
  if (memory.steps > 0) memory.transition();
  const counts = memory.sam.depthCounts();
  memory.components = counts.map(row => {
    const total = [...row.values()].reduce((s, x) => s + x, 0);
    return Array.from({ length: memory.categories }, (_, symbol) => ((row.get(symbol) || 0) + memory.alpha) / (total + memory.alpha * memory.categories));
  });
  const weights = memory.weights();
  const probs = Array.from({ length: memory.categories }, (_, symbol) => memory.components.reduce((s, p, depth) => s + weights[depth] * p[symbol], 0));
  let top = 0;
  for (let symbol = 1; symbol < probs.length; symbol++) if (probs[symbol] > probs[top]) top = symbol;
  return { probs, top, components: memory.components, weights };
}
function verifySamGridAggregation() {
  let maxError = 0, checks = 0, linearCases = 0;
  const audit = (sequence, label) => {
    const aggregated = new SamGridGrowingContextMemory(4), dense = new DenseSamGridReference(4);
    for (const target of sequence) {
      const pa = aggregated.predict(), pd = denseSamGridPredict(dense);
      if (aggregated.linearGroups(aggregated.groups)) linearCases++;
      if (pa.top !== pd.top) throw new Error(`SAM grid aggregation top-1 mismatch ${label} step=${aggregated.steps}`);
      for (let symbol = 0; symbol < 4; symbol++) {
        checks++;
        maxError = Math.max(maxError, Math.abs(pa.probs[symbol] - pd.probs[symbol]));
      }
      let cursor = 0;
      for (let group = 0; group < pa.weights.length; group++) {
        const [minimum, maximum] = pa.intervals[group];
        if (minimum !== cursor || maximum < minimum || maximum >= pd.weights.length) throw new Error(`SAM grid aggregation interval mismatch ${label} step=${aggregated.steps}`);
        cursor = maximum + 1;
        const denseWeight = pd.weights.slice(minimum, maximum + 1).reduce((s, value) => s + value, 0);
        checks++;
        maxError = Math.max(maxError, Math.abs(pa.weights[group] - denseWeight));
        for (let symbol = 0; symbol < 4; symbol++) {
          checks++;
          maxError = Math.max(maxError, Math.abs(pa.components[group][symbol] - pd.components[minimum][symbol]));
        }
      }
      if (cursor !== pd.weights.length) throw new Error(`SAM grid aggregation missed depths ${label} step=${aggregated.steps}`);
      aggregated.observe(target); dense.observe(target);
    }
  };
  for (let seed = 1; seed <= 10; seed++) {
    const rng = mulberry32(20261126 + seed);
    audit(Array.from({ length: 80 }, () => Math.floor(rng() * 4)), `random-${seed}`);
    audit(Array(80).fill(seed % 4), `unary-${seed}`);
    audit(Array.from({ length: 80 }, (_, i) => i % 2), `alternating-${seed}`);
  }
  if (maxError > 1e-11 || linearCases === 0) throw new Error(`SAM grid aggregation exceeded tolerance or missed linear path: ${maxError}, linear-cases=${linearCases}`);
  return { maxError, checks, linearCases };
}
function verifyUnaryClosedForm() {
  let maxError = 0, checks = 0;
  for (const size of [1, 2, 5, 20, 100, 300]) {
    const aggregated = new SamGridGrowingContextMemory(1), dense = new DenseSamGridReference(1);
    for (let step = 0; step < size; step++) {
      const pa = aggregated.predict(), pd = denseSamGridPredict(dense);
      maxError = Math.max(maxError, Math.abs(pa.probs[0] - pd.probs[0]));
      checks++;
      if (pa.top !== pd.top || pa.probs[0] !== 1 || Math.abs(pa.probs[0] - 1) > 1e-12) throw new Error("unary closed-form prediction mismatch");
      if (aggregated.joint[0].length !== 1) throw new Error("unary fast path allocated depth weights");
      aggregated.observe(0); dense.observe(0);
    }
    aggregated.predict();
    if (aggregated.steps !== size || aggregated.normalizationError !== 0 || aggregated.samStates !== size + 1) throw new Error("unary fast path state mismatch");
  }
  return { maxError, checks };
}
function benchmarkSamGridAggregation() {
  const run = (sequence, dense, categories = 32) => {
    const memory = dense ? new DenseSamGridReference(categories) : new SamGridGrowingContextMemory(categories), start = performance.now();
    for (const target of sequence) {
      if (dense) denseSamGridPredict(memory); else memory.predict();
      memory.observe(target);
    }
    return { ms: performance.now() - start, activeStates: !dense && memory.categories === 1 ? memory.steps + 1 : new Set(memory.sam.depthCounts()).size };
  };
  const warmRng = mulberry32(20261126), warm = Array.from({ length: 100 }, () => Math.floor(warmRng() * 32));
  run(warm, true); run(warm, false);
  const rows = [];
  for (const size of [500, 1000, 2000]) {
    const rng = mulberry32(20261126 + size), sequence = Array.from({ length: size }, () => Math.floor(rng() * 32));
    const denseTimes = [], aggregatedTimes = [];
    let activeStates = 0;
    for (let round = 0; round < 3; round++) {
      const first = run(sequence, round % 2 === 0), second = run(sequence, round % 2 !== 0);
      const dense = round % 2 === 0 ? first : second, aggregated = round % 2 === 0 ? second : first;
      denseTimes.push(dense.ms); aggregatedTimes.push(aggregated.ms); activeStates = aggregated.activeStates;
    }
    const median = values => values.slice().sort((a, b) => a - b)[1];
    const row = { size, activeStates, denseMs: median(denseTimes), aggregatedMs: median(aggregatedTimes), denseRangeMs: denseTimes, aggregatedRangeMs: aggregatedTimes };
    rows.push(row);
    console.log(`SAM grid predict+observe T=${size}, V=32, active-states=${activeStates}: dense median=${row.denseMs.toFixed(3)} ms range=${denseTimes.map(x => x.toFixed(3)).join("/")}; aggregated median=${row.aggregatedMs.toFixed(3)} ms range=${aggregatedTimes.map(x => x.toFixed(3)).join("/")}; speedup=${(row.denseMs / row.aggregatedMs).toFixed(3)}x`);
  }
  const warmUnary = Array(100).fill(0);
  run(warmUnary, true, 1); run(warmUnary, false, 1);
  for (const size of [500, 1000, 2000]) {
    const sequence = Array(size).fill(0), denseTimes = [], aggregatedTimes = [];
    let activeStates = 0;
    for (let round = 0; round < 3; round++) {
      const first = run(sequence, round % 2 === 0, 1), second = run(sequence, round % 2 !== 0, 1);
      const dense = round % 2 === 0 ? first : second, aggregated = round % 2 === 0 ? second : first;
      denseTimes.push(dense.ms); aggregatedTimes.push(aggregated.ms); activeStates = aggregated.activeStates;
    }
    const median = values => values.slice().sort((a, b) => a - b)[1];
    const row = { family: "unary", size, categories: 1, activeStates, denseMs: median(denseTimes), aggregatedMs: median(aggregatedTimes), denseRangeMs: denseTimes, aggregatedRangeMs: aggregatedTimes };
    rows.push(row);
    console.log(`SAM grid adversarial unary T=${size}, V=1, active-states=${activeStates}: dense median=${row.denseMs.toFixed(3)} ms range=${denseTimes.map(x => x.toFixed(3)).join("/")}; adaptive-lazy median=${row.aggregatedMs.toFixed(3)} ms range=${aggregatedTimes.map(x => x.toFixed(3)).join("/")}; speedup=${(row.denseMs / row.aggregatedMs).toFixed(3)}x`);
  }
  return rows;
}
function verifySamCounts() {
  let maxError = 0, checks = 0;
  for (let seed = 1; seed <= 10; seed++) {
    const rng = mulberry32(20261126 + seed), sequence = Array.from({ length: 30 }, () => Math.floor(rng() * 4));
    for (let length = 1; length <= sequence.length; length++) {
      const history = sequence.slice(0, length), sam = new SuffixAutomaton(history), actual = sam.depthCounts(history);
      for (let depth = 0; depth <= length; depth++) {
        const expected = Array(4).fill(0);
        if (depth === 0) for (const symbol of history) expected[symbol]++;
        else {
          const suffix = history.slice(length - depth);
          for (let position = depth - 1; position + 1 < length; position++) {
            let match = true;
            for (let j = 0; j < depth; j++) if (history[position - depth + 1 + j] !== suffix[j]) match = false;
            if (match) expected[history[position + 1]]++;
          }
        }
        for (let symbol = 0; symbol < 4; symbol++) maxError = Math.max(maxError, Math.abs((actual[depth].get(symbol) || 0) - expected[symbol]));
        checks++;
      }
    }
  }
  if (maxError !== 0) throw new Error("suffix automaton depth counts disagree with naive exact tables");
  return { maxError, checks };
}
class FixedContextMemory {
  constructor(categories, capacity) { this.categories = categories; this.capacity = capacity; this.rows = new Map(); this.unigram = Array(categories).fill(0); this.evictions = 0; }
  observe(context, target) {
    const key = context.join(",");
    if (!this.rows.has(key) && this.rows.size >= this.capacity) { this.rows.delete(this.rows.keys().next().value); this.evictions++; }
    if (!this.rows.has(key)) this.rows.set(key, Array(this.categories).fill(0));
    this.rows.get(key)[target]++;
    this.unigram[target]++;
  }
  predict(context) {
    const row = this.rows.get(context.join(","));
    const probs = row ? row.map(x => (x + 0.5) / (row.reduce((s, y) => s + y, 0) + 0.5 * this.categories)) : this.unigram.map(x => (x + 0.5) / (this.unigram.reduce((s, y) => s + y, 0) + 0.5 * this.categories));
    return { probs, top: probs.indexOf(Math.max(...probs)) };
  }
}
function mixtureIdentityError(weights, components, target, marginal) {
  let expected = 0, kl = 0;
  for (let depth = 0; depth < weights.length; depth++) {
    const responsibility = weights[depth] * components[depth][target] / marginal;
    expected -= responsibility * Math.log(components[depth][target]);
    if (responsibility > 0) kl += responsibility * Math.log(responsibility / weights[depth]);
  }
  return Math.abs(-Math.log(marginal) - expected - kl);
}
function verifyLctGridEquivalence(repo) {
  const { events } = readEvents(repo), bins = Math.max(...events.map(e => e.bin)) + 1;
  const online = new SamGridGrowingContextMemory(bins), lct = new SamGridGrowingContextMemory(bins, undefined, undefined, new LctSuffixAutomaton());
  const n = events.length - 1, blockSize = Math.floor(n / 4), blockCounts = [blockSize, blockSize, blockSize, n - 3 * blockSize];
  const onlineBlocks = Array(4).fill(0), lctBlocks = Array(4).fill(0), oraclePath = [];
  let onlineLoss = 0, lctLoss = 0, oracleLoss = 0, onlineCorrect = 0, lctCorrect = 0, maxPredictionError = 0, onlineIdentity = 0, lctIdentity = 0;
  for (let i = 1; i < events.length; i++) {
    const target = events[i].bin, po = online.predict(), pl = lct.predict();
    if (po.probs.length !== pl.probs.length || po.components.length !== pl.components.length || po.intervals.length !== pl.intervals.length) throw new Error(`Link-Cut grid dimension mismatch at event=${i}`);
    for (let symbol = 0; symbol < bins; symbol++) maxPredictionError = Math.max(maxPredictionError, Math.abs(po.probs[symbol] - pl.probs[symbol]));
    for (let group = 0; group < po.components.length; group++) {
      if (po.intervals[group][0] !== pl.intervals[group][0] || po.intervals[group][1] !== pl.intervals[group][1]) throw new Error(`Link-Cut grid interval mismatch at event=${i}`);
      maxPredictionError = Math.max(maxPredictionError, Math.abs(po.weights[group] - pl.weights[group]));
      for (let symbol = 0; symbol < bins; symbol++) maxPredictionError = Math.max(maxPredictionError, Math.abs(po.components[group][symbol] - pl.components[group][symbol]));
    }
    if (po.top !== pl.top) throw new Error(`Link-Cut grid top-1 mismatch at event=${i}`);
    onlineIdentity = Math.max(onlineIdentity, mixtureIdentityError(po.weights, po.components, target, po.probs[target]));
    lctIdentity = Math.max(lctIdentity, mixtureIdentityError(pl.weights, pl.components, target, pl.probs[target]));
    onlineLoss -= Math.log(po.probs[target]); lctLoss -= Math.log(pl.probs[target]);
    onlineCorrect += po.top === target; lctCorrect += pl.top === target;
    const block = Math.min(3, Math.floor((i - 1) / blockSize));
    onlineBlocks[block] -= Math.log(po.probs[target]); lctBlocks[block] -= Math.log(pl.probs[target]);
    let oracleDepth = 0, oracleNll = Infinity;
    for (let group = 0; group < po.components.length; group++) {
      const candidate = -Math.log(po.components[group][target]);
      if (candidate < oracleNll) { oracleNll = candidate; oracleDepth = po.intervals[group][0]; }
    }
    oraclePath.push(oracleDepth); oracleLoss += oracleNll;
    online.observe(target); lct.observe(target);
  }
  if (maxPredictionError > 1e-12 || Math.abs(onlineLoss - lctLoss) > 1e-9 || onlineCorrect !== lctCorrect) throw new Error(`Link-Cut grid predictions diverged: max-error=${maxPredictionError}, online-loss=${onlineLoss}, lct-loss=${lctLoss}, online-correct=${onlineCorrect}, lct-correct=${lctCorrect}`);
  if (online.sam.next.length !== lct.sam.next.length || online.samTransitions !== lct.samTransitions) throw new Error("Link-Cut grid SAM size diverged");
  const oracleCode = -logFraction(gridGrowingPathPrior(oraclePath, lct.alphas)), oracleBound = oracleLoss + oracleCode;
  if (oracleBound < lctLoss - 1e-8) throw new Error("Link-Cut grid violated the oracle-path MDL certificate");
  const blockDeltas = onlineBlocks.map((loss, block) => (loss - lctBlocks[block]) / blockCounts[block]);
  const name = repo.split(/[\\/]/).filter(Boolean).pop();
  console.log(`${name}: Link-Cut grid numerical-equivalence events=${n}, max-prediction-error=${maxPredictionError}, NLL=${(lctLoss / n).toFixed(4)}, top1=${(lctCorrect / n).toFixed(3)}, block-delta=${blockDeltas.map(x => x.toExponential(3)).join("/")}, states=${lct.samStates}, transitions=${lct.samTransitions}, online-following-updates=${online.followingUpdates}, lct-path-updates=${lct.pathUpdates}, identity=${lctIdentity.toExponential(3)}, oracle-MDL-slack=${(oracleBound - lctLoss).toFixed(3)}`);
  return { name, n, maxPredictionError, onlineLoss: onlineLoss / n, lctLoss: lctLoss / n, onlineCorrect, lctCorrect, blockDeltas, onlineIdentity, lctIdentity, samStates: lct.samStates, samTransitions: lct.samTransitions, onlineFollowingUpdates: online.followingUpdates, lctPathUpdates: lct.pathUpdates, oracleCode, oracleBound, oracleSlack: oracleBound - lctLoss };
}
function onlineAudit(repo) {
  const { events } = readEvents(repo);
  const bins = Math.max(...events.map(e => e.bin)) + 1, maxOrder = 8;
  const memory = new SparseContextMemory(3, bins);
  const mixture = new VariableOrderBayesMemory(maxOrder, bins);
  const share = new ContinuousShareContextMemory(maxOrder, bins);
  const growing = new ContinuousShareContextMemory(0, bins, 0.5, 64, true);
  const gridGrowing = new GrowingGridContextMemory(bins);
  const samGrid = new SamGridGrowingContextMemory(bins);
  const first = Array.from({ length: bins }, () => Array(bins).fill(0));
  const windowCounts = Array.from({ length: bins }, () => Array(bins).fill(0));
  const depthLoss = Array(maxOrder + 1).fill(0), window = [];
  const totalEvents = events.length - 1, blockSize = Math.floor(totalEvents / 4);
  const mixtureBlockLoss = Array(4).fill(0), firstBlockLoss = Array(4).fill(0), shareBlockLoss = Array(4).fill(0), growingBlockLoss = Array(4).fill(0), gridGrowingBlockLoss = Array(4).fill(0), samGridBlockLoss = Array(4).fill(0);
  const blockCounts = [blockSize, blockSize, blockSize, totalEvents - 3 * blockSize];
  let memoryLoss = 0, firstLoss = 0, windowLoss = 0, mixtureLoss = 0, shareLoss = 0, growingLoss = 0, gridGrowingLoss = 0, samGridLoss = 0, memoryCorrect = 0, firstCorrect = 0, windowCorrect = 0, mixtureCorrect = 0, shareCorrect = 0, growingCorrect = 0, gridGrowingCorrect = 0, samGridCorrect = 0, n = 0;
  let mixtureIdentity = 0, shareIdentity = 0, growingIdentity = 0, gridGrowingIdentity = 0, samGridIdentity = 0;
  const samOraclePath = [];
  let samOracleLoss = 0;
  for (let i = 1; i < events.length; i++) {
    const target = events[i].bin, prev = events[i - 1].bin;
    const fullContext = events.slice(0, i).map(e => e.bin), context = fullContext.slice(-maxOrder);
    const pm = memory.predict(context), px = mixture.predict(context), ph = share.predict(context), pg = growing.predict(fullContext), pgr = gridGrowing.predict(fullContext), psam = samGrid.predict();
    mixtureIdentity = Math.max(mixtureIdentity, mixtureIdentityError(px.weights, px.components, target, px.probs[target]));
    shareIdentity = Math.max(shareIdentity, mixtureIdentityError(ph.weights, ph.components, target, ph.probs[target]));
    growingIdentity = Math.max(growingIdentity, mixtureIdentityError(pg.weights, pg.components, target, pg.probs[target]));
    gridGrowingIdentity = Math.max(gridGrowingIdentity, mixtureIdentityError(pgr.weights, pgr.components, target, pgr.probs[target]));
    samGridIdentity = Math.max(samGridIdentity, mixtureIdentityError(psam.weights, psam.components, target, psam.probs[target]));
    let oracleDepth = 0, oracleNll = Infinity;
    for (let group = 0; group < psam.components.length; group++) {
      const candidateNll = -Math.log(psam.components[group][target]);
      if (candidateNll < oracleNll) { oracleNll = candidateNll; oracleDepth = psam.intervals[group][0]; }
    }
    samOraclePath.push(oracleDepth);
    samOracleLoss += oracleNll;
    const pf = first[prev].map(x => (x + 0.5) / (first[prev].reduce((s, y) => s + y, 0) + 0.5 * bins));
    const pw = windowCounts[prev].map(x => (x + 0.5) / (windowCounts[prev].reduce((s, y) => s + y, 0) + 0.5 * bins));
    memoryLoss -= Math.log(pm.probs[target]); firstLoss -= Math.log(pf[target]); windowLoss -= Math.log(pw[target]); mixtureLoss -= Math.log(px.probs[target]); shareLoss -= Math.log(ph.probs[target]); growingLoss -= Math.log(pg.probs[target]); gridGrowingLoss -= Math.log(pgr.probs[target]); samGridLoss -= Math.log(psam.probs[target]);
    const block = Math.min(3, Math.floor((i - 1) / blockSize));
    mixtureBlockLoss[block] -= Math.log(px.probs[target]); firstBlockLoss[block] -= Math.log(pf[target]); shareBlockLoss[block] -= Math.log(ph.probs[target]); growingBlockLoss[block] -= Math.log(pg.probs[target]); gridGrowingBlockLoss[block] -= Math.log(pgr.probs[target]); samGridBlockLoss[block] -= Math.log(psam.probs[target]);
    for (let depth = 0; depth <= maxOrder; depth++) depthLoss[depth] -= Math.log(px.components[depth][target]);
    memoryCorrect += pm.top === target; firstCorrect += pf.indexOf(Math.max(...pf)) === target; windowCorrect += pw.indexOf(Math.max(...pw)) === target; mixtureCorrect += px.top === target; shareCorrect += ph.top === target; growingCorrect += pg.top === target; gridGrowingCorrect += pgr.top === target; samGridCorrect += psam.top === target;
    memory.observe(context, target); mixture.observe(context, target); share.observe(context, target); growing.observe(fullContext, target); gridGrowing.observe(fullContext, target); samGrid.observe(target); first[prev][target]++; windowCounts[prev][target]++;
    window.push([prev, target]);
    if (window.length > 256) { const [p, x] = window.shift(); windowCounts[p][x]--; }
    n++;
  }
  if (Math.abs(depthLoss[1] / n - firstLoss / n) > 1e-12) throw new Error("variable-order depth-1 component diverged from the first-order control");
  const bestDepth = depthLoss.indexOf(Math.min(...depthLoss)), bestDepthLoss = depthLoss[bestDepth] / n, mixtureRegret = mixtureLoss / n - bestDepthLoss;
  if (mixtureRegret > Math.log(maxOrder + 1) / n + 1e-12) throw new Error("variable-order Bayes mixture exceeded its log-depth regret bound");
  const blockDeltas = mixtureBlockLoss.map((loss, b) => (loss - firstBlockLoss[b]) / blockCounts[b]);
  const improvedBlocks = blockDeltas.filter(x => x < -1e-12).length;
  const shareBlockDeltas = shareBlockLoss.map((loss, b) => (loss - firstBlockLoss[b]) / blockCounts[b]);
  const shareImprovedBlocks = shareBlockDeltas.filter(x => x < -1e-12).length;
  const growingBlockDeltas = growingBlockLoss.map((loss, b) => (loss - firstBlockLoss[b]) / blockCounts[b]);
  const growingImprovedBlocks = growingBlockDeltas.filter(x => x < -1e-12).length;
  const gridGrowingBlockDeltas = gridGrowingBlockLoss.map((loss, b) => (loss - firstBlockLoss[b]) / blockCounts[b]);
  const gridGrowingImprovedBlocks = gridGrowingBlockDeltas.filter(x => x < -1e-12).length;
  const samGridBlockDeltas = samGridBlockLoss.map((loss, b) => (loss - firstBlockLoss[b]) / blockCounts[b]);
  const samGridImprovedBlocks = samGridBlockDeltas.filter(x => x < -1e-12).length;
  const samOraclePrior = gridGrowingPathPrior(samOraclePath, samGrid.alphas);
  const samOracleCode = -logFraction(samOraclePrior), samOracleBound = samOracleLoss + samOracleCode, samOracleSlack = samOracleBound - samGridLoss;
  const samFixedPath = Array(n).fill(bestDepth); samFixedPath[0] = 0;
  const samFixedCode = -logFraction(gridGrowingPathPrior(samFixedPath, samGrid.alphas));
  const samFixedBound = bestDepthLoss * n + samFixedCode, samFixedSlack = samFixedBound - samGridLoss;
  let samOracleSwitches = 0;
  for (let t = 1; t < samOraclePath.length; t++) if (samOraclePath[t] !== samOraclePath[t - 1]) samOracleSwitches++;
  if (!Number.isFinite(samOracleCode) || samOracleSlack < -1e-8) throw new Error("growing-depth Bayes mixture violated the exact oracle-path MDL bound");
  if (!Number.isFinite(samFixedCode) || samFixedSlack < -1e-8) throw new Error("growing-depth Bayes mixture violated the exact best-fixed-depth MDL bound");
  if (share.normalizationError > 1e-9 || growing.normalizationError > 1e-9 || gridGrowing.normalizationError > 1e-9 || samGrid.normalizationError > 1e-9) throw new Error("continuous-share context posterior lost normalization");
  if (mixtureIdentity > 1e-12 || shareIdentity > 1e-12 || growingIdentity > 1e-12 || gridGrowingIdentity > 1e-12 || samGridIdentity > 1e-12) throw new Error("mixture NLL responsibility/KL identity failed");
  const name = repo.split(/[\\/]/).filter(Boolean).pop();
  console.log(`${name}: events=${n}, fixed3-entries=${memory.entries}, mixture-entries=${mixture.entries}, share-entries=${share.entries}, growing-entries=${growing.entries}, grid-growing-entries=${gridGrowing.entries}, sam-states=${samGrid.samStates}, sam-transitions=${samGrid.samTransitions}, max-depth=${samGrid.history.length}, hot=${share.hot.size}/${share.hotCapacity}; NLL fixed3/first/window/mix/share/growing/grid/sam=${(memoryLoss / n).toFixed(4)}/${(firstLoss / n).toFixed(4)}/${(windowLoss / n).toFixed(4)}/${(mixtureLoss / n).toFixed(4)}/${(shareLoss / n).toFixed(4)}/${(growingLoss / n).toFixed(4)}/${(gridGrowingLoss / n).toFixed(4)}/${(samGridLoss / n).toFixed(4)}; top1=${(memoryCorrect / n).toFixed(3)}/${(firstCorrect / n).toFixed(3)}/${(windowCorrect / n).toFixed(3)}/${(mixtureCorrect / n).toFixed(3)}/${(shareCorrect / n).toFixed(3)}/${(growingCorrect / n).toFixed(3)}/${(gridGrowingCorrect / n).toFixed(3)}/${(samGridCorrect / n).toFixed(3)}`);
  console.log(`  variable-order best fixed depth=${bestDepth} NLL=${bestDepthLoss.toFixed(4)}, mixture regret=${mixtureRegret.toFixed(4)} <= ${(Math.log(maxOrder + 1) / n).toFixed(4)}; final weights=${mixture.weights().map(x => x.toFixed(3)).join("/")}; NLL identity error fixed/continuous=${mixtureIdentity.toExponential(3)}/${shareIdentity.toExponential(3)}`);
  console.log(`  four-block mixture-minus-first NLL=${blockDeltas.map(x => x.toFixed(4)).join("/")}; improved blocks=${improvedBlocks}/4`);
  console.log(`  four-block continuous-share-minus-first NLL=${shareBlockDeltas.map(x => x.toFixed(4)).join("/")}; improved blocks=${shareImprovedBlocks}/4; posterior norm_err=${share.normalizationError.toExponential(3)}; final depth weights=${share.weights().map(x => x.toFixed(3)).join("/")}`);
  console.log(`  four-block growing-depth-minus-first NLL=${growingBlockDeltas.map(x => x.toFixed(4)).join("/")}; improved blocks=${growingImprovedBlocks}/4; posterior norm_err=${growing.normalizationError.toExponential(3)}; identity_err=${growingIdentity.toExponential(3)}; active-depth-states=${growing.tables.length}`);
  console.log(`  four-block grid-growing-minus-first NLL=${gridGrowingBlockDeltas.map(x => x.toFixed(4)).join("/")}; improved blocks=${gridGrowingImprovedBlocks}/4; posterior norm_err=${gridGrowing.normalizationError.toExponential(3)}; identity_err=${gridGrowingIdentity.toExponential(3)}; alpha-candidates=${gridGrowing.alphas.length}; active-depth-states=${gridGrowing.tables.length}`);
  console.log(`  four-block sam-grid-minus-first NLL=${samGridBlockDeltas.map(x => x.toFixed(4)).join("/")}; improved blocks=${samGridImprovedBlocks}/4; posterior norm_err=${samGrid.normalizationError.toExponential(3)}; identity_err=${samGridIdentity.toExponential(3)}; sam-states=${samGrid.samStates}; sam-transitions=${samGrid.samTransitions}; following-updates=${samGrid.followingUpdates}; max-depth=${samGrid.history.length}`);
  console.log(`  growing-depth oracle-path MDL: switches=${samOracleSwitches}, path-code=${samOracleCode.toFixed(3)} nats, mixture-loss=${samGridLoss.toFixed(3)}, oracle-loss=${samOracleLoss.toFixed(3)}, bound=${samOracleBound.toFixed(3)}, slack=${samOracleSlack.toFixed(3)}`);
  console.log(`  growing-depth best-fixed-path MDL: depth=${bestDepth}, path-code=${samFixedCode.toFixed(3)} nats, comparator-loss=${(bestDepthLoss * n).toFixed(3)}, bound=${samFixedBound.toFixed(3)}, mixture-loss=${samGridLoss.toFixed(3)}, slack=${samFixedSlack.toFixed(3)}`);
  return { name, n, memoryLoss: memoryLoss / n, firstLoss: firstLoss / n, windowLoss: windowLoss / n, mixtureLoss: mixtureLoss / n, shareLoss: shareLoss / n, growingLoss: growingLoss / n, gridGrowingLoss: gridGrowingLoss / n, samGridLoss: samGridLoss / n, bestDepth, bestDepthLoss, mixtureRegret, blockDeltas, improvedBlocks, shareBlockDeltas, shareImprovedBlocks, shareNormalizationError: share.normalizationError, mixtureIdentityError: mixtureIdentity, shareIdentityError: shareIdentity, entries: memory.entries, mixtureEntries: mixture.entries, shareEntries: share.entries, growingEntries: growing.entries, growingMaxDepth: growing.tables.length - 1, growingBlockDeltas, growingImprovedBlocks, growingNormalizationError: growing.normalizationError, growingIdentityError: growingIdentity, gridGrowingEntries: gridGrowing.entries, gridGrowingMaxDepth: gridGrowing.tables.length - 1, gridGrowingBlockDeltas, gridGrowingImprovedBlocks, gridGrowingNormalizationError: gridGrowing.normalizationError, gridGrowingIdentityError: gridGrowingIdentity, samGridBlockDeltas, samGridImprovedBlocks, samGridNormalizationError: samGrid.normalizationError, samGridIdentityError: samGridIdentity, samStates: samGrid.samStates, samTransitions: samGrid.samTransitions, samFollowingUpdates: samGrid.followingUpdates, samMaxDepth: samGrid.history.length, samOraclePath, samOracleLoss, samOracleCode, samOracleBound, samOracleSlack, samOracleSwitches, samFixedPath, samFixedCode, samFixedBound, samFixedSlack };
}
function niahAudit(T) {
  const V = 32, order = 3, pairs = 64, repeats = 8;
  const rng = mulberry32(20261126 + T);
  const contexts = [];
  const used = new Set();
  while (contexts.length < pairs) {
    const c = Array.from({ length: order }, () => Math.floor(rng() * V));
    const key = c.join(",");
    if (!used.has(key)) { used.add(key); contexts.push(c); }
  }
  const seq = Array.from({ length: T }, () => Math.floor(rng() * V));
  for (let p = 0; p < pairs; p++) for (let r = 0; r < repeats; r++) {
    const pos = 100 + ((p * repeats + r) * 97) % (T - 200);
    seq[pos] = contexts[p][0]; seq[pos + 1] = contexts[p][1]; seq[pos + 2] = contexts[p][2]; seq[pos + 3] = (contexts[p][0] + contexts[p][1] + contexts[p][2] + 1) % V;
  }
  const exact = new SparseContextMemory(order, V, 0.5, 64);
  const compressed = new FixedContextMemory(V, 64);
  for (let i = order; i < seq.length - 1; i++) {
    const context = seq.slice(i - order, i);
    exact.observe(context, seq[i]);
    compressed.observe(context, seq[i]);
  }
  let exactCorrect = 0, compressedCorrect = 0, windowCorrect = 0;
  for (const context of contexts) {
    exactCorrect += exact.predict(context).top === (context[0] + context[1] + context[2] + 1) % V;
    compressedCorrect += compressed.predict(context).top === (context[0] + context[1] + context[2] + 1) % V;
    const counts = Array(V).fill(0);
    for (let i = seq.length - 256; i < seq.length - order; i++) if (seq.slice(i - order, i).join(",") === context.join(",")) counts[seq[i]]++;
    windowCorrect += counts.indexOf(Math.max(...counts)) === (context[0] + context[1] + context[2] + 1) % V;
  }
  console.log(`NIAH T=${T}: exact=${exactCorrect}/${pairs}, fixed-hot=${compressedCorrect}/${pairs}, window=${windowCorrect}/${pairs}; exact entries=${exact.entries}, fixed-hot evictions=${compressed.evictions}`);
  return { T, exactCorrect, compressedCorrect, windowCorrect, pairs };
}
function buildSamNiahCase(T) {
  const V = 32, pairs = 64, repeats = 8, rng = mulberry32(20261126 + T), contexts = [], used = new Set();
  while (contexts.length < pairs) {
    const depth = 1 + contexts.length % 8, context = Array.from({ length: depth }, () => Math.floor(rng() * V)), key = `${depth}:${context.join(",")}`;
    if (!used.has(key)) { used.add(key); contexts.push({ context, target: (context[0] + context[context.length - 1] + 1) % V }); }
  }
  const sequence = Array.from({ length: T }, () => Math.floor(rng() * V));
  for (let p = 0; p < pairs; p++) for (let r = 0; r < repeats; r++) {
    const position = 100 + ((p * repeats + r) * 97) % (T - 200), { context, target } = contexts[p];
    for (let j = 0; j < context.length; j++) sequence[position + j] = context[j];
    sequence[position + context.length] = target;
  }
  return { V, contexts, sequence };
}
function samNiahAudit(T) {
  const { V, contexts, sequence } = buildSamNiahCase(T);
  const sam = new SuffixAutomaton(sequence), following = sam.followingCounts(sequence);
  let correct = 0, recalled = 0;
  for (const { context, target } of contexts) {
    let state = 0, found = true;
    for (const symbol of context) {
      if (!sam.next[state].has(symbol)) { found = false; break; }
      state = sam.next[state].get(symbol);
    }
    const row = found ? following[state] : new Map();
    recalled += (row.get(target) || 0) > 0;
    const total = [...row.values()].reduce((s, x) => s + x, 0);
    const probs = Array.from({ length: V }, (_, symbol) => ((row.get(symbol) || 0) + 0.5) / (total + 0.5 * V));
    correct += probs.indexOf(Math.max(...probs)) === target;
  }
  const transitions = sam.next.reduce((s, row) => s + row.size, 0);
  console.log(`SAM NIAH T=${T}: exact-recall=${recalled}/${contexts.length}, top1=${correct}/${contexts.length}, depths=1..8, states=${sam.next.length}, transitions=${transitions}`);
  return { T, correct, recalled, pairs: contexts.length, states: sam.next.length, transitions };
}
function lctSamNiahAudit(T) {
  const { V, contexts, sequence } = buildSamNiahCase(T), onlineStart = performance.now();
  const online = new OnlineSuffixAutomaton();
  for (const symbol of sequence) online.observe(symbol);
  const onlineMs = performance.now() - onlineStart, heapBefore = process.memoryUsage().heapUsed, start = performance.now();
  const sam = new LctSuffixAutomaton();
  for (const symbol of sequence) sam.observe(symbol);
  const buildMs = performance.now() - start, heapDeltaMiB = (process.memoryUsage().heapUsed - heapBefore) / 1048576;
  const offline = new SuffixAutomaton(sequence), following = offline.followingCounts(sequence);
  if (sam.next.length !== offline.next.length) throw new Error(`Link-Cut NIAH state-count mismatch T=${T}`);
  for (let state = 0; state < sam.next.length; state++) {
    if (sam.len[state] !== offline.len[state] || sam.link[state] !== offline.link[state]) throw new Error(`Link-Cut NIAH structure mismatch T=${T} state=${state}`);
    const actual = sam.next[state], expected = offline.next[state];
    if (actual.size !== expected.size) throw new Error(`Link-Cut NIAH transition-count mismatch T=${T} state=${state}`);
    for (const [symbol, target] of actual) if (expected.get(symbol) !== target) throw new Error(`Link-Cut NIAH transition mismatch T=${T} state=${state} symbol=${symbol}`);
  }
  const sampleCount = Math.min(1024, sam.next.length - 1);
  let countChecks = 0, maxError = 0;
  for (let i = 0; i < sampleCount; i++) {
    const state = 1 + Math.floor(i * (sam.next.length - 1) / sampleCount), actual = sam.forest.pointMap(state);
    for (let symbol = 0; symbol < V; symbol++) {
      countChecks++;
      const difference = Math.abs((actual.get(symbol) || 0) - (following[state].get(symbol) || 0));
      maxError = Math.max(maxError, difference);
      if (difference !== 0) throw new Error(`Link-Cut NIAH count mismatch T=${T} state=${state} symbol=${symbol}`);
    }
  }
  let correct = 0, recalled = 0;
  for (const { context, target } of contexts) {
    let state = 0, found = true;
    for (const symbol of context) {
      if (!sam.next[state].has(symbol)) { found = false; break; }
      state = sam.next[state].get(symbol);
    }
    if (!found) throw new Error(`Link-Cut NIAH context missing T=${T}`);
    const row = sam.forest.pointMap(state);
    recalled += (row.get(target) || 0) > 0;
    const total = [...row.values()].reduce((s, x) => s + x, 0);
    const probs = Array.from({ length: V }, (_, symbol) => ((row.get(symbol) || 0) + 0.5) / (total + 0.5 * V));
    correct += probs.indexOf(Math.max(...probs)) === target;
  }
  const transitions = sam.next.reduce((s, row) => s + row.size, 0);
  console.log(`Link-Cut SAM NIAH T=${T}: exact-recall=${recalled}/${contexts.length}, top1=${correct}/${contexts.length}, states=${sam.next.length}, transitions=${transitions}, count-checks=${countChecks}, max-error=${maxError}, OnlineSAM-build-ms=${onlineMs.toFixed(3)}, following-updates=${online.followingUpdates}, LCT-build-ms=${buildMs.toFixed(3)}, heap-delta-MiB=${heapDeltaMiB.toFixed(1)}, path-updates=${sam.pathUpdates}`);
  if (recalled !== contexts.length || maxError !== 0) throw new Error(`Link-Cut SAM NIAH failed T=${T}`);
  return { T, correct, recalled, pairs: contexts.length, states: sam.next.length, transitions, countChecks, maxError, onlineMs, onlineFollowingUpdates: online.followingUpdates, buildMs, heapDeltaMiB, pathUpdates: sam.pathUpdates };
}
function gcdBig(a, b) { while (b) { const r = a % b; a = b; b = r; } return a; }
function frac(num, den = 1n) { if (den < 0n) { num = -num; den = -den; } const g = gcdBig(num, den); return { num: num / g, den: den / g }; }
function logBigInt(value) { const text = value.toString(), head = text.slice(0, 20); return Math.log(Number(head)) + (text.length - head.length) * Math.LN10; }
function logFraction(value) { return logBigInt(value.num) - logBigInt(value.den); }
function mulFrac(a, b) { return frac(a.num * b.num, a.den * b.den); }
function addFrac(a, b) { const g = gcdBig(a.den, b.den); return frac(a.num * (b.den / g) + b.num * (a.den / g), a.den * (b.den / g)); }
function factorialBig(n) { let out = 1n; for (let i = 2n; i <= BigInt(n); i++) out *= i; return out; }
function growingFixedSharePathFraction(path, numerator, denominator) {
  if (path[0] !== 0) return frac(0n);
  let out = frac(1n);
  for (let t = 0; t + 1 < path.length; t++) {
    const states = t + 2;
    out = mulFrac(out, path[t + 1] === path[t]
      ? frac(BigInt((denominator - numerator) * states + numerator), BigInt(denominator * states))
      : frac(BigInt(numerator), BigInt(denominator * states)));
  }
  return out;
}
function gridGrowingPathPrior(path, alphas) {
  const denominator = 10000, numerators = alphas.map(alpha => Math.round(alpha * denominator));
  let prior = frac(0n);
  for (const numerator of numerators) prior = addFrac(prior, growingFixedSharePathFraction(path, numerator, denominator));
  return frac(prior.num, prior.den * BigInt(numerators.length));
}
function sharePathFraction(path, states) {
  let changes = 0;
  for (let t = 1; t < path.length; t++) if (path[t] !== path[t - 1]) changes++;
  const stays = path.length - 1 - changes;
  let integral = frac(0n);
  for (let r = 0; r <= stays; r++) {
    const choose = factorialBig(stays) / (factorialBig(r) * factorialBig(stays - r));
    const sign = r % 2 === 0 ? 1n : -1n;
    integral = addFrac(integral, frac(sign * choose * BigInt(states - 1) ** BigInt(r), BigInt(states) ** BigInt(r) * BigInt(changes + r + 1)));
  }
  return mulFrac(integral, frac(1n, BigInt(states) ** BigInt(changes + 1)));
}
function* enumerateSequences(states, length) {
  const seq = Array(length).fill(0);
  function* visit(t) {
    if (t === length) { yield seq.slice(); return; }
    for (let x = 0; x < states; x++) { seq[t] = x; yield* visit(t + 1); }
  }
  yield* visit(0);
}
function verifyContinuousShareFilterExact() {
  const states = 3, T = 5;
  let maxError = 0, count = 0, worst = null;
  for (const ys of enumerateSequences(2, T)) {
    const model = new ContinuousShareContextMemory(2, 2, 0.5, 64), emissions = [];
    let onlineLog = 0;
    for (let t = 0; t < T; t++) {
      const context = [t % 2, t > 0 ? ys[t - 1] : 0], target = ys[t], rowProbs = [];
      for (let depth = 0; depth < states; depth++) {
        const row = model.counts(context, depth) || [0, 0], total = row[0] + row[1];
        rowProbs.push(frac(BigInt(2 * row[target] + 1), BigInt(2 * (total + 1))));
      }
      emissions.push(rowProbs);
      onlineLog -= Math.log(model.predict(context).probs[target]);
      model.observe(context, target);
    }
    let sequenceProbability = frac(0n);
    for (const path of enumerateSequences(states, T)) {
      let term = sharePathFraction(path, states);
      for (let t = 0; t < T; t++) term = mulFrac(term, emissions[t][path[t]]);
      sequenceProbability = addFrac(sequenceProbability, term);
    }
    const exactLog = -(Math.log(Number(sequenceProbability.num)) - Math.log(Number(sequenceProbability.den)));
    const error = Math.abs(onlineLog - exactLog);
    if (error > maxError) { maxError = error; worst = { ys, onlineLog, exactLog }; }
    count++;
  }
  if (maxError > 1e-10) throw new Error(`continuous-share context filter disagrees with exact depth-path enumeration: ${JSON.stringify(worst)}`);
  return { count, maxError };
}
module.exports = { SparseContextMemory, VariableOrderBayesMemory, ContinuousShareContextMemory, GrowingGridContextMemory, SuffixAutomaton, OnlineSuffixAutomaton, LinkCutForest, LctSuffixAutomaton, SamGridGrowingContextMemory, FixedContextMemory, onlineAudit, niahAudit, samNiahAudit, lctSamNiahAudit, verifyContinuousShareFilterExact, verifySamCounts, verifyOnlineSamCounts, verifyLctSamCounts, verifyLinkCutForest, verifyLctGridEquivalence, benchmarkLctSamUpdates, verifySamGridAggregation, benchmarkSamGridAggregation };

if (require.main === module) {
  const lctForest = verifyLinkCutForest();
  console.log(`fixed-root Link-Cut forest: nodes=${lctForest.nodes}, checks=${lctForest.checks}`);
  const lctSamExact = verifyLctSamCounts();
  console.log(`Link-Cut suffix automaton: depth-checks=${lctSamExact.checks}, state-checks=${lctSamExact.stateChecks}, transition-checks=${lctSamExact.transitionChecks}, max error=${lctSamExact.maxError}`);
  benchmarkLctSamUpdates();
  const aggregationExact = verifySamGridAggregation();
  console.log(`SAM grid state-aggregation: checks=${aggregationExact.checks}, linear-cases=${aggregationExact.linearCases}, max numerical error=${aggregationExact.maxError.toExponential(3)}`);
  const unaryExact = verifyUnaryClosedForm();
  console.log(`SAM grid unary closed-form: checks=${unaryExact.checks}, max error=${unaryExact.maxError.toExponential(3)}, allocated depth-weight trees=1`);
  benchmarkSamGridAggregation();
  const samExact = verifySamCounts();
  console.log(`suffix-automaton exact depth counts: checks=${samExact.checks}, max error=${samExact.maxError}`);
  const onlineSamExact = verifyOnlineSamCounts();
  console.log(`online suffix-automaton exact counts: checks=${onlineSamExact.checks}, max error=${onlineSamExact.maxError}, max following-updates=${onlineSamExact.maxFollowingUpdates}`);
  const shareExact = verifyContinuousShareFilterExact();
  console.log(`continuous-share context exact enumeration: observation-sequences=${shareExact.count}, depth-paths/sequence=${3 ** 5}; max log-probability error=${shareExact.maxError.toExponential(3)}`);
  const general-intelligence = onlineAudit("D:/幻梦");
  const bayes = onlineAudit("D:/贝叶斯大脑");
  verifyLctGridEquivalence("D:/幻梦");
  verifyLctGridEquivalence("D:/贝叶斯大脑");
  const small = niahAudit(50000), large = niahAudit(500000);
  const samSmall = samNiahAudit(50000), samLarge = samNiahAudit(500000);
  const lctSmall = lctSamNiahAudit(50000), lctLarge = lctSamNiahAudit(500000);
  if (small.exactCorrect !== small.pairs || large.exactCorrect !== large.pairs) throw new Error("exact external context memory failed NIAH");
  if (small.compressedCorrect >= small.pairs || large.compressedCorrect >= large.pairs) throw new Error("fixed-hot control unexpectedly retained every needle");
  if (samSmall.recalled !== samSmall.pairs || samLarge.recalled !== samLarge.pairs) throw new Error("suffix automaton failed variable-depth NIAH recall");
  if (lctSmall.recalled !== lctSmall.pairs || lctLarge.recalled !== lctLarge.pairs) throw new Error("Link-Cut suffix automaton failed variable-depth NIAH recall");
  const realImprovement = general-intelligence.memoryLoss < general-intelligence.firstLoss && bayes.memoryLoss < bayes.firstLoss;
  const mixtureImprovement = general-intelligence.mixtureLoss < general-intelligence.firstLoss && bayes.mixtureLoss < bayes.firstLoss;
  const shareImprovement = general-intelligence.shareLoss < general-intelligence.firstLoss && bayes.shareLoss < bayes.firstLoss;
  const growingImprovement = general-intelligence.growingLoss < general-intelligence.firstLoss && bayes.growingLoss < bayes.firstLoss;
  const gridGrowingImprovement = general-intelligence.gridGrowingLoss < general-intelligence.firstLoss && bayes.gridGrowingLoss < bayes.firstLoss;
  const samGridImprovement = general-intelligence.samGridLoss < general-intelligence.firstLoss && bayes.samGridLoss < bayes.firstLoss;
  console.log(realImprovement ? "POSITIVE: sparse context memory improves both real event streams." : "NEGATIVE: fixed high-order sparse lookup solves NIAH but does not improve both real event streams; exact high-order lookup overfits at this scale.");
  console.log(mixtureImprovement ? "POSITIVE: variable-order Bayes mixture improves both real event streams over the first-order control." : "NEGATIVE: variable-order Bayes mixture does not improve both real event streams over the first-order control; its log-depth regret certificate still holds.");
  console.log(shareImprovement ? "POSITIVE: continuous-share variable-order memory improves both real event streams over the first-order control." : "NEGATIVE: continuous-share variable-order memory does not improve both real event streams over the first-order control.");
  console.log(growingImprovement ? "POSITIVE: growing-depth continuous-share memory improves both real event streams over the first-order control." : "NEGATIVE: growing-depth continuous-share memory does not improve both real event streams over the first-order control.");
  console.log(gridGrowingImprovement ? "POSITIVE: grid-alpha growing-depth memory improves both real event streams over the first-order control." : "NEGATIVE: grid-alpha growing-depth memory does not improve both real event streams over the first-order control.");
  console.log(samGridImprovement ? "POSITIVE: suffix-automaton grid-alpha growing-depth memory improves both real event streams over the first-order control." : "NEGATIVE: suffix-automaton grid-alpha growing-depth memory does not improve both real event streams over the first-order control.");
  console.log("PASS: append-only exact context memory retains all NIAH needles at 50k/500k while fixed-hot/window controls lose them; real-stream benefit is reported without forcing robustness.");
}
