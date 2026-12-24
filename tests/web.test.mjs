import test from "node:test"; import assert from "node:assert/strict"; import { readFileSync } from "node:fs";
import { predict, features, estimate, split, stillWaiting, unused, checkPayment, autoFee, BREEDS, RULES } from "../web/logic.js";
const read = p => JSON.parse(readFileSync(new URL(p, import.meta.url))), model = read("../web/model.json"), animals = read("../web/animals.json");
test("browser model matches Python on 60 rows", () => { const q = read("../out/parity.json"); q.X.forEach((x, i) => predict(model, x).forEach((v, k) => assert.ok(Math.abs(v - q.P[i][k]) < 1e-4))); });
test("estimates are sane for the demo animals and for odd input", () => {
  for (const a of [...animals, { type: "dog", age: "", quantity: 0 }, { type: "cat", age: -5, quantity: 999, size: 9, description: "x ".repeat(5000) }]) {
    const e = estimate(model, { gender: 1, size: 2, fur: 1, vaccinated: 1, dewormed: 1, sterilized: 1, health: 1, fee: 0, videos: 0, photos: 0, colors: 1, ...a });
    assert.ok(e.days >= 1 && e.days <= 120 && e.low <= e.high && e.goal > 0 && e.goal <= RULES.maxCover, JSON.stringify(e)); } });
test("the split never overspends, overfunds or breaks the rescuer cap", () => {
  for (const pool of [0, 1, 250, 100000]) { const list = animals.map(a => ({ ...a, ...estimate(model, a), covered: 20 })), { shares, carried } = split(list, pool), by = {};
    list.forEach((a, i) => { assert.ok(shares[i] >= 0 && shares[i] <= a.goal - a.covered + 0.01); by[a.rescuer] = (by[a.rescuer] || 0) + shares[i]; });
    Object.values(by).forEach(v => assert.ok(v <= pool * RULES.rescuerShare + 0.01)); assert.ok(Math.abs(shares.reduce((p, q) => p + q, 0) + carried - pool) < 0.01); } });
test("payments: bad amounts refused, bursts held", () => { const now = 1e12; for (const v of [NaN, 0, -5, 9.99, 1e9]) assert.equal(checkPayment(v, [], now).ok, false);
  assert.equal(checkPayment(25, [], now).held, false); assert.equal(checkPayment(25, [now - 1, now - 2, now - 3], now).held, true); });
test("breeds: every option is known to the model or treated as rare, and cats are not scored as mixed dogs", () => {
  for (const [type, list] of Object.entries(BREEDS)) for (const [id] of list) { const f = features({ type, breed: id, age: 3 }, model.breeds); assert.ok(id === 0 ? Math.abs(f.breed_freq - Math.log(11)) < 1e-9 : f.breed_freq === model.breeds[id], `${type} ${id}`); assert.equal(f.mixed, id === 307 ? 1 : 0); }
  assert.ok(animals.every(a => BREEDS[a.type].some(([id]) => id === a.breed))); });
test("adoption returns only the unused money, and card fees follow the published price", () => {
  const a = { covered: 200, extra: 80, rate: 4 }; assert.equal(unused(a, 10), 80); assert.equal(unused(a, 30), 0); assert.equal(unused(a, 500), 0); assert.equal(unused({ ...a, covered: 0 }, 0), 0); assert.equal(unused(a, -3), 120);
  assert.equal(autoFee(10), 1.48); assert.equal(autoFee(30), 1.94); });
test("the pool pays vet care first, then the days most likely to be needed", () => {
  const long = [0, 0, 0.1, 0.2, 0.7], short = [0.1, 0.7, 0.1, 0.05, 0.05], a = (rescuer, p, extra = 0) => ({ rescuer, p, extra, rate: 4, goal: 400, covered: 0 });
  for (const p of [long, short]) { let last = 1; for (let d = 0; d <= 130; d++) { const s = stillWaiting(p, d); assert.ok(s <= last + 1e-12 && s >= 0); last = s; } }
  const { shares } = split([a("A", long), a("B", short), a("C", short), a("D", short, 100)], 400); assert.ok(shares[3] >= 100 && shares[0] > shares[1] && Math.abs(shares[1] - shares[2]) <= 20); });
test("dogs and cats get equal shares of their open need when no cap applies", () => {
  const p = [0.05, 0.2, 0.25, 0.2, 0.3], list = Array.from({ length: 20 }, (_, i) => ({ rescuer: "R" + i, type: i % 2 ? "cat" : "dog", p: i % 2 ? [0.2, 0.4, 0.2, 0.1, 0.1] : p, extra: 0, rate: i % 2 ? 2.7 : 4, goal: i % 2 ? 100 : 250, covered: 0 }));
  const { shares } = split(list, 1000), part = k => list.reduce((s, a, i) => s + (a.type === k ? shares[i] : 0), 0) / list.reduce((s, a) => s + (a.type === k ? a.goal : 0), 0); assert.ok(Math.abs(part("dog") - part("cat")) < 0.01, part("dog") + " " + part("cat")); });
