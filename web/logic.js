// Model inference and money rules. Shared by the page and the Node tests. No network, no dependencies.
// RM per animal per day. Cat and medium dog come from an SPCA sponsorship programme (RM 80 and RM 120 a month); other dog sizes are assumptions.
export const DAILY = { cat: 2.7, 1: 3.5, 2: 4, 3: 5, 4: 6 };
export const ONE_OFF = { vaccinated: 80, sterilized: { dog: 290, cat: 185 } };   // RM if still missing: middle of published clinic price ranges
// One Malaysian gateway's published fees: RM 1.25 per online bank payment, 2.3% + RM 1.25 for an automatic card charge.
export const BANK_FEE = 1.25, autoFee = v => Math.round((v * 0.023 + 1.25) * 100) / 100;
export const PLANS = [{ monthly: 10, every: 3 }, { monthly: 25, every: 1 }, { monthly: 50, every: 1 }];   // RM 10 charged monthly would lose 15% to fees; RM 30 a quarter loses 6.5%
export const RULES = { maxCover: 1000, rescuerShare: 0.3, burstCount: 3, burstMinutes: 10, minPayment: 10, maxPayment: 5000 };

// Breed codes the model knows. 307 is "mixed breed", which the data uses for dogs; most cats are listed as domestic hair types.
export const BREEDS = { dog: [[307, "Mixed breed"], [141, "Labrador Retriever"], [205, "Shih Tzu"], [179, "Poodle"], [109, "Golden Retriever"], [218, "Terrier"], [103, "German Shepherd"], [0, "Another breed"]],
  cat: [[266, "Domestic short hair"], [265, "Domestic medium hair"], [264, "Domestic long hair"], [299, "Tabby"], [292, "Siamese"], [285, "Persian"], [0, "Another breed"]] };
const RARE = Math.log1p(10);                                            // "another breed": treated like one seen about 10 times

export function features(a, breeds) {
  const age = Math.min(Math.max(+a.age || 0, 0), 255), words = (a.description || "").trim().split(/\s+/).filter(Boolean).length;
  const v = { is_cat: a.type === "cat" ? 1 : 0, age, log_age: Math.log1p(age), gender: +a.gender, size: +a.size, fur: +a.fur,
    vaccinated: +a.vaccinated, dewormed: +a.dewormed, sterilized: +a.sterilized, health: +a.health, quantity: +a.quantity, fee: +a.fee,
    videos: +a.videos, photos: +a.photos, words: Math.min(words, 600), has_name: a.name ? 1 : 0, mixed: +a.breed === 307 ? 1 : 0,
    breed_freq: +a.breed ? breeds[a.breed] ?? RARE : RARE, n_colors: +a.colors };
  return v;
}
export function predict(model, x) {                                     // x: array in model.features order
  const s = [0, 0, 0, 0, 0];
  model.trees.forEach((t, k) => { let n = t[0]; while (n[0] >= 0) n = t[x[n[0]] <= n[1] ? n[2] : n[3]]; s[k % 5] += n[1]; });
  const m = Math.max(...s), e = s.map(v => Math.exp(v - m)), z = e.reduce((p, q) => p + q); return e.map(v => v / z);
}
export function estimate(model, animal) {
  const f = features(animal, model.breeds), p = predict(model, model.features.map(k => f[k])), d = model.classDays;
  const days = Math.max(1, Math.round(p.reduce((s, v, i) => s + v * d[i], 0)));
  let c = 0, lo = 0, hi = 4; for (let i = 0; i < 5; i++) { if (c < 0.1) lo = i; if (c < 0.9) hi = i; c += p[i]; }
  const rate = (animal.type === "cat" ? DAILY.cat : DAILY[animal.size] ?? 9) * Math.min(Math.max(+animal.quantity || 1, 1), 10);
  const extra = (+animal.vaccinated === 2 ? ONE_OFF.vaccinated : 0) + (+animal.sterilized === 2 ? ONE_OFF.sterilized[animal.type === "cat" ? "cat" : "dog"] : 0);
  const raw = days * rate + extra; return { p, days, low: d[lo], high: d[hi], rate, extra, goal: Math.min(raw, RULES.maxCover), capped: raw > RULES.maxCover };
}
// Chance that an animal is still waiting on a given day: straight lines between the class edges, flat after 90 days. Same as fundml/model.py.
export function stillWaiting(p, day) {
  const x = [0, 7, 30, 90, 120], s = [1 - p[0], 1 - p[0] - p[1], p[3] + p[4], p[4], p[4]]; if (day >= 120) return s[4];
  const k = x.findIndex((v, i) => day < x[i + 1]); return s[k] + (s[k + 1] - s[k]) * (day - x[k]) / (x[k + 1] - x[k]);
}
// Share a pool. Dogs and cats get parts sized by the need still open; each part pays for vet care first, then care five days at a time,
// always the days most likely to be needed. No rescuer gets more than 30%. Money one part can't use goes to the other; the rest is carried over.
export function split(animals, pool, step = 5) {
  const out = animals.map(() => 0), used = {}, cap = pool * RULES.rescuerShare, open = animals.map(a => Math.max(a.goal - a.covered, 0)), total = open.reduce((p, q) => p + q, 0), parts = [];
  animals.forEach((a, i) => { let room = open[i], vet = Math.max(a.extra - a.covered, 0), day = Math.max(a.covered - a.extra, 0) / a.rate;
    for (let n = 0; room > 0.005; n++) { const isVet = vet > 0.005, amount = Math.min(step * a.rate, room, isVet ? vet : Infinity); parts.push({ i, n, amount, need: isVet ? 1 : stillWaiting(a.p, day + step / 2) }); room -= amount; if (isVet) vet -= amount; else day += step; } });
  parts.sort((x, y) => y.need - x.need || x.n - y.n);
  const pay = (money, list) => { for (const t of list) { const who = animals[t.i].rescuer, g = Math.min(money, t.amount, cap - (used[who] || 0)); if (g > 0) { out[t.i] += g; used[who] = (used[who] || 0) + g; t.amount -= g; money -= g; } } return money; };
  let rest = 0; for (const cat of [true, false]) { const mine = t => (animals[t.i].type === "cat") === cat, need = open.reduce((s, v, i) => s + ((animals[i].type === "cat") === cat ? v : 0), 0); rest += pay(total ? pool * need / total : 0, parts.filter(mine)); }
  if (rest > 0.005) pay(rest, parts);
  const shares = out.map(v => Math.floor(v * 100 + 1e-6) / 100); return { shares, carried: Math.round((pool - shares.reduce((p, q) => p + q, 0)) * 100) / 100 };
}
// An animal went home after some days: what was paid for it but not needed. Vet care counts as spent first.
export const unused = (a, days) => Math.round(Math.max(a.covered - a.extra - Math.max(days, 0) * a.rate, 0) * 100) / 100;
export function checkPayment(amount, history, now) {
  if (!Number.isFinite(amount) || amount < RULES.minPayment) return { ok: false, reason: `Enter at least RM ${RULES.minPayment}, so the bank fee stays small.` };
  if (amount > RULES.maxPayment) return { ok: false, reason: `Payments over RM ${RULES.maxPayment} need a call with the shelter first.` };
  const recent = history.filter(t => now - t < RULES.burstMinutes * 60000).length;
  return recent >= RULES.burstCount ? { ok: true, held: true, reason: "Several payments in a few minutes. This one waits for a manual check." } : { ok: true, held: false };
}
