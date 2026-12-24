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
// Share a pool by uncovered need. No rescuer gets more than 30% of it; whatever can't be placed is carried over.
export function split(animals, pool) {
  const left = animals.map(a => Math.max(a.goal - a.covered, 0)), out = animals.map(() => 0), used = {}, cap = pool * RULES.rescuerShare; let rest = pool;
  for (let round = 0; round < 50 && rest > 0.005; round++) {
    const room = animals.map((a, i) => Math.min(left[i] - out[i], cap - (used[a.rescuer] || 0))), w = left.map((v, i) => room[i] > 0.005 ? v - out[i] : 0), sum = w.reduce((p, q) => p + q, 0);
    if (sum <= 0) break; let given = 0;
    animals.forEach((a, i) => { if (w[i] <= 0) return; const g = Math.min(rest * w[i] / sum, left[i] - out[i], cap - (used[a.rescuer] || 0)); if (g > 0) { out[i] += g; used[a.rescuer] = (used[a.rescuer] || 0) + g; given += g; } });
    rest -= given; if (given < 0.005) break;
  }
  const shares = out.map(v => Math.floor(v * 100) / 100); return { shares, carried: Math.round((pool - shares.reduce((p, q) => p + q, 0)) * 100) / 100 };
}
// An animal went home after some days: what was paid for it but not needed. Vet care counts as spent first.
export const unused = (a, days) => Math.round(Math.max(a.covered - a.extra - Math.max(days, 0) * a.rate, 0) * 100) / 100;
export function checkPayment(amount, history, now) {
  if (!Number.isFinite(amount) || amount < RULES.minPayment) return { ok: false, reason: `Enter at least RM ${RULES.minPayment}, so the bank fee stays small.` };
  if (amount > RULES.maxPayment) return { ok: false, reason: `Payments over RM ${RULES.maxPayment} need a call with the shelter first.` };
  const recent = history.filter(t => now - t < RULES.burstMinutes * 60000).length;
  return recent >= RULES.burstCount ? { ok: true, held: true, reason: "Several payments in a few minutes. This one waits for a manual check." } : { ok: true, held: false };
}
