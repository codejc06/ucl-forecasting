// The tournament simulator from src/ucl_forecaster/tournament.py, for the browser.
// Same rules and the same parameter draws; tests/js/parity.js checks they give the same answers.
"use strict";

const UCLSim = (() => {
  const ROUNDS = ["top8", "playoff", "out", "r16", "qf", "sf", "final", "win"];
  const PLAYOFF_GROUPS = [[[8, 9], [22, 23]], [[10, 11], [20, 21]], [[12, 13], [18, 19]], [[14, 15], [16, 17]]];
  const R16_HOSTS = [[6, 7], [4, 5], [2, 3], [0, 1]];

  // Small seeded random generator. The same simulation number always gets the same luck, so when
  // you change one result, the difference you see comes from that result and not from new dice.
  function generator(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const mix = (a, b) => Math.imul(a + 1, 0x9e3779b1) ^ Math.imul(b + 7, 0x85ebca6b);

  function poisson(rate, rnd) {
    const limit = Math.exp(-rate);
    let k = 0;
    let p = rnd();
    while (p > limit) {
      k += 1;
      p *= rnd();
    }
    return k;
  }

  function tau(x, y, lam, mu, rho) {
    if (x === 0 && y === 0) return 1 - lam * mu * rho;
    if (x === 0 && y === 1) return 1 + lam * rho;
    if (x === 1 && y === 0) return 1 + mu * rho;
    if (x === 1 && y === 1) return 1 - rho;
    return 1;
  }

  // One Dixon-Coles scoreline: Poisson goals, kept with probability tau / max(tau).
  function score(lam, mu, rho, rnd) {
    const top = Math.max(1, 1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho);
    for (;;) {
      const x = poisson(lam, rnd);
      const y = poisson(mu, rnd);
      if (rnd() * top <= tau(x, y, lam, mu, rho)) return [x, y];
    }
  }

  // A scoreline given the result you chose: draw until it fits.
  function scoreGiven(result, lam, mu, rho, rnd) {
    for (let i = 0; i < 400; i++) {
      const s = score(lam, mu, rho, rnd);
      if (Math.sign(s[0] - s[1]) === result) return s;
    }
    return result > 0 ? [1, 0] : result < 0 ? [0, 1] : [0, 0];
  }

  // Probabilities of every scoreline up to max-max, for the match cards.
  function grid(lam, mu, rho, max = 10) {
    const pois = (rate) => {
      const p = [Math.exp(-rate)];
      for (let k = 1; k <= max; k++) p.push((p[k - 1] * rate) / k);
      return p;
    };
    const h = pois(lam);
    const a = pois(mu);
    const g = h.map((ph, x) => a.map((pa, y) => ph * pa * tau(x, y, lam, mu, rho)));
    const total = g.flat().reduce((s, v) => s + v, 0);
    return g.map((row) => row.map((v) => v / total));
  }

  function outcome(g) {
    const p = [0, 0, 0];
    g.forEach((row, x) => row.forEach((v, y) => (p[x > y ? 0 : x === y ? 1 : 2] += v)));
    return p;
  }

  // Places 1-36 by UEFA's tie-breakers, as in rank_table().
  function rank(fixtures, scores, clubs, rnd) {
    const s = Array.from({ length: clubs }, () => ({ pts: 0, gd: 0, gf: 0, ag: 0, w: 0, aw: 0, met: [], lot: rnd() }));
    fixtures.forEach(([h, a], i) => {
      const [x, y] = scores[i];
      const H = s[h];
      const A = s[a];
      H.pts += x > y ? 3 : x === y ? 1 : 0;
      A.pts += y > x ? 3 : x === y ? 1 : 0;
      H.gd += x - y;
      A.gd += y - x;
      H.gf += x;
      A.gf += y;
      A.ag += y;
      if (x > y) H.w += 1;
      if (y > x) {
        A.w += 1;
        A.aw += 1;
      }
      H.met.push(a);
      A.met.push(h);
    });
    const sum = (t, key) => t.met.reduce((v, o) => v + s[o][key], 0);
    const keys = [
      (t) => t.pts, (t) => t.gd, (t) => t.gf, (t) => t.ag, (t) => t.w, (t) => t.aw,
      (t) => sum(t, "pts"), (t) => sum(t, "gd"), (t) => sum(t, "gf"), (t) => t.lot,
    ];
    const order = [...s.keys()].sort((i, j) => {
      for (const key of keys) {
        const d = key(s[j]) - key(s[i]);
        if (d) return d;
      }
      return 0;
    });
    return { order, points: s.map((t) => t.pts) };
  }

  const pairKey = (a, b) => (a < b ? `${a}-${b}` : `${b}-${a}`);

  // data: simulation.json. chosen: {fixture index: 1 home win, 0 draw, -1 away win}.
  function simulate(data, chosen = {}, n = 5000) {
    const clubs = data.teams.length;
    const b = data.browser;
    const count = Object.fromEntries(ROUNDS.map((r) => [r, new Array(clubs).fill(0)]));
    const points = new Array(clubs).fill(0);
    const legs = new Map(data.knockout.legs.map(([h, a, x, y]) => [`${h}-${a}`, [x, y]]));
    const winners = new Map(data.knockout.winners.map(([r, x, y, w]) => [`${r}:${pairKey(x, y)}`, w]));
    const drawn = Object.fromEntries(
      Object.entries(data.knockout.drawn).map(([r, pairs]) => [r, new Set(pairs.map(([x, y]) => pairKey(x, y)))]),
    );

    for (let sim = 0; sim < n; sim++) {
      const d = sim % b.mu.length;
      const att = b.attack[d];
      const def = b.defence[d];
      const rho = b.rho[d];
      const rates = (h, a, neutral) => [
        Math.exp(b.mu[d] + (neutral ? 0 : b.home_adv[d]) + att[h] - def[a]),
        Math.exp(b.mu[d] + att[a] - def[h]),
      ];

      const scores = data.fixtures.map((f, i) => {
        if (f.length > 3) return [f[3], f[4]];
        const rnd = generator(mix(sim, i));
        const [lam, mu] = rates(f[0], f[1], false);
        return i in chosen ? scoreGiven(chosen[i], lam, mu, rho, rnd) : score(lam, mu, rho, rnd);
      });

      const rnd = generator(mix(sim, 9999));
      const { order, points: pts } = rank(data.fixtures, scores, clubs, rnd);
      pts.forEach((p, i) => (points[i] += p));
      order.forEach((c, place) => (count[place < 8 ? "top8" : place < 24 ? "playoff" : "out"][c] += 1));

      const leg = (h, a, neutral) => {
        const [lam, mu] = rates(h, a, neutral);
        return { s: legs.get(`${h}-${a}`) || score(lam, mu, rho, rnd), lam, mu };
      };
      // `high` hosts the second leg; the final is one match on neutral ground.
      const tie = (round, low, high) => {
        const known = winners.get(`${round}:${pairKey(low, high)}`);
        if (known !== undefined) return known;
        const last = leg(high, low, round === "final");
        let margin = last.s[0] - last.s[1];
        if (round !== "final") {
          const first = leg(low, high, false);
          margin += first.s[1] - first.s[0];
        }
        if (margin === 0) margin = poisson(last.lam / 3, rnd) - poisson(last.mu / 3, rnd);
        if (margin === 0) margin = rnd() < 0.5 ? -1 : 1;
        return margin > 0 ? high : low;
      };
      // Pair a[0], a[1] with b straight or crossed: by lot, or as really drawn.
      const draw = (round, a, c) => {
        let cross = rnd() < 0.5;
        const real = drawn[round];
        if (real) {
          for (let i = 0; i < 2; i++) for (let j = 0; j < 2; j++) if (real.has(pairKey(a[i], c[j]))) cross = i !== j;
        }
        return cross ? [c[1], c[0]] : c;
      };
      const tally = (round, list) => list.forEach((c) => (count[round][c] += 1));
      const at = (seeds) => seeds.map((i) => order[i]);
      const two = (round, low, high) => [tie(round, low[0], high[0]), tie(round, low[1], high[1])];

      const w = PLAYOFF_GROUPS.map(([strong, weak], g) => {
        const high = at(strong);
        const through = two("playoff", draw("playoff", high, at(weak)), high);
        const hosts = at(R16_HOSTS[g]);
        const guests = draw("r16", hosts, through);
        tally("r16", [...hosts, ...guests]);
        return two("r16", guests, hosts);
      });
      const w78 = draw("qf", w[3], w[0]);
      const w56 = draw("qf", w[2], w[1]);
      tally("qf", w.flat());
      const upper = two("qf", w78, w[3]);
      const lower = draw("sf", upper, two("qf", w56, w[2]));
      tally("sf", [...upper, ...lower]);
      const finalists = two("sf", lower, upper);
      tally("final", finalists);
      count.win[tie("final", finalists[0], finalists[1])] += 1;
    }
    return data.teams.map((_, i) => ({
      points: points[i] / n,
      ...Object.fromEntries(ROUNDS.map((r) => [r, count[r][i] / n])),
    }));
  }

  return { simulate, grid, outcome, rank, score, generator, ROUNDS };
})();

if (typeof module !== "undefined") module.exports = UCLSim;
