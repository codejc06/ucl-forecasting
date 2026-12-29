// The browser simulator must agree with Python: node tests/js/parity.js [simulation.json]
const fs = require("fs");
const path = require("path");
const sim = require("../../site/sim.js");

const file = process.argv[2] || path.join(__dirname, "../../site/data/simulation.json");
const data = JSON.parse(fs.readFileSync(file));
const n = 20000;
const result = sim.simulate(data, {}, n);
let worst = [0];
for (const [i, team] of data.teams.entries()) {
  for (const round of sim.ROUNDS) {
    const diff = Math.abs(result[i][round] - team.p[round]);
    if (diff > worst[0]) worst = [diff, team.name, round, result[i][round], team.p[round]];
  }
}
// Both sides carry Monte Carlo error, and the browser reuses a few hundred parameter sets.
const ok = worst[0] < 0.035;
console.log(`${ok ? "ok" : "FAILED"}: largest gap ${worst[0].toFixed(3)} (${worst.slice(1).join(", ")})`);

const open = data.fixtures.findIndex((f) => f.length === 3);
if (open >= 0) {
  const won = sim.simulate(data, { [open]: 1 }, 4000)[data.fixtures[open][0]].points;
  const lost = sim.simulate(data, { [open]: -1 }, 4000)[data.fixtures[open][0]].points;
  if (Math.abs(won - lost - 3) > 1e-9) throw new Error(`a win must be worth 3 points, got ${won - lost}`);
}
process.exit(ok ? 0 : 1);
