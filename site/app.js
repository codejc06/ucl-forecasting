"use strict";
{
  const MODEL = { adjusted: "This model", dixon_coles: "Ratings only (Dixon-Coles)", elo: "Elo", blind_guess: "Blind guess" };
  const STAGE = { out: "out before the last 16", r16: "last 16", qf: "quarter-final", sf: "semi-final", final: "lost the final", win: "won it" };
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (cls) e.className = cls;
    return e;
  };
  // Under 1% and over 99% are not the same as impossible and certain.
  const pct = (p) => (p === 0 ? "0%" : p === 1 ? "100%" : p < 0.01 ? "<1%" : p > 0.99 ? ">99%" : `${Math.round(p * 100)}%`);
  const signed = (v, d = 3) => (v < 0 ? "−" : "+") + Math.abs(v).toFixed(d);
  const day = (iso, opt = { day: "numeric", month: "short", year: "numeric" }) => new Date(`${iso}T12:00:00`).toLocaleDateString("en-GB", opt);
  const nth = (n) => n + (["th", "st", "nd", "rd"][n % 100 > 10 && n % 100 < 14 ? 0 : n % 10] || "th");
  const slash = (s) => s.replace("-", "/");

  // --- tooltip ------------------------------------------------------------------------------
  const tip = $("tip");
  const place = (x, y) => {
    tip.style.left = `${Math.min(x + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${y + 18 + tip.offsetHeight > innerHeight ? y - tip.offsetHeight - 10 : y + 18}px`;
  };
  const hover = (sel, text) =>
    sel
      .attr("tabindex", 0)
      .attr("aria-label", (d) => text(d).replaceAll("\n", ", "))
      .on("pointermove", (e, d) => { tip.textContent = text(d); tip.hidden = false; place(e.clientX, e.clientY); })
      .on("focus", (e, d) => { const r = e.target.getBoundingClientRect(); tip.textContent = text(d); tip.hidden = false; place(r.right, r.top); })
      .on("pointerleave blur", () => { tip.hidden = true; });

  // Draw now, and again when the width changes.
  const chart = (id, height, draw) => {
    const box = typeof id === "string" ? $(id) : id;
    let width = 0;
    const paint = () => {
      const w = box.clientWidth;
      if (!w || w === width) return;
      width = w;
      const h = typeof height === "function" ? height(w) : height;
      d3.select(box).selectAll("svg").remove();
      draw(d3.select(box).append("svg").attr("viewBox", `0 0 ${w} ${h}`).attr("height", h), w, h);
    };
    paint();
    const watch = new ResizeObserver(paint);
    watch.observe(box);
    return () => { watch.disconnect(); d3.select(box).selectAll("svg").remove(); };
  };

  // --- the answer ----------------------------------------------------------------------------
  function answer(sim) {
    const top = [...sim.teams].sort((a, b) => b.p.win - a.p.win);
    const label = slash(sim.season);
    const [first, second] = top;
    const level = first.p.win - second.p.win <= sim.max_error; // too close for the simulation to call
    $("headline").textContent =
      first.p.win === 1 ? `${first.name} won the ${label} Champions League`
      : level ? `${first.name} and ${second.name} are level favourites to win the Champions League, at ${pct(first.p.win)}`
      : `${first.name} are favourites to win the Champions League, at ${pct(first.p.win)}`;
    const left = sim.fixtures.filter((f) => f.length === 3).length;
    if (first.p.win < 1) {
      $("lede").textContent = `That still leaves a ${pct(1 - first.p.win)} chance that someone else wins it. ${second.name} are next at ${pct(second.p.win)}, then ${top[2].name} at ${pct(top[2].p.win)}.`;
    }
    $("stamp").textContent = `Season ${label}, forecast from ${day(sim.as_of)}, ${sim.simulations.toLocaleString("en")} simulations. ${left ? `${left} league-phase matches left.` : ""}`;
    const rows = top.slice(0, 10);
    const max = d3.max(rows, (t) => Math.max(t.p.win, t.range[1]));
    rows.forEach((t) => {
      const row = el("div");
      const track = el("span");
      const bar = el("i");
      bar.style.width = `${(100 * t.p.win) / max}%`;
      const range = el("em");
      range.style.left = `${(100 * t.range[0]) / max}%`;
      range.style.width = `${(100 * (t.range[1] - t.range[0])) / max}%`;
      track.append(bar, range);
      row.title = `${t.name}: ${pct(t.p.win)}, range ${pct(t.range[0])} to ${pct(t.range[1])}`;
      row.append(el("span", t.name), track, el("b", pct(t.p.win)));
      $("hero-bars").append(row);
    });
    contenders(top.filter((t) => t.similar));
    weights(sim);
    simulator(sim);
  }

  function contenders(list) {
    const facts = (title, rows, empty) => {
      const box = el("div");
      box.append(el("h4", title));
      const ul = el("ul");
      rows.forEach((f) => {
        const li = el("li");
        li.append(el("b", `${f.trait}: ${nth(f.rank)} of 36`), el("span", f.value));
        ul.append(li);
      });
      box.append(rows.length ? ul : el("p", empty, "note"));
      return box;
    };
    const change = (who, v) => (Math.abs(v) < 0.005 ? `${who} changes almost nothing` : `${who} ${v > 0 ? "raises" : "lowers"} its expected goals by ${Math.round(100 * Math.abs(v))}%`);
    list.forEach((t) => {
      const card = el("article", undefined, "card");
      const head = el("header");
      const odds = el("p", pct(t.p.win), "odds");
      head.append(el("h3", t.name), odds);
      card.append(
        head,
        el("p", `Range ${pct(t.range[0])} to ${pct(t.range[1])}. Reaches the final ${pct(t.p.final)}, the semi-finals ${pct(t.p.sf)}. ${t.position ? `${nth(t.position)} in the table with ${t.points} points.` : ""}`, "note"),
        facts("Strengths", t.strengths, "Nothing in the top eight."),
        facts("Weaknesses", t.weaknesses, "Ranks in the top eight on everything we measure."),
      );
      const why = el("div");
      why.append(el("h4", "What moves the odds"), el("p", `Results alone would give ${pct(t.win_results_only)}. ${change("Recent form", t.adds.form)} and ${change("the squad", t.adds.squad)}.`));
      const like = el("div");
      like.append(el("h4", "Most similar past teams at this stage"));
      const ul = el("ul");
      t.similar.forEach((s) => {
        const li = el("li");
        li.append(el("b", `${s.club} ${slash(s.season)}`), el("span", STAGE[s.stage]));
        ul.append(li);
      });
      like.append(ul);
      card.append(why, like);
      $("cards").append(card);
    });
  }

  // --- odds over time ------------------------------------------------------------------------
  // One small chart per club, all on the same scale, so no club needs its own colour.
  function timeline(history) {
    const last = history.at(-1);
    const ranked = Object.keys(last.win).sort((a, b) => last.win[b] - last.win[a]);
    const names = ranked.slice(0, 6);
    const lines = ranked.filter((c, i) => i < 6 || last.win[c] >= 0.02);
    const live = history.find((d) => d.kind === "live");
    $("odds-note").textContent = `Hollow dots were calculated afterwards, using only the results known on that day and today’s squad list. ${live ? `Filled dots, from ${day(live.date)}, were saved on the day itself.` : ""}`;
    const max = d3.max(history, (d) => d3.max(lines, (c) => d.win[c]));
    const at = (d) => new Date(d.date);
    const text = (d) => `${day(d.date)}\n` + names.map((c) => [c, d.win[c]]).sort((a, b) => b[1] - a[1]).map(([c, v]) => `${c} ${(100 * v).toFixed(1)}%`).join("\n");
    names.forEach((club) => {
      const figure = el("figure");
      const caption = el("figcaption");
      caption.append(el("span", club), el("span", pct(last.win[club])));
      const box = el("div");
      figure.append(caption, box);
      $("odds-time").append(figure);
      chart(box, (w) => Math.min(300, Math.max(180, w * 0.42)), (svg, w, h) => {
        const x = d3.scaleTime(d3.extent(history, at), [40, w - 8]);
        const y = d3.scaleLinear([0, max], [h - 28, 8]).nice();
        y.ticks(3).forEach((v) => {
          svg.append("line").attr("class", "g").attr("x1", 40).attr("x2", w).attr("y1", y(v)).attr("y2", y(v));
          svg.append("text").attr("class", "m").attr("x", 32).attr("y", y(v) + 4).attr("text-anchor", "end").text(pct(v));
        });
        const [from, to] = x.domain();
        [[from, "start", 40], [to, "end", w]].forEach(([t, anchor, px]) => svg.append("text").attr("class", "m").attr("x", px).attr("y", h - 6).attr("text-anchor", anchor).text(d3.timeFormat("%-d %b")(t)));
        const path = (c, stroke, size) => svg.append("path").attr("d", d3.line((d) => x(at(d)), (d) => y(d.win[c]))(history)).attr("fill", "none").attr("stroke", stroke).attr("stroke-width", size);
        lines.filter((c) => c !== club).forEach((c) => path(c, "var(--soft)", 1.25));
        path(club, "var(--accent)", 2.5);
        svg.append("g").selectAll("circle").data(history).join("circle").attr("cx", (d) => x(at(d))).attr("cy", (d) => y(d.win[club])).attr("r", 3.5).attr("stroke", "var(--accent)").attr("stroke-width", 2).attr("fill", (d) => (d.kind === "live" ? "var(--accent)" : "var(--bg)"));
        const guide = svg.append("line").attr("class", "z").attr("y1", 8).attr("y2", h - 28).attr("visibility", "hidden");
        const xs = history.map((d) => x(at(d)));
        const edge = (i) => (i <= 0 ? 0 : i >= xs.length ? w : (xs[i - 1] + xs[i]) / 2);
        const zone = svg.append("g").selectAll("rect").data(history).join("rect").attr("x", (_, i) => edge(i)).attr("width", (_, i) => edge(i + 1) - edge(i)).attr("height", h).attr("fill", "transparent");
        hover(zone, text);
        zone.on("pointerenter.guide", (_, d) => guide.attr("x1", x(at(d))).attr("x2", x(at(d))).attr("visibility", "visible")).on("pointerleave.guide", () => guide.attr("visibility", "hidden"));
      });
    });
  }

  // --- how it did on past seasons --------------------------------------------------------------
  function record(r) {
    const s = r.seasons;
    const m = s.models;
    const me = m.adjusted;
    const n = s.by_season.length;
    const stats = [
      [`${me.winner_in_top3} of ${n}`, "winners were in its top 3"],
      [`${me.winner_in_top5} of ${n}`, "winners were in its top 5"],
      [`${me.favourite_won} of ${n}`, `favourites won (it expected about ${me.favourite_expected.toFixed(1)})`],
      [pct(me.mean_winner_chance), "average chance it gave the winner"],
    ];
    stats.forEach(([v, t]) => { const d = el("div"); d.append(el("b", v), el("span", t)); $("season-stats").append(d); });

    const row = (cells, tag = "td") => { const tr = el("tr"); cells.forEach((c) => tr.append(el(tag, c))); return tr; };
    const fill = (id, head, rows) => { const t = $(id); t.append(el("thead")); t.tHead.append(row(head, "th")); const b = t.createTBody(); rows.forEach((x) => b.append(row(x))); return b; };
    fill("season-table", ["Season", "Winner", "Chance given", "Rank", "Its favourite", "How the favourite did"],
      [...s.by_season].reverse().map((x) => [slash(x.season), x.winner, pct(x.adjusted.chance), nth(x.adjusted.rank), `${x.adjusted.favourite} ${pct(x.adjusted.favourite_chance)}`, STAGE[x.adjusted.favourite_stage]]));

    const order = ["adjusted", "dixon_coles", "elo", "blind_guess"];
    fill("season-models", ["Model", "Winner log loss", "Seasons not used for choices"],
      order.map((k) => [MODEL[k], m[k].winner_log_loss.toFixed(2), s.unused_seasons.winner_log_loss[k].toFixed(2)]));
    const blind = me.vs.blind_guess;
    const dc = me.vs.dixon_coles;
    $("season-text").textContent = `It beats a blind guess by ${Math.abs(blind.diff).toFixed(2)}, and the 95% range of ${Math.abs(blind.ci95[1]).toFixed(2)} to ${Math.abs(blind.ci95[0]).toFixed(2)} stays clear of zero. Against ratings only, the gap is ${Math.abs(dc.diff).toFixed(2)} and could be luck: the range runs from ${Math.abs(dc.ci95[0]).toFixed(2)} better to ${Math.abs(dc.ci95[1]).toFixed(2)} worse. On the ${s.unused_seasons.seasons.length} seasons that played no part in choosing the model, it did ${s.unused_seasons.winner_log_loss.adjusted < s.unused_seasons.winner_log_loss.dixon_coles ? "better" : "slightly worse"} than ratings only.`;

    const cal = me.calibration.qf;
    chart("calibration", cal.length * 46 + 26, (svg, w) => {
      const x = d3.scaleLinear([0, 1], [130, w - 50]);
      [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
        svg.append("line").attr("class", "g").attr("x1", x(v)).attr("x2", x(v)).attr("y1", 0).attr("y2", cal.length * 46);
        svg.append("text").attr("class", "m").attr("x", x(v)).attr("y", cal.length * 46 + 18).attr("text-anchor", "middle").text(`${v * 100}%`);
      });
      const g = svg.selectAll("g.r").data(cal).join("g").attr("transform", (_, i) => `translate(0,${i * 46})`);
      g.append("text").attr("y", 27).text((d) => `${pct(d.from)} to ${pct(d.to)}`);
      g.append("line").attr("x1", (d) => x(d.expected / d.clubs)).attr("x2", (d) => x(d.happened / d.clubs)).attr("y1", 23).attr("y2", 23).attr("stroke", "var(--soft)").attr("stroke-width", 5);
      g.append("circle").attr("cx", (d) => x(d.expected / d.clubs)).attr("cy", 23).attr("r", 6).attr("fill", "var(--tint)").attr("stroke", "var(--ink)").attr("stroke-width", 2);
      g.append("circle").attr("cx", (d) => x(d.happened / d.clubs)).attr("cy", 23).attr("r", 6).attr("fill", "var(--accent)").attr("stroke", "var(--tint)").attr("stroke-width", 2);
      hover(g.append("rect").attr("width", w).attr("height", 44).attr("fill", "transparent"), (d) => `${d.clubs} clubs given ${pct(d.from)} to ${pct(d.to)}\nExpected in the quarter-finals: ${d.expected}\nGot there: ${d.happened}`);
    });

    const v = r.matches.validation;
    const t = r.matches.test;
    const span = (list) => `${list[0].slice(0, 4)} to ${Number(list.at(-1).slice(0, 4)) + 1}`;
    const gap = (d) => (d ? `${signed(d.mean_diff)} (${signed(d.ci95[0])} to ${signed(d.ci95[1])})` : "");
    const names = { elo: "Elo", dixon_coles: "Ratings only (Dixon-Coles)", form: "+ form", squad: "+ squad", "form + squad": "+ form and squad", availability: "+ injury proxy", stability: "+ lineup stability", age: "+ squad age" };
    const body = fill("match-table", ["Model", `${span(v.seasons)} (choosing)`, `${span(t.seasons)} (test)`, "Test, change from ratings only"],
      Object.keys(names).map((k) => [names[k], v.models[k].log_loss.toFixed(3), t.models[k].log_loss.toFixed(3), gap(t.models[k].vs_dixon_coles)]));
    [...body.rows][Object.keys(names).indexOf(r.matches.chosen)].className = "best";
    const squad = v.models["form + squad"].vs_form;
    $("match-text").textContent = `The model in bold was chosen because it was best on ${span(v.seasons)}, where the squad improved on form alone by ${Math.abs(squad.mean_diff).toFixed(3)} (95% range ${signed(squad.ci95[0], 4)} to ${signed(squad.ci95[1], 4)}). On the test seasons the squad part did not help: form alone scored ${t.models.form.log_loss.toFixed(3)} against ${t.models["form + squad"].log_loss.toFixed(3)}. An early draft dropped the squad for that reason. We reversed it, because choosing after seeing the test would make the test worthless.`;

    methods(r, fill, span);

    const d = r.data;
    $("data-text").textContent = `${d.matches.toLocaleString("en")} matches from ${d.seasons} seasons: ${d.ucl.toLocaleString("en")} in the Champions League, the rest in seven domestic leagues. Squads, minutes and market values come from Transfermarkt through an open dataset.`;
    const a = s.analog_check;
    $("analog-text").textContent = `Similar teams are found on five things, each compared with the field of its own season: rating, value of the best eleven, knockout experience, recent form and points. They are context and do not change the odds. On ${a.clubs} past clubs they predicted who reaches the quarter-finals better than nothing (Brier score ${a.analogs.toFixed(3)} against ${a.same_for_all.toFixed(3)}, lower is better), but the simulator did better still (${a.simulator.toFixed(3)}).`;
  }

  // The numbers of the methods section. The text and equations are in index.html.
  function methods(r, fill, span) {
    const { settings: c, data: d, matches: { validation: v, test: t, chosen } } = r;
    const num = (x) => x.toLocaleString("en");
    $("m-data").textContent = `The match table holds ${num(d.matches)} results of ${d.clubs} clubs over ${d.seasons} seasons, of which ${num(d.ucl)} are Champions League matches. Results come from openfootball, football-data.org and an open Transfermarkt dataset. The last one also supplies market values, appearances and transfers. They are replayed in date order, so a squad profile for a given day contains only events from before that day.`;
    fill("m-settings", ["Setting", "Meaning", "Value", "How it was set"], [
      ["T", "Half-life of a match, in days", num(c.half_life_days), "Grid search"],
      ["σ team", "Prior spread of clubs within a country, in log goals", c.sigma_team, "Grid search"],
      ["σ country", "Prior spread of countries, in log goals", c.sigma_country, "Grid search"],
      ["w domestic", "Weight of a domestic match against a Champions League match", c.domestic_weight, "Grid search"],
      ["σ β", "Prior spread of the form and squad weights (section 4)", c.prior_sd, "Weak prior: a typical gap should move goals by 10 to 20% at most"],
    ]);
    $("m-sim").textContent = `The title chance has no closed form, because it depends on tie-breakers, draws and the bracket. It is estimated with S = ${num(c.runs)} simulated seasons, each with its own draw of the parameters:`;
    $("m-range").textContent = `The range next to each chance comes from ${c.range_draws} parameter draws with ${num(c.runs_per_draw)} seasons each, and is the 10th to 90th percentile of the ${c.range_draws} title chances. It shows doubt about the ratings. It includes a little simulation noise and leaves out anything the model does not measure.`;
    $("m-split").innerHTML = "<b>Separation.</b> ";
    $("m-split").append(`Features were chosen on ${span(v.seasons)} (${num(v.models[chosen].n)} matches). The seasons ${span(t.seasons)} (${num(t.models[chosen].n)} matches) were kept for testing.`);
    const names = { elo: "Elo", dixon_coles: "Dixon-Coles", [chosen]: "Dixon-Coles + form and squad" };
    const body = fill("m-results", ["Model", "Log loss", "Brier", "RPS", "Accuracy", "Calibration error"],
      Object.keys(names).map((k) => { const m = t.models[k]; return [names[k], m.log_loss.toFixed(3), m.brier.toFixed(3), m.rps.toFixed(3), `${(100 * m.accuracy).toFixed(1)}%`, m.ece.toFixed(3)]; }));
    body.rows[2].className = "best";
    const elo = t.models.elo.vs_dixon_coles;
    const mine = t.models[chosen].vs_dixon_coles;
    const range = (x) => `${signed(x.mean_diff)} (95% interval ${signed(x.ci95[0])} to ${signed(x.ci95[1])})`;
    const clear = (x) => x.ci95[0] > 0 || x.ci95[1] < 0;
    $("m-reading").textContent = `Lower is better except for accuracy. Against plain Dixon-Coles, the log loss of Elo differs by ${range(elo)}, which is ${clear(elo) ? "a clear difference" : "within what luck could produce"}. The form and squad adjustment differs by ${range(mine)}, which is ${clear(mine) ? "a clear difference" : "within what luck could produce"}. So the evidence supports the goal model over Elo${clear(mine) ? ", and the adjustment on top of it." : ", but the test alone does not prove that the adjustment helps."}`;
  }

  function weights(sim) {
    const meaning = {
      value: ["Value", "Log market value of the eleven most valuable players"],
      depth: ["Depth", "Log market value of players 12 to 18"],
      experience: ["Experience", "Log of average Champions League knockout minutes, top 18 players"],
      form: ["Form", "Equation 5"],
    };
    const t = $("m-weights");
    const row = (cells, tag) => { const tr = el("tr"); cells.forEach((c) => tr.append(el(tag, c))); return tr; };
    t.append(el("thead"));
    t.tHead.append(row(["Feature", "Definition", "Weight", "Std. error", "Multiplier"], "th"));
    const body = t.createTBody();
    Object.entries(sim.weights).forEach(([k, { weight, sd }]) => body.append(row([...(meaning[k] ?? [k, ""]), signed(weight), sd.toFixed(3), `×${Math.exp(weight).toFixed(2)}`], "td")));
  }

  function simulator(sim) {
    const COLS = [["name", "Club"], ["win", "Winner"], ["final", "Final"], ["sf", "Semis"], ["qf", "Quarters"], ["r16", "Last 16"], ["top8", "Top 8"], ["playoff", "9–24"], ["out", "Out"], ["now", "Pts"], ["points", "End pts"]];
    const official = sim.teams.map((t) => ({ points: t.expected_points, ...t.p }));
    const open = sim.fixtures.map((f, i) => ({ f, i })).filter(({ f }) => f.length === 3);
    let chosen = {};
    let current = official;
    let base = null; // same dice, no results set: what changes are measured against
    let sort = { key: "win", dir: -1 };

    const draw = () => {
      const t = $("table");
      const q = $("search").value.trim().toLowerCase();
      const moved = Object.keys(chosen).length && base;
      const rows = sim.teams.map((team, i) => ({ i, name: team.name, now: team.points, ...current[i] })).filter((r) => r.name.toLowerCase().includes(q));
      rows.sort((a, b) => (sort.key === "name" ? a.name.localeCompare(b.name) * sort.dir : (a[sort.key] - b[sort.key]) * sort.dir || b.points - a.points));
      const head = el("thead");
      const tr = head.insertRow();
      COLS.forEach(([key, title]) => {
        const th = el("th");
        const b = el("button", title + (sort.key === key ? (sort.dir < 0 ? " ↓" : " ↑") : ""));
        b.type = "button";
        b.id = `sort-${key}`;
        b.addEventListener("click", () => {
          sort = { key, dir: sort.key === key ? -sort.dir : key === "name" ? 1 : -1 };
          draw();
          $(`sort-${key}`).focus();
        });
        th.setAttribute("aria-sort", sort.key === key ? (sort.dir < 0 ? "descending" : "ascending") : "none");
        th.append(b);
        tr.append(th);
      });
      const body = el("tbody");
      rows.forEach((r) => {
        const line = body.insertRow();
        COLS.forEach(([key]) => {
          const v = r[key];
          const td = el("td", key === "name" || key === "now" ? v : key === "points" ? v.toFixed(1) : pct(v));
          if (!["name", "now", "points"].includes(key)) {
            td.className = "p";
            td.style.setProperty("--w", `${v * 100}%`);
            const d = moved ? Math.round(100 * (v - base[r.i][key])) : 0;
            if (d) td.append(el("small", (d > 0 ? "+" : "−") + Math.abs(d)));
          }
          line.append(td);
        });
      });
      t.replaceChildren(head, body);
    };

    // The simulation runs in a worker, so the page never freezes.
    let worker = null;
    try { worker = new Worker("worker.js"); } catch { /* opened as a file: run on the page */ }
    const waiting = new Map();
    let id = 0;
    if (worker) {
      worker.onmessage = ({ data }) => { waiting.get(data.id).done(data.result); waiting.delete(data.id); };
      // Some hosts block workers. Then do the waiting jobs on the page instead.
      worker.onerror = () => {
        worker = null;
        waiting.forEach(({ done, picks }) => done(UCLSim.simulate(sim, picks, 5000)));
        waiting.clear();
      };
    }
    const simulate = (picks) =>
      new Promise((done) => {
        if (!worker) return done(UCLSim.simulate(sim, picks, 5000));
        waiting.set(++id, { done, picks });
        worker.postMessage({ id, data: sim, chosen: picks, n: 5000 });
      });

    let request = 0;
    const update = async () => {
      const n = Object.keys(chosen).length;
      $("chosen-count").textContent = n ? `${n} result${n > 1 ? "s" : ""} set` : "No results set";
      $("reset").disabled = !n;
      const mine = ++request;
      if (!n) {
        current = official;
        $("sim-status").textContent = `Forecast, ${sim.simulations.toLocaleString("en")} simulations`;
        return draw();
      }
      $("sim-status").textContent = "Simulating…";
      base ??= await simulate({});
      const result = await simulate(chosen);
      if (mine !== request) return; // a newer choice was made meanwhile
      current = result;
      $("sim-status").textContent = "Your scenario, 5,000 simulations";
      draw();
    };

    const box = $("fixtures");
    d3.groups(open, ({ f }) => f[2]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).forEach(([date, list]) => {
      box.append(el("h4", day(date, { weekday: "long", day: "numeric", month: "long" })));
      list.forEach(({ f, i }) => {
        const [home, away] = [sim.teams[f[0]].name, sim.teams[f[1]].name];
        const row = el("div", undefined, "fx");
        const seg = el("div", undefined, "seg");
        [[1, "Home", `${home} win`], [0, "Draw", "Draw"], [-1, "Away", `${away} win`]].forEach(([value, text, name]) => {
          const b = el("button", text);
          b.type = "button";
          b.setAttribute("aria-pressed", "false");
          b.setAttribute("aria-label", `${home} v ${away}: ${name}`);
          b.addEventListener("click", () => {
            const on = chosen[i] !== value;
            chosen = { ...chosen };
            delete chosen[i];
            if (on) chosen[i] = value;
            [...seg.children].forEach((c) => c.setAttribute("aria-pressed", String(on && c === b)));
            update();
          });
          seg.append(b);
        });
        row.append(el("span", home), seg, el("span", away));
        box.append(row);
      });
    });
    if (!open.length) {
      box.append(el("p", "The league phase is over, so there are no results left to set. The table shows the knockout forecast."));
      $("sim-intro").textContent = "The league phase is finished. The table shows each club’s chances in the knockout rounds.";
    }
    $("reset").addEventListener("click", () => {
      chosen = {};
      box.querySelectorAll("[aria-pressed=true]").forEach((b) => b.setAttribute("aria-pressed", "false"));
      update();
    });
    $("search").addEventListener("input", draw);
    update();
  }

  // --- start -----------------------------------------------------------------------------------
  const load = (name) => fetch(`data/${name}.json`).then((r) => { if (!r.ok) throw new Error(name); return r.json(); });
  load("simulation").then(answer).catch((e) => { console.error(e); $("lede").textContent = "The forecast could not be loaded. If you opened this file directly, run “make serve” and use the address it prints."; });
  load("history").then(timeline).catch(console.error);
  load("report").then(record).catch(console.error);
}
