"use strict";
importScripts("sim.js");
onmessage = ({ data: { id, data, chosen, n } }) => postMessage({ id, result: UCLSim.simulate(data, chosen, n) });
