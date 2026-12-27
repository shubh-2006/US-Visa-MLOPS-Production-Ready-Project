const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
const frontend = path.join(__dirname, "..", "frontend");
const html = fs.readFileSync(path.join(frontend, "index.html"), "utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]);
assert.equal(new Set(ids).size, ids.length);
class Node {
  constructor() { this.children = []; this.style={}; this.classList={toggle(){},remove(){},add(){}}; this.textContent=""; }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children=nodes; }
  setAttribute() {}
  addEventListener() {}
  querySelector() { return new Node(); }
}
const nodes = Object.fromEntries(ids.map(id => [id,new Node()]));
const ctx = vm.createContext({document:{getElementById(id){assert.ok(nodes[id],"missing "+id); return nodes[id];},createElement:()=>new Node(),querySelectorAll:()=>[]},window:{addEventListener(){},scrollTo(){}},location:{hash:"#scenario"},console});
const code=fs.readFileSync(path.join(frontend, "app.js"), "utf8").replace(/\nconnect\(\);\s*$/, "");
vm.runInContext(code,ctx);
vm.runInContext("renderClassMetrics([[2751,653],[735,957]])",ctx);
assert.deepEqual(nodes["class-rows"].children.map(row=>row.children.map(cell=>cell.textContent)),[["Certified","78.92%","80.82%","79.85%","3,404"],["Denied","59.44%","56.56%","57.96%","1,692"]]);
assert.equal(nodes["baseline-accuracy"].textContent,"66.80%");
assert.equal(nodes["baseline-f1"].textContent,"40.05%");
vm.runInContext("renderClassMetrics([[2758,646],[719,973]])",ctx);
assert.equal(nodes["class-rows"].children[1].children[2].textContent,"57.51%");
vm.runInContext("renderClassMetrics(null)",ctx);
assert.equal(nodes["baseline-accuracy"].textContent,"—");
assert.equal(nodes["class-rows"].children.length,1);
console.log("UI class metrics, baseline, both partitions and unavailable state: PASS");
