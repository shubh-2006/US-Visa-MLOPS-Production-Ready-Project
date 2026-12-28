const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root,"frontend","index.html"),"utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m=>m[1]);
assert.equal(new Set(ids).size,ids.length);

class Node {
  constructor(tag) {
    this.tag=tag; this.children=[]; this.textContent=""; this.attrs={}; this.hidden=false;
    this.style={setProperty(){}}; this.classList={toggle(){},add(){},remove(){}};
  }
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(key,value){this.attrs[key]=value;}
  addEventListener(){}
  querySelector(){return new Node("div");}
}
const nodes=Object.fromEntries(ids.map(id=>[id,new Node("div")]));
nodes["importance-metric"].value="average_precision_drop";
const read=(name)=>JSON.parse(fs.readFileSync(path.join(root,"reports","research",name+".json"),"utf8"));
const comparison=read("comparison_report"), nested=read("nested_report"), diagnostics=read("diagnostics_report");
const snapshot={comparison,nested,diagnostics,sources:read("manifest").reports};
const model={};
for(const name of ["validation","holdout"]){
  const d=diagnostics[name];
  model[name]={n:d.n,metrics:{...d.metrics,pr_auc:d.metrics.average_precision},minimum_class_support_for_audit:20,
    confusion_matrix:name==="holdout"?[[2751,653],[735,957]]:[[2758,646],[719,973]],
    subgroup_audit:d.subgroup_uncertainty.map(r=>({...r,denied_recall:r.denied_recall?.estimate??null,false_denied_rate:r.false_denied_rate?.estimate??null}))};
}
const ctx=vm.createContext({document:{getElementById(id){assert.ok(nodes[id],"missing "+id);return nodes[id];},
  createElement:tag=>new Node(tag),createElementNS:(_,tag)=>new Node(tag),querySelectorAll:()=>[]},
  window:{addEventListener(){},scrollTo(){}},location:{hash:"#diagnostics"},console,snapshot,model});
vm.runInContext(fs.readFileSync(path.join(root,"frontend","app.js"),"utf8").replace(/\nconnect\(\);\s*$/,""),ctx);
vm.runInContext("state.model=model; state.research=snapshot; renderResearch(); renderPartition()",ctx);
assert.equal(nodes["comparison-rows"].children.length,4);
assert.equal(nodes["comparison-rows"].children[0].children[0].textContent,"Tuned Random Forest");
assert.equal(nodes["study-detail-rows"].children.length,9);
assert.equal(nodes["importance-rows"].children.length,9);
assert.equal(nodes["stress-rows"].children.length,5);
assert.equal(nodes["research-comparison-sha"].textContent,snapshot.sources.comparison.sha256);
assert.equal(nodes["research-nested-sha"].textContent,snapshot.sources.nested.sha256);
assert.equal(nodes["research-diagnostics-sha"].textContent,snapshot.sources.diagnostics.sha256);
assert.equal(nodes["roc-chart"].children[0].tag,"svg");
assert.equal(nodes["calibration-chart"].children[0].tag,"svg");
assert.equal(nodes["evaluation-metrics"].children[1].children[1].textContent,"68.91%");
assert.ok(nodes["evaluation-metrics"].children[1].children[2].textContent.includes("95% CI"));
assert.equal(nodes["audit-rows"].children.length,6);
assert.equal(nodes["audit-rows"].children[5].children[4].children[0].children.length,2); // suppressed Oceania denied recall
assert.equal(nodes["audit-rows"].children[5].children[5].children[0].children.length,3);
vm.runInContext('state.study="repeated"; renderExperiments(); setPartition("validation")',ctx);
assert.equal(nodes["comparison-rows"].children.length,12);
assert.equal(nodes["study-detail-rows"].children.length,5);
assert.equal(nodes["evaluation-metrics"].children[1].children[1].textContent,"69.47%");
assert.equal(nodes["ece-value"].textContent,"ECE 2.01%");
nodes["importance-metric"].value="macro_f1_drop";
vm.runInContext("renderImportance()",ctx);
assert.equal(nodes["importance-rows"].children.length,9);
vm.runInContext('state.research=null; state.researchError="No verified snapshot"; renderResearch(); renderPartition()',ctx);
assert.ok(nodes["experiments-content"].hidden);
assert.ok(nodes["diagnostics-content"].hidden);
assert.ok(nodes["evaluation-curves"].hidden);
assert.ok(nodes["research-source-block"].hidden);
assert.equal(nodes["research-comparison-sha"].textContent,"—");
assert.equal(nodes["roc-chart"].children.length,0);
assert.equal(nodes["evaluation-metrics"].children[1].children.length,2);
console.log("Research rendering, study and metric selection, both partitions, suppression and missing snapshot: PASS");
