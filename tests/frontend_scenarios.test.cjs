const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const path = require("node:path");
const root = path.join(__dirname, "..");
const html = fs.readFileSync(path.join(root, "frontend", "index.html"), "utf8");
const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
assert.equal(new Set(ids).size, ids.length);

class Node {
  constructor() {
    this.children=[]; this.style={}; this.classList={toggle(){},add(){},remove(){}};
    this.textContent=""; this.value=""; this.handlers={}; this.attrs={}; this.subnodes={};
  }
  append(...nodes){this.children.push(...nodes);}
  replaceChildren(...nodes){this.children=nodes;}
  setAttribute(k,v){this.attrs[k]=v;}
  addEventListener(name,handler){this.handlers[name]=handler;}
  querySelector(selector){return this.subnodes[selector] ||= new Node();}
}
const nodes=Object.fromEntries(ids.map(id=>[id,new Node()]));
const fields=["education_of_employee","has_job_experience","requires_job_training","no_of_employees",
  "yr_of_estab","region_of_employment","prevailing_wage","unit_of_wage","full_time_position"];
nodes["scenario-form"].elements=Object.fromEntries(fields.map(name=>[name,new Node()]));
const context=vm.createContext({document:{
  getElementById(id){assert.ok(nodes[id],"missing "+id);return nodes[id];},
  createElement:()=>new Node(),querySelectorAll:()=>[]
},window:{addEventListener(){},scrollTo(){}},location:{hash:"#scenario"},console});
vm.runInContext(fs.readFileSync(path.join(root,"frontend","app.js"),"utf8").replace(/\nconnect\(\);\s*$/,""),context);
const presets=JSON.parse(vm.runInContext("JSON.stringify(scenarioPresets)",context));
const picker=html.match(/<select id="scenario-preset"[\s\S]*?<\/select>/)[0];
const optionValues=[...picker.matchAll(/<option value="([^"]+)"/g)].map(m=>m[1]).filter(k=>k!=="custom");
assert.deepEqual(optionValues,Object.keys(presets));
assert.equal(optionValues.length,8);
assert.deepEqual(new Set(Object.values(presets).map(p=>p.unit_of_wage)),new Set(["Year","Hour","Week","Month"]));
assert.deepEqual(new Set(Object.values(presets).map(p=>p.education_of_employee)),new Set(["Bachelor's","Master's","Doctorate","High School"]));
let revision=vm.runInContext("state.revision",context);
for(const [key, preset] of Object.entries(presets)){
  assert.deepEqual(Object.keys(preset).sort(),[...fields].sort());
  assert.ok(Number.isInteger(preset.no_of_employees) && preset.no_of_employees>=1 && preset.no_of_employees<=602069);
  assert.ok(Number.isInteger(preset.yr_of_estab) && preset.yr_of_estab>=1800 && preset.yr_of_estab<=2016);
  assert.ok(preset.prevailing_wage>=2.1367 && preset.prevailing_wage<=319210.27);
  assert.ok(["Northeast","South","West","Midwest","Island"].includes(preset.region_of_employment));
  for (const field of ["has_job_experience","requires_job_training","full_time_position"]) assert.ok(["Y","N"].includes(preset[field]));
  nodes["result-content"].hidden=false;
  nodes["scenario-preset"].value=key;
  nodes["scenario-preset"].handlers.change();
  for(const [field,value] of Object.entries(preset)) assert.equal(nodes["scenario-form"].elements[field].value,String(value));
  assert.equal(vm.runInContext("state.revision",context),++revision);
  assert.ok(nodes["result-content"].hidden); // No stale prediction or automatic submission.
}
nodes["scenario-form"].elements.prevailing_wage.value="5000";
nodes["scenario-form"].handlers.input();
assert.equal(nodes["scenario-preset"].value,"custom");
assert.equal(nodes["scenario-form"].elements.prevailing_wage.value,"5000");
assert.equal(vm.runInContext("state.revision",context),++revision);
nodes["scenario-preset"].handlers.change();
assert.equal(nodes["scenario-form"].elements.prevailing_wage.value,"5000");
assert.equal(vm.runInContext("state.revision",context),revision);
nodes["scenario-form"].handlers.reset();
assert.equal(nodes["scenario-preset"].value,"annual_reference");
assert.equal(vm.runInContext("state.revision",context),++revision);
assert.ok(nodes["result-content"].hidden);
console.log("Eight synthetic examples, feature coverage, custom mode and stale-result protection: PASS");
