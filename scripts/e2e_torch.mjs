// 真实 PyTorch 训练循环：两台机器、多轮、里程碑评测、进程被杀后回退、暂停恢复、存储清理
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, existsSync, readdirSync, createWriteStream, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
const HUB = process.cwd(), EC = process.env.EC, PY = process.env.PY, DIR = mkdtempSync(process.env.OUT + "/e2e-");
const PORT = Number(process.env.PORT || 18801), B = "http://127.0.0.1:" + PORT, BIN = EC + "/target/release/tengen";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const t0 = Date.now(), log = (...a) => console.log(((Date.now() - t0) / 1000).toFixed(0).padStart(4) + "s", ...a);
const req = async (path, { method, body, cookie, key } = {}) => {
  const res = await fetch(B + path, { method: method ?? (body ? "POST" : "GET"), headers: { origin: B, ...(body ? { "content-type": "application/json" } : {}), ...(cookie ? { cookie } : {}), ...(key ? { authorization: "Bearer " + key } : {}) }, body: body && JSON.stringify(body) });
  const t = await res.text(); let d; try { d = JSON.parse(t); } catch { d = t; } return { s: res.status, d, res };
};
const ok = (c, m) => { log((c ? "PASS " : "FAIL ") + m); if (!c) process.exitCode = 1; };
for (const f of readdirSync("migrations").sort()) execFileSync("npx", ["wrangler", "d1", "execute", "tengen-hub", "--local", "--persist-to", DIR, "--yes", "--file", "migrations/" + f], { stdio: "pipe" });
const srv = spawn(join(HUB, "node_modules/.bin/wrangler"), ["dev", "--local", "--ip", "127.0.0.1", "--port", String(PORT), "--local-upstream", "127.0.0.1:" + PORT, "--persist-to", DIR, "--test-scheduled",
  "--var", "BETTER_AUTH_SECRET:e2e-local-secret-at-least-thirty-two-chars-long", "--var", "BETTER_AUTH_URL:" + B, "--var", "ADMIN_EMAIL:admin@tengen.local", "--var", "BOOTSTRAP_FIRST_USER_ADMIN:true", "--var", "REQUIRE_EMAIL_VERIFICATION:false"], { stdio: ["ignore", "pipe", "pipe"] });
const sl = createWriteStream(DIR + "/server.log"); srv.stdout.pipe(sl); srv.stderr.pipe(sl);
const procs = [];
const childrenOf = (pid) => {
  try { return execFileSync("pgrep", ["-P", String(pid)], {encoding:"utf8"}).trim().split(/\s+/).map(Number); }
  catch { return []; }
};
const noExecutors = (pids) => pids.every(pid => {
  try { process.kill(pid, 0); return false; } catch (e) { return e.code === "ESRCH"; }
});
const stopAll = () => {
  for (const p of procs) if (p.exitCode === null && p.signalCode === null) {
    for (const child of childrenOf(p.pid)) try { process.kill(child, "SIGKILL"); } catch {}
    p.kill("SIGKILL");
  }
  srv.kill("SIGINT");
};
process.on("exit", stopAll);
for (let i = 0; i < 80; i++) { try { if ((await fetch(B + "/")).ok) break; } catch {} await sleep(400); }
const login = async (email, name) => {
  await req("/api/auth/sign-up/email", { body: { email, password: "e2e-strong-password-123", name } });
  const l = await req("/api/auth/sign-in/email", { body: { email, password: "e2e-strong-password-123" } });
  const cookie = l.res.headers.getSetCookie().map((c) => c.split(";")[0]).join("; ");
  return { cookie, user: (await req("/api/v1/me", { cookie })).d.user };
};
const admin = await login("admin@tengen.local", "Admin"), bob = await login("bob@tengen.local", "Bob");
await req("/api/v1/admin/users/" + bob.user.id + "/approve", { cookie: admin.cookie, body: { approval_status: "approved" } });
const keyOf = async (u) => (await req("/api/v1/account/keys", { cookie: u.cookie, body: { name: "k" } })).d.key;
const ak = await keyOf(admin), bk = await keyOf(bob);
let run;
if (!process.env.IMPORT_DIR) run = (await req("/api/v1/admin/runs", { cookie: admin.cookie, body: { title: "e2e", game: "othello8", arm: "mini", target_rounds: 0, samples_per_round: 8192, reuse: 4, milestone_interval: 4, max_model_lag_rounds: 4,
  config_overrides: { n_parallel_sp: 64, n_evals_full: 8, compile_eval: "off", eval_mcts_evals: 8, eval_pairs: 2 } } })).d.run;
if (run) log("run", run.id, DIR);
const sql = (statement) => JSON.parse(execFileSync(join(HUB, "node_modules/.bin/wrangler"),
  ["d1", "execute", "tengen-hub", "--local", "--persist-to", DIR, "--json", "--command", statement],
  {encoding:"utf8"}))[0].results;
const checkShards = async (id) => {
  const published = (await req("/api/v1/runs/"+id+"?"+Math.random())).d.recent_shards;
  ok(published.length > 0 && published.every(s => s.reason_code === null || s.reason_code === "stale"),
     "recent shards have no rule, numeric or file rejection ("+published.length+")");
  const rows = sql("SELECT count(*) AS n, status, reason_code, quarantine_reason FROM selfplay_shards WHERE run_id='" + id + "' GROUP BY status, reason_code, quarantine_reason");
  log("all shard verdicts", rows);
  ok(rows.some((r) => r.status === "consumed"), "learner consumed complete shards");
  ok(rows.every((r) => r.reason_code === null || (r.reason_code === "stale" && r.quarantine_reason === "权重已回退")), "only rollback may make shards stale");
  ok(sql("SELECT COUNT(*) AS n FROM selfplay_shards WHERE run_id='" + id + "' AND (games_count < 1 OR json_array_length(model_rounds) != 1 OR json_extract(model_rounds,'$[0]') != model_round)")[0].n === 0,
     "each shard contains finished games from its one leased round");
};
const start = (name, key, extra = []) => {
  const env = { ...process.env, TENGEN_HUB_URL: B, HOME: process.env.HOME, TENGEN_CACHE_DIR: DIR + "/cache-" + name };
  const clientDir = join(DIR, "clients", name);
  mkdirSync(clientDir, {recursive:true});
  const cfg = join(clientDir, "worker.json");
  if (!existsSync(cfg)) execFileSync(BIN, ["--config", cfg, "login", "--hub", B, "--token", key, "--name", name], { env, stdio: "pipe" });
  const p = spawn(BIN, ["--config", cfg, "join", "--driver", "pytorch", "--python", PY, "--engine-dir", EC, "--device", "cpu", "--run", run.id, ...extra], { env, stdio: ["ignore", "pipe", "pipe"] });
  const f = createWriteStream(DIR + "/" + name + ".log", { flags: "a" }); p.stdout.pipe(f); p.stderr.pipe(f);
  p.on("exit", (c, s) => log("client exited", name, c, s)); procs.push(p); return p;
};
const detail = async () => (await req("/api/v1/admin/state", { cookie: admin.cookie })).d;
const runRow = async () => (await detail()).runs.find((r) => r.id === run.id);
const until = async (what, f, sec = 180, interval = 1500) => { const e = Date.now() + sec * 1000; while (Date.now() < e) { const v = await f(); if (v) { log("reached:", what); return v; } await sleep(interval); } log("FAIL timeout:", what); process.exitCode = 1; for (const n of ["alice", "bob"]) try { console.log("--", n, "\n" + readFileSync(DIR + "/" + n + ".log", "utf8").split("\n").slice(-12).join("\n")); } catch {} throw new Error("timeout " + what); };
async function exportTelemetry(firstRound) {
  const exported = (await req("/api/v1/admin/runs/"+run.id+"/telemetry?from="+firstRound+"&to="+(firstRound+9)+"&format=json",{cookie:admin.cookie})).d;
  ok(exported.rounds.length===10,"ten rounds exported");
  writeFileSync(join(DIR,"telemetry.json"),JSON.stringify(exported,null,2));
  const first=exported.rounds[0].learner.timings;
  ok(first.load_model>0 && first.self_check>0,"first learning session measured model setup and verifier self-check");
  for (const row of exported.rounds) {
    const t=row.learner.timings;
    const v=Object.values(t.verify).reduce((a,b)=>a+(b??0),0);
    const transfer=["download","decompress","compress","upload_grant","upload"].reduce((a,k)=>a+(t[k]??0),0);
    const stages=["load_model","compile","run","train","self_check","publish"].reduce((a,k)=>a+(t[k]??0),0)+v+transfer+t.other;
    ok(Math.abs(stages-t.total)<=0.05*t.total,"timings balance for round "+row.round);
    log("telemetry_round",JSON.stringify({round:row.round,total:t.total,verify:row.phases.verify,train:row.phases.train,transfer:row.phases.transfer,other:row.phases.other,
        before:row.phases.wait,actor_nodes:row.actors.length,bytes:Buffer.byteLength(JSON.stringify({learner:row.learner,actors:row.actors}))}));
  }
  const csv=await req("/api/v1/admin/runs/"+run.id+"/telemetry?from="+firstRound+"&to="+(firstRound+9)+"&format=csv",{cookie:admin.cookie});
  ok(csv.s===200 && csv.d.split("\n").length===12,"CSV export has ten rows");
  writeFileSync(join(DIR,"telemetry.csv"),csv.d);
  const tasks=(await req("/api/v1/admin/telemetry/tasks?run="+run.id+"&kind=self_play_batch",{cookie:admin.cookie})).d.tasks;
  ok(tasks.some(t=>t.status==="completed" && t.timings?.run>0 && t.versions?.engine_commit),"actor task timings and versions exported");
}
if (process.env.IMPORT_DIR) {
  const sourceDir=process.env.IMPORT_DIR;
  const history=JSON.parse(readFileSync(join(sourceDir,"import-spec.json"),"utf8"));
  const overrides=JSON.parse(readFileSync(join(sourceDir,"overrides.json"),"utf8"));
  const created=await req("/api/v1/admin/runs",{cookie:admin.cookie,body:{title:"migration",game:"othello8",arm:"mini",
    seed:17,samples_per_round:1024,reuse:4,target_rounds:history.round+10,max_model_lag_rounds:32,
    milestone_interval:8,config_overrides:overrides,import:history}});
  if(created.s!==200 && created.s!==201) throw Error("create migration: "+JSON.stringify(created.d));
  run=created.d.run;
  ok(run.status==="paused" && run.current_round===history.round,"historical run starts paused");
  const cfg=join(DIR,"importer","worker.json");
  mkdirSync(join(DIR,"importer"));
  execFileSync(BIN,["--config",cfg,"login","--hub",B,"--token",ak,"--name","importer"],{stdio:"pipe"});
  const args=["--config",cfg,"--python",PY,"import","--engine-dir",EC,"--run",run.id,"--resume",join(sourceDir,"othello8_mini_cont_s17_resume.pt")];
  let refused=false;
  try {execFileSync(BIN,[...args,"--meta",join(sourceDir,"wrong_meta.json")],{stdio:"pipe"});} catch(e) {
    refused=e.status!==0 && String(e.stderr).includes("train_steps");
  }
  ok(refused,"import refuses incompatible training steps before upload");
  ok(sql("SELECT COUNT(*) AS n FROM uploads WHERE run_id='"+run.id+"'")[0].n===0,"rejected import registered no objects");
  execFileSync(BIN,args,{stdio:"pipe"});
  let row=await runRow();
  ok(row.status==="paused" && row.latest_resume_round===history.round && row.sample_credit===0 && !row.session_id,"both artifacts published while paused");
  ok(row.total_evals===history.total_evals && row.total_games===history.total_games && row.total_rows===history.total_rows &&
     row.total_samples_trained===history.samples_trained,"historical totals preserved");
  ok(sql("SELECT COALESCE(SUM(evals_contributed),0) AS n FROM user_profiles")[0].n===0,"historical data awarded no contributions");
  let twice=false;
  try {execFileSync(BIN,args,{stdio:"pipe"});} catch(e) {twice=e.status!==0 && String(e.stderr).includes("409");}
  ok(twice,"second import refused");
  await req("/api/v1/admin/runs/"+run.id,{method:"PATCH",cookie:admin.cookie,body:{status:"active"}});
  const client=start("resumed",ak,["--roles","learner,actor"]);
  await until("ten completed rounds after import", async ()=>(await runRow()).current_round===history.round+10,450);
  client.kill("SIGINT");
  await until("migration client exited", async()=>client.exitCode===0,30,250);
  const metrics=(await req("/api/v1/runs/"+run.id+"?"+Math.random())).d.metrics.filter(m=>m.round>history.round);
  ok(metrics.length===10 && metrics.some(m=>m.samples_trained>0),"ten new metrics with verified training");
  log("imported",history.round,"finished",(await runRow()).current_round,"trained",metrics.reduce((a,m)=>a+m.samples_trained,0));
  await checkShards(run.id);
  await exportTelemetry(history.round+1);
  process.exit();
}
let a = start("alice", ak);
await until("round 2 alone", async () => (await runRow()).current_round >= 2);
let b = start("bob", bk);
await until("round >= 6 and helper credited", async () => {
  const state=await detail();
  return state.runs.find(r=>r.id===run.id).current_round >= 6 &&
    state.users.some(u=>(u.display_name??u.name)==="Bob" && Number(u.evals_contributed)>0);
});
let st = await detail();
const people = Object.fromEntries(st.users.map((u) => [u.display_name ?? u.name, u]));
ok(Number(people.Bob?.evals_contributed) > 0, "Bob credited: evals=" + people.Bob?.evals_contributed + " games=" + people.Bob?.games_contributed);
await until("a milestone rated", async () => { const r = (await req("/api/v1/runs/" + run.id + "?" + Math.random())).d; return r.evals.some((e) => e.status === "completed"); });
// 1. 学习进程被强杀：同一台机器重启后应回退到最近上传的存档并继续
let r = await until("round >= 9 and not an upload round", async () => {
  const row = await runRow();
  return row.current_round >= 9 && row.current_round !== row.latest_resume_round && row;
});
const before = r.current_round, resume = r.latest_resume_round;
const killedChildren = childrenOf(a.pid);
process.kill(a.pid, "SIGKILL");
for (const pid of killedChildren) try { process.kill(pid, "SIGKILL"); } catch {}
log("killed alice at round", before, "latest uploaded", resume);
await sleep(1500); a = start("alice", ak);
r = await until("rollback", async () => { const x = await runRow(); return x.epoch === 1 && x; }, 900);
log("epoch", r.epoch, "round", r.current_round);
await until("passes the killed round again", async () => (await runRow()).current_round > before + 1);
// 2. 执行中暂停：客户端应存活并在恢复后继续
await req("/api/v1/admin/runs/" + run.id, { method: "PATCH", cookie: admin.cookie, body: { status: "paused" } });
const p1 = (await runRow()).current_round; await sleep(12000);
ok(a.exitCode === null && b.exitCode === null, "both clients alive while paused");
await req("/api/v1/admin/runs/" + run.id, { method: "PATCH", cookie: admin.cookie, body: { status: "active" } });
await until("advances after resume", async () => (await runRow()).current_round >= p1 + 2);
// 3. 交任务时租约已作废：隔离再解除 Bob 的节点
st = await detail(); const bn = st.nodes.find((n) => n.node_name === "bob");
await until("bob busy", async () => (await detail()).nodes.find((n) => n.id === bn.id)?.current_role === "actor", 180, 250);
await req("/api/v1/admin/nodes/" + bn.id + "/quarantine", { cookie: admin.cookie, body: { quarantined: true } });
await sleep(8000); log("bob after quarantine: exitCode", b.exitCode);
await req("/api/v1/admin/nodes/" + bn.id + "/quarantine", { cookie: admin.cookie, body: { quarantined: false } });
if (b.exitCode !== null) b = start("bob", bk);
// 4. 数据质量与存储
const pub = (await req("/api/v1/runs/" + run.id + "?" + Math.random())).d;
const verdicts = {}; for (const s of pub.recent_shards) { const k = s.status + "/" + (s.reason_code ?? "-"); verdicts[k] = (verdicts[k] ?? 0) + 1; }
log("recent shards", JSON.stringify(verdicts)); ok(!Object.keys(verdicts).some((k) => /violation|numeric|corrupt/.test(k)), "no honest shard rejected");
st = await detail(); ok(st.nodes.every((n) => !n.verification_reason), "no node stopped; evidence " + st.nodes.map((n) => n.node_name + "=" + Number(n.evidence).toFixed(2)).join(" "));
const store = (await req("/api/v1/admin/storage", { cookie: admin.cookie })).d;
log("storage", store.total_files, "files", store.total_bytes, "bytes", JSON.stringify(store.runs[0].kinds));
const del = store.runs[0].files.filter((f) => f.can_delete).map((f) => f.id), keep = store.runs[0].files.filter((f) => !f.can_delete);
log("deletable", del.length, "protected", keep.length, [...new Set(keep.map((f) => f.protection))].join(","));
if (del.length) { const dry = (await req("/api/v1/admin/storage/cleanup", { cookie: admin.cookie, body: { file_ids: del, dry_run: true } })).d; log("dry", dry.count, dry.bytes);
  const real = (await req("/api/v1/admin/storage/cleanup", { cookie: admin.cookie, body: { file_ids: del, dry_run: false } })).d; ok(real.count === dry.count, "cleanup removed " + real.count + " files, " + real.bytes + " bytes"); }
const p2 = (await runRow()).current_round; await until("keeps training after cleanup", async () => (await runRow()).current_round >= p2 + 2);
// 5. 正常退出
const children = [...killedChildren, ...childrenOf(a.pid), ...childrenOf(b.pid)];
a.kill("SIGINT"); b.kill("SIGINT");
await until("both clients exit cleanly", async () => a.exitCode === 0 && b.exitCode === 0, 30, 250);
ok(noExecutors(children), "no orphan executor after kill, restart and Ctrl+C");
await checkShards(run.id);
await exportTelemetry(1);

r = await runRow(); log("final round", r.current_round, "epoch", r.epoch);
// Keep four independent contributors active on the same open-ended line.
run = (await req("/api/v1/admin/runs", {cookie: admin.cookie, body:{
  title:"four simultaneous actors", game:"othello8", arm:"mini", target_rounds:0,
  samples_per_round:8192, reuse:4, max_model_lag_rounds:4, milestone_interval:4,
  config_overrides:{n_parallel_sp:64, n_evals_full:8, compile_eval:"off", eval_mcts_evals:8, eval_pairs:2}
}})).d.run;
const keys = [];
for (let i=0; i<4; i++) {
  const account = await login("four"+i+"@tengen.local", "Four "+i);
  const approval = await req("/api/v1/admin/users/"+account.user.id+"/approve",{cookie:admin.cookie,body:{approval_status:"approved"}});
  ok(approval.s === 200, "actor "+i+" approved");
  keys.push(await keyOf(account));
}
const bootstrap = start("bootstrap", ak, ["--roles","learner","--once"]);
await until("four-actor line bootstrapped",async()=>bootstrap.exitCode===0);
const four = keys.map((key,i)=>start("four"+i,key,["--roles","actor"]));
await until("first four pending shards", async () => {
  const result = await req("/api/v1/runs/"+run.id+"?"+Math.random());
  return result.d.recent_shards.filter(s=>s.status==="pending").length >= 4;
},90,250);
const learner = start("four-learn",ak,["--roles","learner"]);
await until("four-actor line completes six rounds", async()=>(await runRow()).current_round>=6,300);
const concurrent = sql("SELECT MAX((SELECT COUNT(DISTINCT b.node_id) FROM task_leases b WHERE b.run_id=a.run_id AND b.role='actor' AND b.leased_at<=a.leased_at AND COALESCE(b.completed_at,'9999')>a.leased_at)) AS n FROM task_leases a WHERE a.run_id='"+run.id+"' AND a.role='actor'")[0].n;
ok(concurrent === 4, "observed four overlapping actor leases: "+concurrent);
const credited = sql("SELECT COUNT(DISTINCT node_id) AS n FROM selfplay_shards WHERE run_id='"+run.id+"' AND status='consumed'")[0].n;
ok(credited === 4, "all four actors supplied consumed games: "+credited);
const fourChildren = [...four,learner].flatMap(p=>childrenOf(p.pid));
for (const proc of [...four, learner]) proc.kill("SIGINT");
await until("all five clients exited normally",async()=>[...four,learner].every(p=>p.exitCode===0),40);
ok(noExecutors(fourChildren), "no orphan executor after four-actor test");
await checkShards(run.id);
if (process.env.KEEP) { log("KEEPING server", B, "cookie file"); await sleep(Number(process.env.KEEP) * 1000); }
process.exit();
