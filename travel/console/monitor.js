"use strict";
const $ = (id) => document.getElementById(id);
const statusNames = {
  quoted: "已有报价",
  complete: "全部已订",
  partial: "已订部分",
  declined: "用户已放弃",
  unavailable: "无可行方案",
  issue: "存在异常",
  failed: "失败",
  pending: "待核实",
  confirmed: "已确认",
};
const stepNames = {
  plan: "开始规划",
  search: "查询供应方",
  reuse: "复用候选",
  quoted: "完成组合校验",
  confirm: "用户确认分项",
  booked: "模拟供应方接受",
  failed: "模拟供应方拒单",
  synced: "写入行程日历",
  declined: "用户放弃方案",
  renewed: "刷新报价",
  replay: "重复提交已核对",
  rejected: "预约请求未获通过",
  pending: "供应方超时待核实",
  inquired: "按幂等键查单对账",
  ops_resync: "后台补同步日历",
  callback_rejected: "拒绝非法供应方回调",
  awaiting_clarification: "暂停等待补充信息",
};
const domainNames = { ticket: "门票", meal: "午餐", hotel: "住宿" };
const scenarios = {
  normal: "正常库存",
  sold_am: "上午船票售罄",
  hotel_fail: "酒店首次预约失败",
};
const timeFmt = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
const dateFmt = new Intl.DateTimeFormat("zh-CN", {
  timeZone: "Asia/Shanghai",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hour12: false,
});
const t = (ms) => timeFmt.format(ms);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const pill = (s) =>
  `<span class="pill ${esc(s)}">${esc(statusNames[s] || s)}</span>`;
const empty = (s) => `<div class="empty">${esc(s)}</div>`;
const ms = (v) => (v == null ? "—" : `${v.toFixed(1)} ms`);
let offset = 0,
  controller = null,
  generation = 0,
  shownTrip = "",
  returnTo = "trips",
  timer = null;
const route = () => location.hash.slice(1) || "overview";
async function read(path, signal) {
  const r = await fetch(path, { cache: "no-store", signal });
  if (!r.ok) {
    let data = {};
    try {
      data = await r.json();
    } catch {}
    throw new Error(data.detail || "服务暂不可用");
  }
  return r.json();
}
function renderOverview(o) {
  const m = o.totals;
  const cards = [
    ["行程总数", m.trips, "当前业务库中的全部行程"],
    ["已确认分项", m.confirmed, "门票、午餐与住宿合计"],
    ["待核对行程", m.issue_trips, "拒单或缺少日历记录"],
    ["规划 P95", ms(o.p95), o.runs + " 次有耗时记录的规划"],
  ];
  $("metrics").innerHTML = cards
    .map(
      ([name, val, sub], i) =>
        `<div class="metric ${i === 2 ? "issue" : ""}"><h2>${name}</h2><strong>${val}</strong><small>${sub}</small></div>`,
    )
    .join("");
  const max = Math.max(1, ...o.buckets.flatMap((b) => [b.plans, b.failed]));
  $("chart").innerHTML =
    `<div class="bars" role="img" aria-label="按小时统计报价与供应方拒单">${o.buckets.map((b) => `<div class="pair" title="${dateFmt.format(b.at)} · 报价 ${b.plans} 次 / 拒单 ${b.failed} 次"><i style="height:${(b.plans / max) * 100}%"></i><i style="height:${(b.failed / max) * 100}%"></i></div>`).join("")}</div><div class="axis"><span>${dateFmt.format(o.start)}</span><span>${dateFmt.format(o.now)}</span></div>`;
  const rows = [
    ["已确认订单", m.confirmed],
    ["已生成日历事件", m.calendar],
    ["已确认但缺少日历记录", m.missing],
    ["当前失败分项", m.failed],
  ];
  $("reconcile").innerHTML = rows
    .map(
      ([label, n]) =>
        `<div class="count-row"><span>${label}</span><b>${n}</b></div>`,
    )
    .join("");
  $("providers").innerHTML = o.domains
    .map((d) => {
      const n = d.booked + d.failed;
      return `<tr><td><strong>${esc(d.name)}</strong></td><td>${d.queries}</td><td>${d.reused}</td><td class="mono">${ms(d.p95)}</td><td class="mono">${d.booked} / ${n}</td><td>${n ? ((100 * d.failed) / n).toFixed(1) + "%" : "—"}</td></tr>`;
    })
    .join("");
}
function renderList(data, view) {
  const short = view === "overview";
  $("list-title").textContent = short
    ? "最近行程"
    : view === "issues"
      ? "需要核对的行程"
      : "行程列表";
  $("list-help").textContent =
    view === "issues"
      ? "按当前状态筛选。恢复后的预约仍可在该行程的时间线中查到首次拒单。"
      : "点击行程号可展开执行记录和分项凭证。";
  $("all").hidden = !short;
  $("filters").hidden = short;
  $("status").hidden = view === "issues";
  const rows = short ? data.rows.slice(0, 5) : data.rows;
  $("rows").innerHTML = rows.length
    ? `<div class="overflow"><table><thead><tr><th>行程号</th><th>状态</th><th>方案版本</th><th>确认 / 失败</th><th>最近事件（上海）</th></tr></thead><tbody>${rows.map((r) => `<tr><td><a class="mono" href="#trip/${encodeURIComponent(r.id)}">${esc(r.id)}</a></td><td>${pill(r.status)}</td><td>v${r.version}</td><td>${r.confirmed} / ${r.failed}</td><td class="mono">${r.updated ? dateFmt.format(r.updated) : "尚无事件"}</td></tr>`).join("")}</tbody></table></div>`
    : empty(
        view === "issues" ? "没有符合条件的异常行程。" : "没有符合条件的行程。",
      );
  $("paging").hidden = short || (!data.more && !offset);
  $("prev").disabled = !offset;
  $("next").disabled = !data.more;
  $("page").textContent = `第 ${1 + offset / 20} 页`;
}
function note(e) {
  const d = e.details;
  switch (e.step) {
    case "plan":
      return `${d.day} · ${d.adults} 大 ${d.children} 小 · 预算 ¥${d.budget} · ${d.priority === "walk" ? "少走路" : "省预算"} · ${d.allow_pm ? "接受下午场" : "仅上午场"} · ${scenarios[d.scenario] || ""}`;
    case "search":
    case "reuse":
      return `${e.domain} · ${d.count} 个可用候选`;
    case "quoted":
      return `${d.options} 个可行方案。${d.reasons.join(" ")}`;
    case "confirm":
      return `${d.retry ? "重试" : "提交"} ${d.items.map((i) => domainNames[i]).join("、")} · ${d.plan}`;
    case "booked":
    case "failed":
      return `${d.name} · ${d.reason || d.receipt}`;
    case "synced":
      return `${e.domain} · ${d.receipt}`;
    case "rejected":
      return "请求版本 v" + d.requested_version + " · " + d.reason;
    case "replay":
      return "已核对原分项，未新增订单或日历事件。";
    case "renewed":
      return "延长固定模拟报价有效期，继续预约前需重新确认。";
    case "declined":
      return "授权已撤回。";
    default:
      return "";
  }
}
function renderDetail(data) {
  const old =
    shownTrip === data.id
      ? new Map(
          [...$("detail").querySelectorAll("details")].map((d) => [
            d.dataset.run,
            d.open,
          ]),
        )
      : new Map();
  shownTrip = data.id;
  const orders = data.orders
    .map(
      (o) =>
        `<tr><td>${esc(o.name)}</td><td>${pill(o.status)}</td><td class="mono">${esc(o.receipt || "—")}</td><td>${o.begins ? "已同步" : o.status === "failed" ? "无须同步" : "缺少记录"}</td></tr>`,
    )
    .join("");
  const groups = new Map();
  for (const e of data.events) {
    if (!groups.has(e.run)) groups.set(e.run, []);
    groups.get(e.run).push(e);
  }
  const runs = [...groups]
    .reverse()
    .map(([run, ev], i) => {
      const first = ev[0],
        keepOpen = old.has(run) ? old.get(run) : i === 0;
      return `<details class="run" data-run="${esc(run)}" ${keepOpen ? "open" : ""}><summary>v${first.version} · ${esc(stepNames[first.step])} · ${dateFmt.format(first.at)} · <code>${esc(run)}</code></summary><ol class="timeline">${ev.map((e) => `<li><time>${t(e.at)}</time><div><b class="${e.step === "failed" ? "orange-text" : ""}">${esc(stepNames[e.step] || e.step)}</b><small>${esc(note(e))}</small></div><code>${ms(e.duration) === "—" ? "" : ms(e.duration)}</code></li>`).join("")}</ol></details>`;
    })
    .join("");
  $("detail").innerHTML =
    `<article class="box"><div class="detail-head"><h2>行程 <code>${esc(data.id)}</code></h2><a href="#${returnTo}">← 返回列表</a></div><div class="meta">${pill(data.status)}<span class="tag">v${data.version}</span><span>${esc(data.day)} 出发 · ${data.people} 人 · ¥${data.budget}</span><span>${esc(scenarios[data.scenario])}</span></div></article>
 <article class="box"><div class="box-head"><h2>订单与日历核对</h2></div>${orders ? `<div class="overflow"><table><thead><tr><th>分项</th><th>订单状态</th><th>预约凭证</th><th>日历</th></tr></thead><tbody>${orders}</tbody></table></div>` : empty("这趟行程暂未产生分项订单。")}</article>
 <article class="box"><div class="box-head"><div><h2>执行时间线</h2><p>按操作分组 · 最新操作在上 · 组内按执行顺序排列</p></div></div>${runs || empty("这趟行程尚无采集记录。下次更新或预约时开始记录。")}</article>`;
}
async function refresh({ poll = false } = {}) {
  if (poll && controller) return;
  if (controller) controller.abort();
  const active = new AbortController();
  controller = active;
  const token = ++generation;
  const key = route(),
    detail = key.startsWith("trip/"),
    view = ["trips", "issues"].includes(key) ? key : "overview";
  const page = detail ? "detail" : view;
  $("overview").hidden = page !== "overview";
  $("list").hidden = detail;
  $("detail").hidden = !detail;
  $("heading").textContent = {
    overview: "运行总览",
    trips: "行程追踪",
    issues: "异常核对",
    detail: "行程详情",
  }[page];
  document
    .querySelectorAll("nav a")
    .forEach((a) =>
      a.classList.toggle("active", a.hash === "#" + (detail ? returnTo : view)),
    );
  if (!detail) returnTo = view;
  try {
    if (detail) {
      const id = key.slice(5);
      if (shownTrip !== id) $("detail").textContent = "读取行程中…";
      const data = await read(
        "/api/trips/" + encodeURIComponent(id),
        active.signal,
      );
      if (token !== generation) return;
      renderDetail(data);
    } else {
      const params = new URLSearchParams({
        status:
          view === "issues"
            ? "issue"
            : view === "overview"
              ? "all"
              : $("status").value,
        q: view === "overview" ? "" : $("query").value,
        offset: String(view === "overview" ? 0 : offset),
      });
      const [data, overview] = await Promise.all([
        read("/api/trips?" + params, active.signal),
        view === "overview" ? read("/api/overview", active.signal) : null,
      ]);
      if (token !== generation) return;
      if (overview) renderOverview(overview);
      renderList(data, view);
    }
    $("failure").hidden = true;
    $("stamp").textContent = "最近读取 " + t(Date.now()) + " · 上海时间";
  } catch (e) {
    if (token !== generation || e.name === "AbortError") return;
    $("failure").textContent = e.message;
    $("failure").hidden = false;
    $("stamp").textContent = "本次刷新失败";
  } finally {
    if (token === generation) controller = null;
  }
}
window.addEventListener("hashchange", () => {
  offset = 0;
  refresh();
});
$("refresh").onclick = () => refresh();
$("query").oninput = () => {
  clearTimeout(timer);
  offset = 0;
  timer = setTimeout(refresh, 180);
};
$("status").onchange = () => {
  offset = 0;
  refresh();
};
$("prev").onclick = () => {
  offset = Math.max(0, offset - 20);
  refresh();
};
$("next").onclick = () => {
  offset += 20;
  refresh();
};
$("auto").onchange = () => {
  if ($("auto").checked) refresh();
};
setInterval(() => {
  if ($("auto").checked && !document.hidden) refresh({ poll: true });
}, 5000);
refresh();
