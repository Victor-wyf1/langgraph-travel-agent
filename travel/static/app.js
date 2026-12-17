"use strict";

const $ = (id) => document.getElementById(id);
const paths = {
  compass: '<circle cx="12" cy="12" r="9"/><path d="m16.5 7.5-3 6-6 3 3-6z"/>',
  route:
    '<circle cx="6" cy="6" r="2"/><circle cx="18" cy="18" r="2"/><path d="M9 6h6a4 4 0 0 1 0 8H9a2 2 0 0 0 0 4h6"/>',
  calendar:
    '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="M7 3v4m10-4v4M3 11h18"/>',
  pin: '<path d="M19 10c0 5-7 11-7 11S5 15 5 10a7 7 0 1 1 14 0Z"/><circle cx="12" cy="10" r="2"/>',
  moon: '<path d="M20 15A8.5 8.5 0 0 1 9 4a8.5 8.5 0 1 0 11 11Z"/>',
  sliders:
    '<path d="M3 7h7m4 0h7M3 17h11m4 0h3"/><circle cx="12" cy="7" r="2"/><circle cx="16" cy="17" r="2"/>',
  walk: '<circle cx="14" cy="4" r="1.5"/><path d="m8 12 3-4 3-.5 2 4 4 1m-7-3-2 6 4 3 1 4m-5-7-2 4-4 2"/>',
  price: '<path d="M3 5h9l9 9-7 7-11-11z"/><circle cx="8" cy="9" r="1"/>',
  ticket:
    '<path d="m3 13 10-10 3 3a2 2 0 0 0 3 3l2 2-10 10-2-2a2 2 0 0 0-3-3z"/><path d="m11 8 5 5"/>',
  meal: '<path d="M5 3v5a3 3 0 0 0 6 0V3M8 3v18m11 0V3c-3 2-4 6-4 10h4"/>',
  hotel:
    '<path d="M3 20V6m18 14v-7H3m0 4h18M6 9h3v4m3-5h6a3 3 0 0 1 3 3v2h-9z"/>',
};
function icon(key) {
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${paths[key]}</svg>`;
}
document.querySelectorAll("[data-icon]").forEach((el) => {
  el.innerHTML = icon(el.dataset.icon);
});

const names = { ticket: "游船门票", meal: "午餐桌位", hotel: "酒店住宿" };
const money = (n) => Number(n).toLocaleString("zh-CN");
const price = (a, b) => (a === b ? `¥${money(a)}` : `¥${money(a)}–${money(b)}`);
const shortDate = (iso) =>
  `${Number(iso.slice(5, 7))} 月 ${Number(iso.slice(8, 10))} 日`;
const time = (iso) => iso.slice(11, 16);
let trip = null,
  selected = null,
  busy = false,
  dirty = false;
const plan = () => trip?.plans.find((p) => p.id === selected);
const orderFor = (kind) => trip.orders.find((o) => o.kind === kind);
const expired = () => trip && Date.now() >= trip.expires * 1000;

async function api(url, method = "GET", body) {
  const res = await fetch(url, {
    method,
    cache: "no-store",
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body && JSON.stringify(body),
  });
  if (!res.ok) {
    let detail;
    try {
      detail = (await res.json()).detail;
    } catch {}
    throw new Error(
      Array.isArray(detail)
        ? detail.map((d) => d.msg).join("，")
        : detail || `服务请求失败（${res.status}）`,
    );
  }
  return res.json();
}
function message(msg = "") {
  $("alert").textContent = msg;
  $("alert").hidden = !msg;
  if (msg) $("alert").scrollIntoView({ block: "nearest" });
}
async function action(fn) {
  if (busy) return;
  busy = true;
  message();
  document.body.setAttribute("aria-busy", "true");
  $("generate").disabled = true;
  try {
    await fn();
  } catch (e) {
    message(e.message);
  } finally {
    busy = false;
    $("generate").disabled = false;
    document.body.removeAttribute("aria-busy");
  }
}
function readForm() {
  const ageText = $("ages").value.trim(),
    kids = Number($("kids").value);
  const parts = ageText ? ageText.split(/[,，、\s]+/) : [];
  if (
    kids &&
    (parts.length !== kids ||
      parts.some((a) => !/^\d{1,2}$/.test(a) || Number(a) > 17))
  ) {
    throw new Error(
      `请填写 ${kids} 位儿童各自的周岁年龄（0–17），用逗号分隔。`,
    );
  }
  const adults = Number($("adults").value);
  if (adults + kids > 8) throw new Error("每趟行程最多支持 8 位同行人。");
  return {
    day: $("day").value,
    adults,
    ages: kids ? parts.map(Number) : [],
    budget: Number($("budget").value),
    allow_pm: $("pm").checked,
    priority: $("priority").value,
    scenario: $("scenario").value,
  };
}
function fillForm(r) {
  $("day").value = r.day;
  $("adults").value = r.adults;
  $("kids").value = r.ages.length;
  $("ages").value = r.ages.join(", ");
  $("budget").value = r.budget;
  $("pm").checked = r.allow_pm;
  $("priority").value = r.priority;
  $("scenario").value = r.scenario;
  $("ages-field").hidden = !r.ages.length;
}
function loadTrip(data) {
  trip = data;
  selected = data.chosen || data.plans[0]?.id;
  dirty = false;
  fillForm(data.request);
  render();
}
async function generate() {
  const r = readForm();
  if (!trip || trip.declined || trip.chosen) {
    loadTrip(await api("/api/trips", "POST", r));
  } else {
    loadTrip(
      await api(`/api/trips/${trip.id}`, "PUT", {
        version: trip.version,
        request: r,
      }),
    );
  }
}
function render() {
  const r = trip?.request;
  $("new-trip").hidden = !trip || dirty;
  $("generate").querySelector("span").textContent = trip?.chosen
    ? "用这些条件新建行程"
    : "生成方案";
  $("summary").textContent = r
    ? `${shortDate(r.day)}出发 · ${r.adults} 位成人${r.ages.length ? " · " + r.ages.length + " 位儿童" : ""} · 全团预算 ¥${money(r.budget)}`
    : "填写出行条件，比较游船、午餐和住宿。";
  $("trace").replaceChildren();
  $("options").replaceChildren();
  $("itinerary").replaceChildren();
  if (!trip || trip.declined || !trip.plans.length) {
    const title = !trip
      ? "从出行条件开始"
      : trip.declined
        ? "已放弃本次方案"
        : "当前条件下没有可行组合";
    const msg =
      !trip || trip.declined
        ? "调整出行条件，再生成一份方案。"
        : trip.reasons.join(" ");
    $("options").innerHTML =
      `<div class="empty"><h3>${title}</h3><p>${msg}</p></div>`;
  } else {
    $("options").innerHTML = `<div class="choice-grid">${trip.plans
      .map(
        (p) =>
          `<button class="option ${p.id === selected ? "selected" : ""}" aria-pressed="${p.id === selected}" data-plan="${p.id}" ${trip.chosen && p.id !== trip.chosen ? "disabled" : ""}>
        <span class="card-top"><span class="card-name">${icon(p.title === "省预算" ? "price" : "walk")}${p.title}方案</span><span class="radio"></span></span>
        <span class="card-price">${price(p.low, p.high)} <small>/ 全团</small></span>
        <span class="walk">${icon("walk")}步行 ${p.walk} 分钟 · ${String(Math.floor(p.entry / 60)).padStart(2, "0")}:${String(p.entry % 60).padStart(2, "0")} 游船</span>
      </button>`,
      )
      .join("")}</div>`;
    $("options")
      .querySelectorAll("[data-plan]")
      .forEach(
        (btn) =>
          (btn.onclick = () => {
            selected = btn.dataset.plan;
            render();
          }),
      );
    showItinerary();
  }
  if (trip && !trip.declined) {
    const trace = trip.trace.map(
      (t) =>
        `<li>${t.node} · ${t.count} 个可用候选 · ${t.reused ? "复用上版候选" : `Agent 工具调用 ${t.tool_calls?.length ?? 1} 次 (${((t.finished - t.started) / 1e6).toFixed(1)} ms)`}</li>`,
    );
    $("trace").innerHTML =
      `<details class="trace"><summary>查看规划过程 · ${trip.trace.filter((t) => !t.reused).length} 路查询 / ${trip.trace.filter((t) => t.reused).length} 路复用</summary><p class="muted">行程号 <code>${trip.id}</code> · 方案 v${trip.version}</p><ul>${trace.join("")}${trip.reasons.map((s) => `<li>${s}</li>`).join("")}</ul></details>`;
  }
}
function showItinerary() {
  const p = plan(),
    hotel = p.items.find((i) => i.kind === "hotel");
  const complete =
    trip.orders.filter((o) => o.status === "confirmed").length >= p.items.length;
  const notice = dirty
    ? "出行条件已修改，请先生成新方案。"
    : !complete && expired()
      ? "这份报价已过期，刷新后可继续预约。"
      : "";
  $("itinerary").innerHTML =
    `${notice ? `<p class="notice">${notice}</p>` : ""}<article class="sheet panel">
    <div class="sheet-head"><h3>行程明细</h3>${!trip.chosen ? '<button id="decline" class="text">放弃本次方案</button>' : ""}</div>
    <div class="day-label">${icon("calendar")}第一天 · ${shortDate(trip.request.day)}</div>
    ${p.items
      .map(
        (
          i,
          idx,
        ) => `<div class="stop"><span class="time">${time(i.begins)}</span><span class="tile ${i.kind}">${icon(paths[i.kind] ? i.kind : "pin")}</span>
      <div><h4>${i.name}</h4><p>${i.detail}</p></div><span class="amount">${price(i.low, i.high)}</span></div>
      ${idx < p.walks.length ? `<div class="transfer">${p.transfer_mode === "drive" ? "驾车" : "步行"} ${p.walks[idx]} 分钟</div>` : ""}`,
      )
      .join("")}
    ${hotel ? `<div class="day-label day-two">${icon("calendar")}第二天 · ${shortDate(hotel.ends)}</div><p class="checkout">${time(hotel.ends)} 前从${hotel.place}退房</p>` : ""}
    ${trip.orders.length ? `<div class="receipts">${trip.orders.map((o) => `<div class="receipt ${o.status === "failed" ? "failed" : ""}"><b>${names[o.kind] || o.kind}</b><span>${o.status === "confirmed" ? "已确认 · " + o.receipt : o.status === "pending" ? "待核实 · 可再次确认按幂等键对账" : "模拟供应方首次拒单，可单独重试"}</span></div>`).join("")}</div>` : ""}
    <div class="sheet-actions"><div><strong>${complete ? "所选预约分项均已确认" : `全案预付 ¥${money(p.due)}`}</strong><small>${complete ? "凭证已同步至预约日历" : "含餐厅订金，到店抵扣餐费"}</small></div>
    <button class="primary" id="review" ${dirty ? "disabled" : ""}>${complete ? "查看预约日历" : expired() ? "刷新报价" : trip.chosen ? "预约剩余分项" : "选择预约分项"} →</button></div></article>`;
  if ($("decline"))
    $("decline").onclick = () =>
      action(async () =>
        loadTrip(
          await api(`/api/trips/${trip.id}/decline`, "POST", {
            version: trip.version,
          }),
        ),
      );
  $("review").onclick = () => {
    if (complete) return navigate("calendar");
    if (expired())
      return action(async () =>
        trip.chosen
          ? loadTrip(
              await api(`/api/trips/${trip.id}/renew`, "POST", {
                version: trip.version,
              }),
            )
          : await generate(),
      );
    openConfirm();
  };
}
function openConfirm() {
  const p = plan(),
    r = trip.request;
  $("confirm-info").textContent =
    `${shortDate(r.day)} · ${r.adults + r.ages.length} 人 · 第 ${trip.version} 版报价，有效至 ${new Date(trip.expires * 1000).toLocaleTimeString("zh-CN", { timeZone: "Asia/Shanghai", hour: "2-digit", minute: "2-digit" })}（上海时间）。`;
  $("confirm-items").innerHTML = p.items
    .map((i) => {
      const o = orderFor(i.kind),
        done = o?.status === "confirmed";
      return `<label class="confirm-item"><input type="checkbox" value="${i.kind}" ${done ? "disabled" : "checked"}>
      <span><strong>${i.name}</strong><small>${shortDate(i.begins)} ${time(i.begins)} · ${price(i.low, i.high)} · 预付 ¥${money(i.due)}</small>
      <small>${i.detail}</small><small>${i.terms}</small><em>${done ? "已确认 · " + o.receipt : o?.status === "failed" ? "重新提交此分项" : ""}</em></span></label>`;
    })
    .join("");
  const update = () => {
    const items = checkedItems();
    const due = p.items
      .filter((i) => items.includes(i.kind))
      .reduce((n, i) => n + i.due, 0);
    $("confirm-total").textContent = `本次模拟预付 ¥${money(due)}`;
    $("commit").disabled = !items.length;
  };
  $("confirm-items").onchange = update;
  update();
  $("confirmation").showModal();
}
function checkedItems() {
  return [...$("confirm-items").querySelectorAll("input:checked:enabled")].map(
    (el) => el.value,
  );
}
$("commit").onclick = () =>
  action(async () => {
    const items = checkedItems(),
      retry = items.some((kind) => orderFor(kind)?.status === "failed");
    $("confirmation").close();
    loadTrip(
      await api(`/api/trips/${trip.id}/confirm`, "POST", {
        version: trip.version,
        plan_id: selected,
        items,
        confirmed: true,
        retry_failed: retry,
      }),
    );
  });
for (const id of ["close-dialog", "cancel-dialog"])
  $(id).onclick = () => $("confirmation").close();
$("parse").onclick = () =>
  action(async () => {
    const text = $("description").value.trim();
    if (!text) throw new Error("请先输入一句出行描述。");
    const result = await api("/api/intake", "POST", { text });
    if (result.intent !== "requirements") {
      $("parsed").textContent = result.message;
      return;
    }
    const fields = result.fields;
    const labels = {
      day: "出发日",
      adults: "成人",
      kids: "儿童",
      ages: "周岁",
      budget: "预算",
      allow_pm: "游船时段",
      priority: "偏好",
    };
    const matched = Object.keys(fields);
    for (const [key, value] of Object.entries(fields)) {
      if (key === "allow_pm") $("pm").checked = value;
      else $(key).value = Array.isArray(value) ? value.join(", ") : value;
    }
    if ("kids" in fields && !("ages" in fields)) $("ages").value = "";
    $("ages-field").hidden = Number($("kids").value) === 0;
    $("parsed").textContent =
      "已识别" + matched.map((k) => labels[k]).join("、") + "，请核对表单。";
    if (fields.kids && !fields.ages)
      $("parsed").textContent += "请补充各位儿童的周岁。";
    dirty = true;
    render();
  });
$("conditions").oninput = (e) => {
  if (e.target.id === "description") return;
  $("ages-field").hidden = Number($("kids").value) === 0;
  if (trip && !dirty) {
    dirty = true;
    render();
  }
};
$("conditions").onsubmit = (e) => {
  e.preventDefault();
  action(generate);
};
$("new-trip").onclick = () => action(async () => {
  const { last_booked_priority: preference } = await api("/api/session");
  trip = null;
  selected = null;
  dirty = false;
  message();
  render();
  toggleConditions(true);
  if (preference) {
    $("priority").value = preference;
    $("parsed").textContent = "";
    message("已沿用此会话上次成功预约的出行偏好：" +
      $("priority").selectedOptions[0].text + "。可在出行条件中修改。");
  }
  $("day").focus();
});
async function showCalendar() {
  const events = await api("/api/calendar");
  if (!events.length) {
    $("events").innerHTML =
      '<div class="empty"><h3>还没有已确认的预约</h3><p>在行程明细中选择预约分项，确认后即可在这里查看时间和凭证。</p></div>';
    return;
  }
  const days = new Map();
  for (const e of events) {
    const day = e.begins.slice(0, 10);
    if (!days.has(day)) days.set(day, []);
    days.get(day).push(e);
  }
  $("events").innerHTML = [...days]
    .map(
      ([
        day,
        rows,
      ]) => `<article class="panel sheet calendar-day"><h3>${day}</h3>
    ${rows
      .map(
        (
          e,
        ) => `<div class="event"><span class="tile ${e.kind}">${icon(e.kind)}</span><div><strong>${e.title}</strong>
    <p>${time(e.begins)} – ${e.ends.slice(0, 10) !== day ? shortDate(e.ends) + " " : ""}${time(e.ends)} · ${e.place}</p>
    <p>已确认 · ${e.receipt}</p></div><button class="amount text" data-open="${e.trip}">查看行程 →</button></div>`,
      )
      .join("")}</article>`,
    )
    .join("");
  $("events")
    .querySelectorAll("[data-open]")
    .forEach(
      (b) =>
        (b.onclick = () =>
          action(async () => {
            loadTrip(await api(`/api/trips/${b.dataset.open}`));
            location.hash = "plan";
          })),
    );
}
async function setView() {
  const cal = location.hash === "#calendar";
  $("calendar-view").hidden = !cal;
  $("planner-view").hidden = cal;
  $("tab-plan").classList.toggle("active", !cal);
  $("tab-calendar").classList.toggle("active", cal);
  if (cal) {
    try {
      await showCalendar();
    } catch (e) {
      message(e.message);
    }
  }
}
function navigate(view) {
  if (location.hash === "#" + view) setView();
  else location.hash = view;
}
$("tab-plan").onclick = $("back").onclick = () => navigate("plan");
$("tab-calendar").onclick = () => navigate("calendar");
window.addEventListener("hashchange", setView);
const media = window.matchMedia("(max-width:700px)"),
  aside = document.querySelector(".conditions"),
  asideHead = aside.querySelector("h2");
function toggleConditions(open) {
  aside.classList.toggle("expanded", open);
  if (media.matches) asideHead.setAttribute("aria-expanded", String(open));
}
function mobileControl() {
  if (media.matches) {
    asideHead.tabIndex = 0;
    asideHead.setAttribute("role", "button");
    toggleConditions(aside.classList.contains("expanded"));
  } else {
    asideHead.removeAttribute("tabindex");
    asideHead.removeAttribute("role");
    asideHead.removeAttribute("aria-expanded");
  }
}
asideHead.onclick = () => {
  if (media.matches) toggleConditions(!aside.classList.contains("expanded"));
};
asideHead.onkeydown = (e) => {
  if (media.matches && ["Enter", " "].includes(e.key)) {
    e.preventDefault();
    asideHead.click();
  }
};
media.addEventListener("change", mobileControl);
mobileControl();
action(async () => {
  const s = await api("/api/session");
  $("day").min = s.min_day;
  $("day").max = s.max_day;
  $("day").value = s.default_day;
  if (s.trip) loadTrip(s.trip);
  else await generate(); // Initial search creates a quote, zero supplier orders.
  await setView();
});
