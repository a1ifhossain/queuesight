const $ = (id) => document.getElementById(id);
let zones = [];
let drawing = null; // { kind, points }

const clock = (seconds) => {
  const s = Math.round(seconds);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};
const TELL = {
  served: (e) => `Reached a counter after ${clock(e.seconds)}`,
  left: (e) => `Left ${e.zone} after ${clock(e.seconds)}`,
  finished: (e) => `${e.zone} finished in ${clock(e.seconds)}`,
  queue_long: (e) => `${e.zone} is too long`,
  queue_ok: (e) => `${e.zone} is back to normal`,
};

async function call(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail ?? "Request failed");
  return response.json();
}

async function refresh() {
  try {
    const [state, events] = await Promise.all([call("api/state"), call("api/events")]);
    for (const name of ["in_queue", "served", "left_without_service"]) $(name).textContent = state[name];
    for (const name of ["longest_wait", "average_wait", "average_service"]) $(name).textContent = clock(state[name]);
    $("status").textContent = state.error || `Live, ${state.pictures_per_second} pictures per second`;
    $("expected").textContent = state.expected_wait
      ? `A customer who joins now can expect to wait about ${clock(state.expected_wait)}.`
      : "";
    $("alert").hidden = state.alerts.length === 0;
    $("alert").textContent = `${state.alerts.join(", ")}: the queue is long. Open another counter.`;
    $("events").replaceChildren(
      ...events.map((e) => {
        const item = document.createElement("li");
        const when = document.createElement("time");
        when.textContent = new Date(e.at * 1000).toLocaleTimeString();
        item.append(TELL[e.kind]?.(e) ?? e.kind, when);
        return item;
      }),
    );
  } catch {
    $("status").textContent = "The server does not answer. Trying again…";
  }
  setTimeout(refresh, 1000);
}

function showZones() {
  $("zones").replaceChildren(
    ...zones.map((zone) => {
      const item = document.createElement("li");
      item.className = zone.kind;
      const remove = document.createElement("button");
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${zone.name}`);
      remove.onclick = () => save(zones.filter((z) => z !== zone));
      item.append(zone.name, remove);
      return item;
    }),
  );
}

async function save(next) {
  try {
    zones = await call("api/zones", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(next),
    });
    $("hint").textContent = "";
  } catch (error) {
    $("hint").textContent = String(error.message);
  }
  showZones();
}

function draw(kind) {
  drawing = kind && { kind, points: [] };
  document.querySelector(".picture").classList.toggle("drawing", Boolean(drawing));
  $("finish").hidden = $("cancel").hidden = !drawing;
  $("hint").textContent = drawing ? "Click the corners on the floor, then Finish shape." : "";
  $("overlay").replaceChildren();
}

$("overlay").onclick = (event) => {
  if (!drawing) return;
  const area = $("overlay").getBoundingClientRect();
  drawing.points.push([(event.clientX - area.left) / area.width, (event.clientY - area.top) / area.height]);
  const shape = document.createElementNS("http://www.w3.org/2000/svg", drawing.points.length > 2 ? "polygon" : "polyline");
  shape.setAttribute("points", drawing.points.map((p) => p.join(",")).join(" "));
  $("overlay").replaceChildren(shape);
};
$("add-queue").onclick = () => draw("queue");
$("add-counter").onclick = () => draw("counter");
$("cancel").onclick = () => draw(null);
$("finish").onclick = async () => {
  if (drawing.points.length < 3) {
    $("hint").textContent = "A zone needs at least three corners.";
    return;
  }
  const base = drawing.kind === "queue" ? "Queue" : "Counter";
  let number = 1;
  while (zones.some((z) => z.name === `${base} ${number}`)) number += 1;
  const zone = { ...drawing, name: `${base} ${number}` };
  draw(null);
  await save([...zones, zone]);
};

const video = $("video");
video.onerror = () => setTimeout(() => (video.src = `api/video?${Date.now()}`), 2000);
video.src = "api/video";
call("api/zones").then((saved) => {
  zones = saved;
  showZones();
});
refresh();
