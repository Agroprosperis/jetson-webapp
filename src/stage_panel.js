(() => {
  const panel = document.getElementById("stagePanel");
  if (!panel) return;

  const canMove = panel.dataset.canMove === "true";
  const noteEl = document.getElementById("stageNote");
  const posEl = document.getElementById("stagePos");
  const stateEl = document.getElementById("stageState");
  const voltEl = document.getElementById("stageVolt");
  const speedEl = document.getElementById("stageSpeed");
  const stepEl = document.getElementById("stageStep");
  const pointsEl = document.getElementById("stagePoints");
  const routesEl = document.getElementById("stageRoutes");
  const nameEl = document.getElementById("stageRouteName");
  const canvas = document.getElementById("stageMap");
  const box = ["minX", "maxX", "minY", "maxY"].reduce((acc, key) => {
    acc[key] = document.getElementById("stage" + key[0].toUpperCase() + key.slice(1));
    return acc;
  }, {});
  const axisInputs = {
    swap_xy: document.getElementById("stageSwapXY"),
    invert_x: document.getElementById("stageInvX"),
    invert_y: document.getElementById("stageInvY"),
  };
  const jogKeys = {
    ArrowUp: ["y", 1],
    ArrowDown: ["y", -1],
    ArrowLeft: ["x", -1],
    ArrowRight: ["x", 1],
  };
  let press = null;

  let state = null;
  let applying = false;

  function setNote(text, isError) {
    noteEl.textContent = text || "";
    noteEl.style.color = isError ? "#fca5a5" : "#bbb";
  }

  function markMoving() {
    stateEl.textContent = "Їде";
    stateEl.style.color = "#fcd34d";
  }

  async function send(path, options) {
    const response = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      setNote(body.error || "Помилка столу", true);
      return null;
    }
    apply(body);
    return body;
  }

  function apply(next) {
    applying = true;
    state = next;
    const pos = next.position_mm || { x: 0, y: 0 };
    posEl.textContent = pos.x.toFixed(3) + ", " + pos.y.toFixed(3);
    const parts = [next.busy ? "Їде" : "Стоїть"];
    let fault = false;
    if (next.axes) {
      ["x", "y"].forEach((axis) => {
        const info = next.axes[axis];
        if (info && info.fault) {
          fault = true;
          parts.push("аварія " + axis.toUpperCase() + " (0x" + info.status_word.toString(16).padStart(4, "0") + ")");
        }
      });
    } else if (!next.simulated) {
      parts.push("стан осей невідомий");
    }
    parts.push(next.zero_set ? "нуль поставлено" : "нуль не поставлено");
    stateEl.textContent = parts.join(" · ");
    stateEl.style.color = fault ? "#fca5a5" : next.busy ? "#fcd34d" : "#bbb";
    const axesConfig = next.axes_config || {};
    Object.entries(axisInputs).forEach(([name, input]) => {
      if (input && document.activeElement !== input) input.checked = Boolean(axesConfig[name]);
    });
    if (next.voltage_v) {
      voltEl.textContent = "Живлення X " + next.voltage_v.x.toFixed(1) + " В, Y " + next.voltage_v.y.toFixed(1) + " В";
    } else if (next.simulated) {
      voltEl.textContent = "Стіл не підключений до цього комп'ютера";
    } else {
      voltEl.textContent = "Немає відповіді від столу";
    }
    if (document.activeElement !== speedEl) speedEl.value = next.speed_mm_s;
    if (document.activeElement !== stepEl) stepEl.value = String(next.step_mm);
    const workspace = next.workspace_mm || {};
    if (document.activeElement !== box.minX) box.minX.value = workspace.min_x;
    if (document.activeElement !== box.maxX) box.maxX.value = workspace.max_x;
    if (document.activeElement !== box.minY) box.minY.value = workspace.min_y;
    if (document.activeElement !== box.maxY) box.maxY.value = workspace.max_y;
    Object.values(box).forEach((input) => { input.disabled = !canMove || Boolean(next.limits_found); });
    document.getElementById("stageLimitsHint").textContent = next.limits_found
      ? "Межі знайдено кінцевиками: вікно — весь хід мінус 1 мм з кожного боку."
      : "Межі ще не знайдено: вікно рахується від нуля і задається вручну.";
    const points = next.points || [];
    const countEl = document.getElementById("stagePointCount");
    if (countEl) countEl.textContent = points.length ? "(" + points.length + ")" : "";
    pointsEl.textContent = points.map((point, index) => (
      (index + 1) + ".  " + point.x.toFixed(2) + ",  " + point.y.toFixed(2)
    )).join("\n") || "Точок ще немає";
    const selected = routesEl.value;
    routesEl.innerHTML = "";
    (next.routes || []).forEach((route) => {
      const option = document.createElement("option");
      option.value = route.id;
      option.textContent = route.name + " (" + route.points.length + ")";
      routesEl.appendChild(option);
    });
    if (selected) routesEl.value = selected;
    if (!noteEl.dataset.sticky) setNote(next.note || (next.motion_enabled ? "" : "Рух столу вимкнений на цьому комп'ютері"), !next.motion_enabled && !next.simulated);
    draw();
    applying = false;
  }

  function draw() {
    if (!state || !canvas) return;
    const ctx = canvas.getContext("2d");
    const width = canvas.width;
    const height = canvas.height;
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = "#161616";
    ctx.fillRect(0, 0, width, height);
    const points = (state.points || []).slice();
    const pos = state.position_mm || { x: 0, y: 0 };
    const workspace = state.workspace_mm;
    const corners = workspace ? [
      { x: workspace.min_x, y: workspace.min_y },
      { x: workspace.max_x, y: workspace.max_y },
    ] : [];
    const samples = points.concat([pos, { x: 0, y: 0 }], corners);
    let minX = Math.min(...samples.map((point) => point.x));
    let maxX = Math.max(...samples.map((point) => point.x));
    let minY = Math.min(...samples.map((point) => point.y));
    let maxY = Math.max(...samples.map((point) => point.y));
    const pad = 0.4;
    minX -= pad;
    minY -= pad;
    maxX += pad;
    maxY += pad;
    if (maxX - minX < 1) maxX = minX + 1;
    if (maxY - minY < 1) maxY = minY + 1;
    const scale = Math.min((width - 16) / (maxX - minX), (height - 16) / (maxY - minY));
    const mapX = (x) => 8 + (x - minX) * scale;
    const mapY = (y) => height - 8 - (y - minY) * scale;
    if (workspace) {
      ctx.strokeStyle = "#555";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(
        mapX(workspace.min_x),
        mapY(workspace.max_y),
        (workspace.max_x - workspace.min_x) * scale,
        (workspace.max_y - workspace.min_y) * scale,
      );
      ctx.setLineDash([]);
    }
    if (state.zero_set) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(mapX(0) - 6, mapY(0));
      ctx.lineTo(mapX(0) + 6, mapY(0));
      ctx.moveTo(mapX(0), mapY(0) - 6);
      ctx.lineTo(mapX(0), mapY(0) + 6);
      ctx.stroke();
    }
    ctx.strokeStyle = "#3b82f6";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    points.forEach((point, index) => {
      const x = mapX(point.x);
      const y = mapY(point.y);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    points.forEach((point) => {
      ctx.fillStyle = "#93c5fd";
      ctx.beginPath();
      ctx.arc(mapX(point.x), mapY(point.y), 3, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.fillStyle = "#f8fafc";
    ctx.beginPath();
    ctx.arc(mapX(pos.x), mapY(pos.y), 5, 0, Math.PI * 2);
    ctx.fill();
  }

  async function refresh() {
    if (noteEl.dataset.sticky) return;
    const response = await fetch("/api/stage");
    if (!response.ok) return;
    apply(await response.json());
  }

  panel.addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-stage]");
    if (!button || !canMove) return;
    const action = button.dataset.stage;
    if (action === "jog") return;
    noteEl.dataset.sticky = "1";
    if (action === "goto" || action === "run") markMoving();
    try {
    if (action === "goto") {
      const x = document.getElementById("stageGoX").value;
      const y = document.getElementById("stageGoY").value;
      if (x === "" || y === "") {
        setNote("Вкажіть X і Y", true);
        return;
      }
      await send("/api/stage/goto", { method: "POST", body: JSON.stringify({ x: Number(x), y: Number(y) }) });
    } else if (action === "limits") {
      if (!window.confirm("Стіл проїде до обох кінцевиків по кожній осі, це до 2 хвилин. Нічого не має заважати ходу. Продовжити?")) return;
      markMoving();
      await send("/api/stage/limits", { method: "POST", body: "{}" });
    } else if (action === "stop") {
      await send("/api/stage/stop", { method: "POST", body: "{}" });
    } else if (action === "zero") {
      await send("/api/stage/zero", { method: "POST", body: "{}" });
    } else if (action === "add") {
      await send("/api/stage/points", { method: "POST", body: "{}" });
    } else if (action === "pop") {
      await send("/api/stage/points/last", { method: "DELETE" });
    } else if (action === "clear") {
      await send("/api/stage/points", { method: "PUT", body: JSON.stringify({ points: [] }) });
    } else if (action === "save") {
      await send("/api/stage/routes", { method: "POST", body: JSON.stringify({ name: nameEl.value }) });
    } else if (action === "load") {
      if (!routesEl.value) return;
      await send("/api/stage/routes/" + routesEl.value + "/load", { method: "POST", body: "{}" });
    } else if (action === "delete") {
      if (!routesEl.value) return;
      await send("/api/stage/routes/" + routesEl.value, { method: "DELETE" });
    } else if (action === "run") {
      await send("/api/stage/run", { method: "POST", body: JSON.stringify({ speed_mm_s: Number(speedEl.value) }) });
    } else if (action === "goryaev") {
      const step = Number(document.getElementById("stageGridStep").value);
      const second = document.getElementById("stageSecondGrid").checked;
      const body = { step_mm: step, width_mm: 3, height_mm: 3 };
      if (second) body.second_offset = { x: Number(document.getElementById("stageOffX").value), y: Number(document.getElementById("stageOffY").value) };
      await send("/api/stage/goryaev", { method: "POST", body: JSON.stringify(body) });
    }
    } catch (error) {
      setNote(error.message || "Не вдалося заповнити сітку", true);
    } finally {
      delete noteEl.dataset.sticky;
    }
  });

  async function saveSettings() {
    const body = { speed_mm_s: Number(speedEl.value), step_mm: Number(stepEl.value) };
    if (!state || !state.limits_found) {
      body.workspace_mm = {
        min_x: Number(box.minX.value),
        max_x: Number(box.maxX.value),
        min_y: Number(box.minY.value),
        max_y: Number(box.maxY.value),
      };
    }
    await send("/api/stage/settings", { method: "PUT", body: JSON.stringify(body) });
  }

  [speedEl, stepEl, box.minX, box.maxX, box.minY, box.maxY].forEach((input) => {
    input.addEventListener("change", () => {
      if (canMove) saveSettings();
    });
  });

  Object.values(axisInputs).forEach((input) => {
    if (!input) return;
    input.addEventListener("change", () => {
      if (!canMove) return;
      const axes = {};
      Object.entries(axisInputs).forEach(([name, el]) => { axes[name] = el.checked; });
      send("/api/stage/settings", { method: "PUT", body: JSON.stringify({ axes }) });
    });
  });

  document.addEventListener("keydown", async (event) => {
    if (!canMove || event.ctrlKey || event.metaKey || event.altKey) return;
    const target = event.target;
    if (target.isContentEditable || ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName)) return;
    if (event.key === " ") {
      event.preventDefault();
      await send("/api/stage/stop", { method: "POST", body: "{}" });
      return;
    }
    const jog = jogKeys[event.key];
    if (!jog) return;
    event.preventDefault();
    if (event.repeat) return;
    startPress(jog[0], jog[1], event.shiftKey ? Math.min(Number(stepEl.value) * 10, 5) : null);
  });

  document.addEventListener("keyup", (event) => {
    if (jogKeys[event.key]) endPress();
  });
  window.addEventListener("blur", endPress);

  panel.querySelectorAll('button[data-stage="jog"]').forEach((button) => {
    button.addEventListener("pointerdown", (event) => {
      if (!canMove || event.button !== 0) return;
      event.preventDefault();
      button.setPointerCapture(event.pointerId);
      startPress(button.dataset.axis, Number(button.dataset.sign), null);
    });
    button.addEventListener("pointerup", endPress);
    button.addEventListener("pointercancel", endPress);
  });

  function startPress(axis, sign, stepMm) {
    if (press || !canMove) return;
    const current = { axis, sign, stepMm, holding: false, beat: null };
    press = current;
    current.timer = setTimeout(async () => {
      if (press !== current) return;
      current.holding = true;
      markMoving();
      const started = await send("/api/stage/hold", { method: "POST", body: JSON.stringify({ axis, sign }) });
      if (!started) return;
      if (press !== current) {
        send("/api/stage/hold/release", { method: "POST", body: "{}" });
        return;
      }
      current.beat = setInterval(() => {
        fetch("/api/stage/hold", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ axis, sign }),
        }).catch(() => {});
      }, 250);
    }, 300);
  }

  async function endPress() {
    if (!press) return;
    const current = press;
    press = null;
    clearTimeout(current.timer);
    clearInterval(current.beat);
    if (current.holding) {
      await send("/api/stage/hold/release", { method: "POST", body: "{}" });
      return;
    }
    const body = { axis: current.axis, sign: current.sign };
    if (current.stepMm) body.step_mm = current.stepMm;
    noteEl.dataset.sticky = "1";
    markMoving();
    try {
      await send("/api/stage/jog", { method: "POST", body: JSON.stringify(body) });
    } finally {
      delete noteEl.dataset.sticky;
    }
  }

  routesEl.addEventListener("change", () => {
    if (applying || !canMove || !routesEl.value) return;
    send("/api/stage/routes/" + routesEl.value + "/load", { method: "POST", body: "{}" });
  });

  if (!canMove) {
    panel.querySelectorAll("button, input, select").forEach((el) => {
      el.disabled = true;
    });
  }

  refresh();
  setInterval(refresh, 700);
})();
