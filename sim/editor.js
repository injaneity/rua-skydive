// Parameter editors, quick actions and the GPT picker use the same server catalog.
const $ = id => document.getElementById(id);
const copy = steps => steps.map(step => ({...step}));

function describe(s) {
  switch (s.op) {
    case "look": return "Look " + s.pan + "°" + (s.tilt ? " / " + s.tilt + "°" : "");
    case "wave": return "Wave ×" + s.cycles;
    case "nod": return "Nod ×" + s.cycles;
    case "scan": return "Scan ±" + s.angle + "°";
    case "gripper": return "Jaw " + Math.round(100*s.opening) + "%";
    case "sleep": return "Wait " + s.seconds + " s";
    case "joint": return "J" + s.id + " · " + s.ticks;
    case "ready": return "Lift";
    case "state": return "Read state";
    case "pick": return "Pick green";
  }
}

export async function editor(run, update, limits) {
  const { presets, previous, max_steps: max } = await (await fetch("/sim/api/skills")).json();
  const bar = $("chips"), form = $("steps"), panel = $("editor"), add = $("add");
  let enabled = false, selected = -1, hasPrevious = previous.length > 0;
  const example = [{op:"look", pan:30, tilt:0, seconds:.6}, {op:"wave", cycles:2}];
  let saved = previous.length ? previous : example;
  let draft = copy(saved);

  function changes() {
    if (!hasPrevious || saved.length !== draft.length || draft.some((s,i) => s.op !== saved[i].op)) return [];
    return draft.flatMap((step, i) => Object.keys(presets[step.op].params)
      .filter(key => saved[i][key] !== step[key])
      .map(key => [i+1, key, step[key]]));
  }

  function sync() {
    for (const input of form.querySelectorAll("input,button")) input.disabled = !enabled;
    const invalid = !!form.querySelector("input:invalid");
    $("runBtn").disabled = !enabled || !draft.length || invalid;
    $("done").disabled = invalid || !draft.length;
    $("editBtn").disabled = !enabled;
    $("discard").disabled = !enabled;
    add.disabled = !enabled || draft.length >= max;
    $("updateBtn").hidden = changes().length === 0;
    $("updateBtn").disabled = !enabled || invalid;
    $("count").textContent = draft.length + " / " + max;
    $("editorError").textContent = invalid ? "Check the highlighted values." : "";
    bar.replaceChildren();
    draft.forEach((s, i) => {
      const chip = document.createElement("button");
      chip.textContent = describe(s);
      chip.disabled = !enabled;
      chip.title = "Edit step " + (i+1);
      chip.classList.toggle("active", selected === i);
      chip.onclick = () => open(i);
      bar.append(chip);
    });
    if (selected >= 0) bar.children[selected]?.scrollIntoView({block:"nearest",inline:"nearest"});
  }

  function open(i=0) {
    panel.classList.remove("hidden");
    $("editBtn").setAttribute("aria-expanded","true");
    const row = form.children[i];
    row?.scrollIntoView({block:"nearest"});
    row?.querySelector("input")?.focus({preventScroll:true});
  }
  function close() {
    panel.classList.add("hidden");
    $("editBtn").setAttribute("aria-expanded","false");
  }

  function render() {
    form.replaceChildren();
    draft.forEach((step, i) => {
      const row = document.createElement("div");
      row.className = "step";
      const title = document.createElement("strong");
      title.textContent = (i+1) + ". " + presets[step.op].label;
      row.append(title);
      const fields = document.createElement("div");
      fields.className = "params";
      function bounds() {
        if (step.op !== "joint" || !limits[step.id-1]) return;
        const ticks = fields.querySelector('[data-key="ticks"]');
        [ticks.min, ticks.max] = limits[step.id-1];
        ticks.title = ticks.min + " to " + ticks.max;
      }
      for (const [key,p] of Object.entries(presets[step.op].params)) {
        const label = document.createElement("label");
        const input = document.createElement("input");
        const percent = key === "opening";
        const factor = percent ? 100 : 1;
        const unit = percent ? "%" : p.unit;
        Object.assign(input, { type:"number", value:+(step[key]*factor).toFixed(8), required:true,
          min:p.low*factor, max:p.high*factor, step:p.integer ? 1 : "any" });
        input.dataset.key = key;
        input.title = input.min + " to " + input.max + unit;
        input.setAttribute("aria-label", "Step " + (i+1) + " " + p.label);
        input.oninput = () => {
          if (Number.isFinite(input.valueAsNumber)) step[key] = input.valueAsNumber / factor;
          bounds();
          sync();
        };
        label.append(p.label + (unit ? " (" + unit + ")" : ""), input);
        fields.append(label);
      }
      bounds();
      row.append(fields);
      function button(text, name, action) {
        const btn = document.createElement("button");
        btn.textContent = text;
        btn.title = name;
        btn.setAttribute("aria-label", name + " step " + (i+1));
        btn.onclick = () => { action(); render(); };
        row.append(btn);
      }
      if (i > 0) button("↑", "Move up", () => { [draft[i-1],draft[i]]=[draft[i],draft[i-1]]; });
      button("×", "Remove", () => draft.splice(i,1));
      form.append(row);
    });
    sync();
  }
  for (const [op, spec] of Object.entries(presets)) {
    add.append(new Option(spec.label, op));
  }
  add.onchange = () => {
    if (!add.value || draft.length >= max) return;
    const step = {op:add.value};
    for (const [key,p] of Object.entries(presets[add.value].params)) step[key] = p.initial;
    draft.push(step);
    add.value = "";
    render();
    open(draft.length-1);
  };
  $("editBtn").onclick = () => panel.classList.contains("hidden") ? open() : $("done").click();
  $("discard").onclick = () => { draft = copy(saved); render(); };
  $("done").onclick = close;
  $("updateBtn").onclick = () => {
    const edits = changes();
    if (!edits.length || $("updateBtn").disabled) return;
    close();
    update(edits);
  };
  $("runBtn").onclick = () => {
    if ($("runBtn").disabled) return;
    close();
    run(copy(draft));
  };
  render();
  return {
    enable(value) { enabled = value; sync(); },
    message({type, data}) {
      if (type === "preset_start") {
        selected = data.index;
        draft = copy(data.plan.steps);
        close();
        render();
      } else if (type === "cook_status" && !data.running) {
        if (data.completed?.length) {
          saved = copy(data.completed);
          hasPrevious = true;
        }
        if (data.parked) hasPrevious = false;
        selected = -1;
        sync();
      } else if (type === "reset") {
        saved = example;
        hasPrevious = false;
        draft = copy(saved);
        selected = -1;
        close();
        render();
      }
    }
  };
}
