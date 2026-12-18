(() => {
  const panel = document.querySelector(".sp-paths");
  if (!panel) return;
  const runs = JSON.parse(panel.querySelector("script").textContent);
  const [model, seed] = panel.querySelectorAll("select");
  const chart = panel.querySelector("svg");
  const zh = panel.lang === "zh";
  function add(type, attrs, label = "") {
    const el = document.createElementNS("http://www.w3.org/2000/svg", type);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    el.textContent = label;
    chart.appendChild(el);
  }
  function render() {
    const series = runs[model.value][seed.value];
    const extent = Math.max(1, Math.ceil(Math.max(...series.flat().map(Math.abs))));
    chart.replaceChildren();
    const x = i => 58 + 1.24 * i;
    const y = v => 152 - 127 * v / extent;
    const style = {fill: "currentColor", "font-size": 15, "text-anchor": "middle"};
    for (const v of [-extent, -extent/2, 0, extent/2, extent]) {
      add("line", {x1: x(0), x2: x(500), y1: y(v), y2: y(v),
          stroke: "currentColor", opacity: v === 0 ? .45 : .15});
      add("text", {...style, x: 31, y: y(v)+5}, v);
    }
    for (let i = 0; i <= 5; i++) add("text", {...style, x: x(i*100), y: 305}, i);
    add("text", {...style, x: 368, y: 330}, zh ? "时间" : "Time");
    series.forEach((values, i) => add("polyline", {
      points: values.map((v,j) => x(j)+","+y(v)).join(" "),
      stroke: ["#8061ed", "#029e8c", "#e18532", "#4087db"][i],
      "stroke-width": 2, fill: "none", "stroke-linejoin": "round"
    }));
    panel.querySelector("output").textContent = 'traces("' + model.value + '", ' + seed.value + ')';
  }
  model.addEventListener("change", render);
  seed.addEventListener("change", render);
  render();
})();
