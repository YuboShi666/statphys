document.addEventListener("DOMContentLoaded", () => {
  const root = document.documentElement;
  const zh = root.lang.startsWith("zh");
  const directory = window.StatPhysIndex;
  const prefix = root.getAttribute("data-content_root");
  const get = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));

  // Keep bookmarks from the previous single-page API reference working.
  const old = directory.bookmarks[root.dataset.page]?.[location.hash.slice(1)];
  if (typeof old === "string") {
    location.replace(prefix + old + ".html");
  }
  get(".theme").onclick = () => {
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try { localStorage.setItem("sp-theme", root.dataset.theme); } catch {}
  };
  const mobile = get("#mobile");
  const menu = get("#menu");
  function showMenu(open) {
    menu.setAttribute("aria-expanded", String(open));
    mobile.hidden = !open;
  }
  menu.onclick = () => showMenu(mobile.hidden);
  document.addEventListener("click", e => {
    if (!mobile.hidden && !menu.contains(e.target) &&
        (!mobile.contains(e.target) || e.target.closest("a"))) showMenu(false);
  });
  all("[data-wave]").forEach(button => {
    button.onclick = () => {
      get("#wave").src = button.dataset.wave;
      all("[data-wave]").forEach(b => b.setAttribute("aria-pressed", String(b === button)));
    };
  });
  all("article table").forEach(table => {
    const wrapper = document.createElement("div");
    wrapper.className = "table-scroll";
    table.before(wrapper);
    wrapper.append(table);
  });

  const catalog = get(".catalog");
  if (catalog) {
    const field = get(".example-search input");
    const format = get(".catalog-tools select");
    const topics = all(".topic-bar button");
    const views = all(".view-switch button");
    const language = get(".language");
    const alternate = language.getAttribute("href");
    const normalize = s => s.normalize("NFKC").toLowerCase().replace(/\bsp\./g, "")
      .replace(/[,，]/g, "").replace(/[–_−-]/g, " ");
    const cards = all(".example-card").map(el => [el, normalize(el.dataset.terms)]);
    const params = new URLSearchParams(location.search);
    let topic = topics.find(b => b.dataset.topic === params.get("topic"))?.dataset.topic || "";
    let view = params.get("view") === "list" ? "list" : "grid";
    field.value = params.get("q") || "";
    format.value = params.get("type") || "";
    if (format.selectedIndex < 0) format.selectedIndex = 0;

    function refresh() {
      topics.forEach(b => b.setAttribute("aria-pressed", String(topic === b.dataset.topic)));
      views.forEach(b => b.setAttribute("aria-pressed", String(view === b.dataset.view)));
      catalog.dataset.view = view;
      const query = field.value.trim();
      const words = normalize(query).trim().split(/\s+/);
      const matches = (terms, word) => word === "ou" ? /\bou\b/.test(terms) : terms.includes(word);
      let count = 0;
      for (const [el, terms] of cards) {
        el.hidden = Boolean((topic && topic !== el.dataset.topic) ||
          (format.value && format.value !== el.dataset.kind) || !words.every(w => matches(terms, w)));
        if (!el.hidden) count++;
      }
      get(".catalog-tools output").textContent = zh ? count+" 个示例" :
        count + (count === 1 ? " example" : " examples");
      get(".empty-catalog").hidden = count > 0;
      get(".catalog-tools .reset-examples").hidden = !(query || topic || format.value);
      // Keep the page shareable, including across language switches. On file://
      // some browsers disable history writes, but local filtering still works.
      const state = new URLSearchParams();
      if (query) state.set("q", query);
      if (topic) state.set("topic", topic);
      if (format.value) state.set("type", format.value);
      if (view === "list") state.set("view", view);
      const suffix = state.toString() ? "?" + state : "";
      language.setAttribute("href", alternate + suffix);
      try {
        history.replaceState(null, "", location.pathname + suffix + location.hash);
      } catch {}
    }
    field.addEventListener("input", refresh);
    format.addEventListener("change", refresh);
    topics.forEach(b => b.onclick = () => { topic = b.dataset.topic; refresh(); });
    views.forEach(b => b.onclick = () => { view = b.dataset.view; refresh(); });
    all(".reset-examples").forEach(b => b.onclick = () => {
      field.value = format.value = topic = "";
      refresh();
      field.focus();
    });
    refresh();
    get(".catalog-options").hidden = false;
  }

  const field = get("[data-filter]");
  if (field) {
    const status = get(".filter select");
    const entries = all("article .entry, article .method");
    const groups = [...new Set(entries.map(n => n.closest("section")))];
    const apply = () => {
      const terms = field.value.trim().toLowerCase().split(/\s+/);
      let count = 0;
      for (const n of entries) {
        const text = [n.textContent, n.dataset.alias, n.closest("section").querySelector("h2").textContent].join(" ").toLowerCase();
        n.hidden = !terms.every(w => text.includes(w)) || !!(status?.value && status.value !== n.dataset.status);
        if (!n.hidden) count++;
      }
      for (const g of groups) {
        g.hidden = !g.querySelector(".entry:not([hidden]),.method:not([hidden])");
        const nav = all(".side a").filter(a => a.getAttribute("href") === "#" + g.id);
        nav.forEach(a => a.hidden = g.hidden);
      }
      get(".filter output").textContent = count + " / " + entries.length;
      get(".no-match").hidden = count > 0;
    };
    field.addEventListener("input", apply);
    status?.addEventListener("change", apply);
    apply();
  }
  const toc = all(".contents a[href^='#']");
  const sections = toc.map(a => document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1))));
  function highlight() {
    const ix = sections.reduce((active, node, i) =>
      node && node.getBoundingClientRect().top < 140 ? i : active, 0);
    toc.forEach((a,i) => a.classList.toggle("here", ix === i));
  }
  if (toc.length) {
    highlight();
    window.addEventListener("scroll", highlight, {passive:true});
  }

  const box = get("#lookup");
  const input = get("#query");
  const results = get("#matches");
  const quick = ["quickstart", "choose", "scaling", "recipes", "paths"].map(x => (zh ? "zh/" : "en/")+x);
  quick.push("api/index", zh ? "zh/applications" : "applications/index", "atlas");
  let active = 0;
  function render() {
    active = 0;
    box.querySelector("[name=q]").value = input.value;
    const q = input.value.toLowerCase().trim();
    const tokens = q.split(/\s+/);
    const rows = [];
    for (const [page,title,context] of directory.entries) {
      const name = title.toLowerCase();
      const keywords = name+" "+context.toLowerCase();
      if (q ? !tokens.every(t => keywords.includes(t)) : !quick.includes(page)) continue;
      let score = q ? (name === q || name === "sp."+q ? 100 : name.startsWith(q) ? 60 : name.includes(q) ? 40 : 1) : 50-quick.indexOf(page);
      if (q && page.includes("zh/") === zh) score += 3;
      rows.push({page,title,score});
    }
    results.replaceChildren();
    for (const {page,title} of rows.sort((a,b) => b.score-a.score).slice(0,30)) {
      const link = document.createElement("a");
      link.href = prefix+page+".html";
      link.textContent = title;
      const tag = document.createElement("span");
      tag.textContent = page.startsWith("generated/api/") ? "API" :
        page.startsWith("generated/") ? (zh ? "示例" : "Example") :
        (page.includes("applications") || page === "zh/glauber") ? (zh ? "论文" : "Application") : (zh ? "指南" : "Guide");
      link.appendChild(tag);
      results.append(link);
    }
    if (!rows.length) results.textContent = zh ? "请尝试其他关键词或搜索全文。" : "Try another keyword or search full text.";
    results.firstElementChild?.classList.add("active");
    results.scrollTop = 0;
  }
  function open() {
    showMenu(false);
    input.value = "";
    render();
    box.showModal();
    input.focus();
  }
  get(".search-open").onclick = open;
  box.querySelector(".icon-btn").onclick = () => box.close();
  box.onclick = e => { if (e.target === box) box.close(); };
  input.oninput = render;
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") showMenu(false);
    const shortcut = ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") ||
      (e.key === "/" && !e.target.closest("input,textarea,select,[contenteditable]"));
    if (shortcut && !box.open) {
      e.preventDefault();
      open();
    }
  });
  input.onkeydown = e => {
    const links = results.querySelectorAll("a");
    if (e.key === "Enter") {
      if (links.length) links[active].click();
      else box.querySelector("form").requestSubmit();
    }
    if (!links.length || !["ArrowDown","ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    links[active].classList.remove("active");
    active = (active + (e.key === "ArrowUp" ? -1 : 1) + links.length) % links.length;
    links[active].classList.add("active");
    links[active].scrollIntoView({block:"nearest"});
  };
});
