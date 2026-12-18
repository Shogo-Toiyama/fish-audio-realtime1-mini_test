// Page layout: the three main views and the settings drawer (a slide-over on narrow screens).
"use strict";

(() => {
  const body = document.body;
  const tabs = [...document.querySelectorAll(".tabs [role=tab]")];
  const views = { orb: "view-orb", transcript: "view-transcript", scene: "view-scene" };

  function showView(name) {
    if (!views[name]) name = "orb";
    body.dataset.view = name;
    for (const tab of tabs) tab.setAttribute("aria-selected", String(tab.dataset.view === name));
    for (const [key, id] of Object.entries(views)) document.getElementById(id).hidden = key !== name;
    Orb.setVisible(name === "orb");
    if (name === "transcript") {
      const list = document.getElementById("transcript");
      list.scrollTop = list.scrollHeight;
    }
    try { localStorage.setItem("view", name); } catch { /* private mode */ }
  }
  for (const tab of tabs) tab.addEventListener("click", () => showView(tab.dataset.view));

  const menuBtn = document.getElementById("menuBtn");
  function setDrawer(open) {
    body.classList.toggle("drawer-open", open);
    menuBtn.setAttribute("aria-expanded", String(open));
    menuBtn.setAttribute("aria-label", open ? "Close settings" : "Open settings");
  }
  menuBtn.addEventListener("click", () => setDrawer(!body.classList.contains("drawer-open")));
  document.getElementById("closeDrawer").addEventListener("click", () => setDrawer(false));
  document.getElementById("backdrop").addEventListener("click", () => setDrawer(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setDrawer(false); });
  // Growing past the phone breakpoint pins the drawer open as a sidebar; drop the slide-over state.
  window.matchMedia("(min-width: 900px)").addEventListener("change", (e) => { if (e.matches) setDrawer(false); });

  let saved = null;
  try { saved = localStorage.getItem("view"); } catch { /* private mode */ }
  showView(saved);
})();
