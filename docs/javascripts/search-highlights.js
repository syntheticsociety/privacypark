// Zensical renders the search dialog in a shadow root, without using the page CSS
document.addEventListener("focusin", function styleSearch({ target }) {
  const root = target.shadowRoot;
  if (!root?.querySelector('dialog[aria-label="Search"]')) return;

  const style = document.createElement("style");
  style.textContent = `
    dialog[open] mark, ::selection {
      background-color: var(--md-typeset-mark-color);
      color: #1c1c1c;
    }
  `;
  root.append(style);
  document.removeEventListener("focusin", styleSearch);
});
