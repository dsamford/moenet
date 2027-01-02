// Runs in an isolated world: it sees the page's elements, not its scripts.
(() => {
  const clean = s => (s ?? '').replace(/\s+/g, ' ').trim();
  const shown = e => {
    if (!e?.isConnected) return false;
    const r = e.getBoundingClientRect(), s = getComputedStyle(e);
    return r.width > 0 && r.height > 0 && s.visibility === 'visible';
  };
  const hits = e => {
    const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
    const at = document.elementFromPoint(x, y);
    return at && (e.contains(at) || at.contains(e) && at.closest('label') === e.closest('label') && !!e.closest('label')) ? [x, y] : null;
  };
  const usable = e => shown(e) || [...(e.labels ?? [])].some(shown);
  const look = e => [e, e.parentElement, e.labels?.[0], e.nextElementSibling].filter(Boolean).map(n => {
    const s = getComputedStyle(n);
    return [s.outlineStyle, s.outlineWidth, s.outlineColor, s.boxShadow, s.borderColor, s.borderWidth,
      s.backgroundColor, s.color, s.textDecorationLine].join();
  }).join('|');
  return {
    text: css => clean((css ? [...document.querySelectorAll(css)].filter(shown) : [document.body])
      .map(e => e?.innerText).join('\n')),
    all: css => [...document.querySelectorAll(css)].filter(usable),
    usable, look,
    // A point that a mouse can use. Controls drawn through their label count.
    point: e => {
      e.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
      const box = [e, ...(e.labels ?? [])].filter(shown);
      for (const n of box) {
        const at = hits(n), r = n.getBoundingClientRect();
        if (at) return {at, clipped: r.left < -1 || r.right > innerWidth + 1};
      }
      return {at: null, clipped: true};
    },
    about: e => ({
      tag: e.localName, type: e.type ?? '', role: e.getAttribute('role') ?? '', value: 'value' in e ? String(e.value) : clean(e.innerText),
      checked: e.checked ?? e.getAttribute('aria-checked') === 'true' ?? false,
      disabled: e.matches(':disabled') || e.getAttribute('aria-disabled') === 'true',
      invalid: e.getAttribute('aria-invalid') === 'true' || (e.matches(':invalid') ?? false),
      focused: e === document.activeElement || e.contains(document.activeElement),
      options: e.localName === 'select' ? [...e.options].map(o => [clean(o.label), o.disabled]) : null,
      index: e.selectedIndex ?? -1,
    }),
    focused: e => e === document.activeElement,
    where: () => {
      const e = document.activeElement;
      return !e || e === document.body ? 'page' :
        `${e.localName}${e.id ? '#' + e.id : ''} ${clean(e.getAttribute('aria-label') || e.labels?.[0]?.innerText || e.innerText).slice(0, 60)}`;
    },
    layout: () => {
      const wide = document.scrollingElement.scrollWidth, out = [];
      if (wide > innerWidth) for (const e of document.body.querySelectorAll('*')) {
        const r = e.getBoundingClientRect();
        if (r.right + scrollX > innerWidth + 1 && r.width && out.length < 5)
          out.push(`${e.localName}${e.id ? '#' + e.id : ''} ends at ${Math.round(r.right + scrollX)}`);
      }
      return {width: innerWidth, content: wide, beyond: out};
    },
    live: () => [...document.querySelectorAll('[aria-live]:not([aria-live=off]),[role=status],[role=alert],[role=log],output')].map(e => clean(e.textContent)),
    height: () => Math.ceil(Math.max(document.documentElement.scrollHeight, innerHeight)),
    about_page: () => ({title: document.title, language: document.documentElement.lang,
      standards: document.compatMode === 'CSS1Compat', phone: !!document.querySelector('meta[name=viewport]')}),
  };
})()
