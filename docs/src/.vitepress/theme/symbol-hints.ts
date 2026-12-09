import nomenclature from '../nomenclature.json'

// ── Symbol hints and component forms ────────────────────────────────────────
// Hovering (or focusing) an equation shows a bubble with
//   - the component form of the formula, when the page gives one: a block
//     `<div class="index-form">` placed after a formula written in intrinsic
//     tensor notation, holding the same formula in index notation;
//   - the symbols of the nomenclature the equation holds, with their meaning on
//     this page: their ids are on the rendered equation (`data-nomen`, set when
//     the formula is typeset), and the entries come from the same
//     nomenclature.json the typesetting read.
// Where there is no hover, or in print, the CSS shows the component form in
// place instead (overrides.css). Ported from MeanFieldHomogenization.

const nomenIndex = new Map((nomenclature as any[]).map((e) => [e.id, e]))

const DISPLAYED = 'mjx-container[display="true"]'
const EQUATION = `${DISPLAYED}, mjx-container[data-nomen]`

// The component form that follows a displayed equation: the first element after
// it, in document order, that is an index-form block or holds another displayed
// equation. The equation may sit in a <p> or a div, so the search climbs.
// Computed on demand, never cached: the page changes with every route.
function indexFormOf(eq: Element): Element | null {
  if (eq.closest('.index-form')) return null
  for (let node: Element | null = eq; node && !node.matches('.vp-doc'); node = node.parentElement) {
    for (let s = node.nextElementSibling; s; s = s.nextElementSibling) {
      if (s.matches('.index-form')) return s
      if (s.matches(DISPLAYED) || s.querySelector(DISPLAYED)) return null
    }
  }
  return null
}

// Makes every tensor formula that has a component form reachable by keyboard
// and flags it for the cue of the CSS. Run after each route change, because the
// page content is replaced without a reload.
export function markIndexForms(): void {
  for (const form of Array.from(document.querySelectorAll('.index-form'))) {
    let eq: Element | null = null
    // The tensor formula is the nearest displayed equation before the block.
    for (let node: Element | null = form; node && !eq && !node.matches('.vp-doc'); node = node.parentElement) {
      for (let s = node.previousElementSibling; s && !eq; s = s.previousElementSibling) {
        eq = s.matches(DISPLAYED) ? s : Array.from(s.querySelectorAll(DISPLAYED)).pop() ?? null
      }
    }
    if (!eq || eq.closest('.index-form')) continue
    eq.setAttribute('tabindex', '0')
    eq.setAttribute('data-index-form', '')
  }
}

export function installSymbolHints(): void {
  const tip = document.createElement('div')
  tip.className = 'tensnd-nomen-hint'
  tip.id = 'tensnd-nomen-hint'
  tip.setAttribute('role', 'tooltip')
  document.body.appendChild(tip)
  let current: Element | null = null

  const hide = () => {
    tip.classList.remove('is-visible')
    current?.removeAttribute('aria-describedby')
    current = null
  }

  const show = (eq: Element) => {
    if (eq === current) return
    // The bubble is for pointers that hover; elsewhere the CSS shows the form.
    const hovers = window.matchMedia('(hover: hover)').matches
    const form = hovers ? indexFormOf(eq)?.querySelector('mjx-container') ?? null : null
    const rows = (eq.getAttribute('data-nomen') || '').split(' ')
      .map((id) => nomenIndex.get(id)).filter((x) => x)
    if (!form && rows.length === 0) return
    current = eq
    tip.replaceChildren()
    if (form) {
      const comp = document.createElement('div')
      comp.className = 'comp'
      const label = document.createElement('div')
      label.className = 'comp-label'
      label.textContent = 'In components'
      const body = document.createElement('div')
      body.className = 'comp-body'
      body.appendChild(form.cloneNode(true))
      comp.append(label, body)
      tip.appendChild(comp)
    }
    // The label, the name and the unit are HTML written in the nomenclature
    // (<sub>, <sup>, <b>, <u>: test/docs_nomenclature.jl allows no other tag).
    if (rows.length > 0) {
      const list = document.createElement('div')
      list.className = 'rows'
      list.innerHTML = rows.map((r: any) => {
        const unit = r.unit && r.unit !== '1' ? r.unit : ''
        return `<div class="row"><span class="sym">${r.label}</span><span class="what">${r.name}${unit ? `<span class="unit"> — ${unit}</span>` : ''}</span></div>`
      }).join('')
      tip.appendChild(list)
    }
    eq.setAttribute('aria-describedby', tip.id)
    tip.classList.add('is-visible')
    const r = eq.getBoundingClientRect()
    // A component form is wider than a symbol list: widen up to the viewport.
    const w = Math.min(form ? 760 : 420, window.innerWidth - 24)
    tip.style.width = `${w}px`
    tip.style.left = `${Math.max(12, Math.min(r.left, window.innerWidth - w - 12))}px`
    tip.style.top = `${r.bottom + window.scrollY + 6}px`
  }

  const equationOf = (e: Event) => (e.target as HTMLElement | null)?.closest?.(EQUATION) ?? null

  document.addEventListener('mouseover', (e) => {
    const eq = equationOf(e)
    if (eq) show(eq)
  })
  document.addEventListener('focusin', (e) => {
    const eq = equationOf(e)
    if (eq && eq.hasAttribute('data-index-form')) show(eq)
  })

  document.addEventListener('mouseout', (e) => {
    const eq = equationOf(e)
    const to = (e as MouseEvent).relatedTarget as Node | null
    if (eq && eq === current && !(to && eq.contains(to))) hide()
  })
  document.addEventListener('focusout', (e) => {
    if (equationOf(e) === current) hide()
  })
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && current) hide()
  })
  window.addEventListener('scroll', hide, { passive: true })
}
