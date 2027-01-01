// ZOOM OUT for the waveform of 02 COVER's SOURCE AUDIO (issue #40).
//
// Gradio draws the waveform at 20 px per second, so a long song is far wider
// than the panel and only about a minute of it is in view while the trim
// handles are dragged.  Gradio's waveform has no zoom of its own, so this adds
// a button beside the audio buttons that fits the whole song into the panel
// and back.  The fit is a horizontal scale of the waveform's wrapper inside
// its shadow root: the regions plugin and seeking measure the wrapper on
// screen (getBoundingClientRect), so dragging a handle or clicking still lands
// on the right second, and the trim itself is untouched.
(function () {
  var HOSTS = ['bb-cover-audio'];
  var STYLE_ID = 'bb-zoom-style';
  // The regions plugin only keeps a region on the page while it is within
  // the scrolled view, measured in the wrapper's unscaled width, so its
  // container is made as wide as the view and scaled back: every region
  // counts as in view, and handles and labels keep their size.
  var CSS =
    ':host(.bb-zoomed) .scroll { overflow-x: hidden !important; }' +
    ':host(.bb-zoomed) .wrapper { transform: scaleX(var(--bb-zoom, 1)); transform-origin: 0 0; }' +
    ':host(.bb-zoomed) [part~="regions-container"] { width: calc(100% * var(--bb-zoom, 1)) !important;' +
    ' transform: scaleX(calc(1 / var(--bb-zoom, 1))); transform-origin: 0 0; }' +
    ':host(.bb-zoomed) .cursor { transform: scaleX(calc(1 / var(--bb-zoom, 1))); transform-origin: 0 0; }';

  // the waveform's shadow host and its scroll container inside a component
  function waveform(root) {
    var all = root.querySelectorAll('div');
    for (var i = 0; i < all.length; i++) {
      var s = all[i].shadowRoot;
      if (s && s.querySelector('.scroll') && s.querySelector('.wrapper')) {
        return { host: all[i], shadow: s, scroll: s.querySelector('.scroll'), wrapper: s.querySelector('.wrapper') };
      }
    }
    return null;
  }

  // the width the waveform is drawn at, whatever the current scale
  function drawnWidth(w) {
    return w.wrapper.offsetWidth || w.scroll.scrollWidth;
  }

  function fit(w) {
    var view = w.scroll.clientWidth;
    var drawn = drawnWidth(w);
    return drawn > 0 && view > 0 ? Math.min(1, view / drawn) : 1;
  }

  // Gradio's waveform draws only the canvases near the scroll position and
  // the rest as they scroll into view (at most ten, about eight minutes at
  // this width).  Before the fit shows the whole song, walk the view across
  // it once so every part is drawn, then come back to the start.
  function nextFrame() {
    return new Promise(function (resolve) {
      requestAnimationFrame(function () { requestAnimationFrame(resolve); });
    });
  }
  function drawAll(w) {
    var step = w.scroll.clientWidth;
    var drawn = drawnWidth(w);
    if (!(step > 0) || drawn <= step) return Promise.resolve();
    w.scroll.__bbPriming = true;
    var at = 0;
    function walk() {
      at += step;
      if (at >= drawn) {
        w.scroll.scrollLeft = 0;
        return nextFrame().then(function () { w.scroll.__bbPriming = false; });
      }
      w.scroll.scrollLeft = at;
      return nextFrame().then(walk);
    }
    w.scroll.scrollLeft = 0;
    return nextFrame().then(walk);
  }

  function apply(root, w, on) {
    if (!w.shadow.getElementById(STYLE_ID)) {
      var style = document.createElement('style');
      style.id = STYLE_ID;
      style.textContent = CSS;
      w.shadow.appendChild(style);
    }
    var scale = String(fit(w));
    var changed = w.host.classList.contains('bb-zoomed') !== on || w.host.style.getPropertyValue('--bb-zoom') !== scale;
    w.host.style.setProperty('--bb-zoom', scale);
    w.host.classList.toggle('bb-zoomed', on);
    root.classList.toggle('bb-zoomed-out', on);
    if (!changed) return;
    if (on) w.scroll.scrollLeft = 0;
    // the regions plugin checks which regions are in view on scroll
    w.scroll.dispatchEvent(new Event('scroll'));
  }

  function zoomed(root) {
    return root.classList.contains('bb-zoomed-out');
  }

  // a magnifier with a minus (zoom out) or a plus (back in)
  function icon(on) {
    return '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"' +
      ' stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/>' +
      '<line x1="21" y1="21" x2="16" y2="16"/><line x1="8" y1="11" x2="14" y2="11"/>' +
      (on ? '<line x1="11" y1="8" x2="11" y2="14"/>' : '') + '</svg>';
  }

  function label(btn, on) {
    var text = on ? 'Zoom in: back to the normal waveform' : 'Zoom out: fit the whole song';
    if (btn.getAttribute('aria-label') === text) return;
    btn.title = text;
    btn.setAttribute('aria-label', text);
    btn.innerHTML = icon(on);
  }

  // the row of audio buttons the zoom button joins: the trim row while
  // trimming (Trim / Cancel), the player's own row otherwise
  function buttonRow(root) {
    var buttons = root.querySelectorAll('button');
    for (var i = 0; i < buttons.length; i++) {
      var name = (buttons[i].getAttribute('aria-label') || buttons[i].textContent || '').trim();
      if (name === 'Trim' || name === 'Trim audio to selection') return buttons[i].parentElement;
    }
    return null;
  }

  function sync(id) {
    var root = document.getElementById(id);
    if (!root) return;
    var w = waveform(root);
    var btn = root.querySelector('.bb-zoom-btn');
    var wide = w && drawnWidth(w) > w.scroll.clientWidth + 1;
    if (!w || (!wide && !zoomed(root))) {
      if (btn) btn.remove();
      if (w) apply(root, w, false);
      else root.classList.remove('bb-zoomed-out');
      return;
    }
    var row = buttonRow(root);
    if (row && (!btn || btn.parentElement !== row)) {
      if (btn) btn.remove();
      btn = document.createElement('button');
      btn.type = 'button';
      // look like the icon buttons beside it
      var like = row.querySelector('button');
      btn.className = (like ? like.className + ' ' : '') + 'bb-zoom-btn';
      btn.removeAttribute('aria-label');
      btn.addEventListener('click', function (e) {
        e.preventDefault();
        e.stopPropagation();
        var cur = waveform(root);
        if (!cur) return;
        var on = !zoomed(root);
        (on ? drawAll(cur) : Promise.resolve()).then(function () {
          apply(root, cur, on);
          label(btn, zoomed(root));
        });
      });
      row.appendChild(btn);
    }
    // a resize changes the fit; a new waveform starts in the normal view
    apply(root, w, zoomed(root) && w.host.classList.contains('bb-zoomed'));
    if (btn) label(btn, zoomed(root));
    if (!w.scroll.__bbZoomScroll) {
      w.scroll.__bbZoomScroll = true;
      // playback and region drags scroll the waveform; while it is fitted
      // there is nothing to scroll to
      w.scroll.addEventListener('scroll', function () {
        if (zoomed(root) && !w.scroll.__bbPriming && w.scroll.scrollLeft !== 0) w.scroll.scrollLeft = 0;
      });
      // a trim, a new file or a resize draws the waveform again, only near
      // the start: go back to the normal view, one click fits it again
      var canvases = w.shadow.querySelector('.canvases');
      if (canvases) {
        new MutationObserver(function () {
          if (!zoomed(root) || w.scroll.__bbPriming) return;
          apply(root, w, false);
          var b = root.querySelector('.bb-zoom-btn');
          if (b) label(b, false);
        }).observe(canvases, { childList: true });
      }
    }
  }

  function syncAll() {
    HOSTS.forEach(sync);
  }

  var pending = false;
  function schedule() {
    if (pending) return;
    pending = true;
    setTimeout(function () {
      pending = false;
      syncAll();
    }, 150);
  }

  function start() {
    new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true });
    window.addEventListener('resize', schedule);
    syncAll();
  }

  window.__BB_ZOOM_INTERNALS__ = { fit: fit, waveform: waveform, sync: sync };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
})();
