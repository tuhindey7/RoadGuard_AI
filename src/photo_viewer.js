// No Streamlit state changes or network calls. Keep the photo still and redraw
// only the transparent marks. Keep one PNG ready for a native download link.
export default function ({parentElement: root, data}) {
  const get = selector => root.querySelector(selector);
  const panel = get('.panel'), dock = get('.dock'), dialog = get('dialog');
  const source = get('img'), overlay = get('canvas'), buttons = get('.filters');
  const caption = get('output'), download = get('.download'), expand = get('.expand');
  const {width, height, scale, views, ink} = data;
  const w = width * scale, h = height * scale;
  const ratio = Math.min(1, 2048 / Math.max(w, h));
  overlay.width = Math.round(w * ratio);
  overlay.height = Math.round(h * ratio);
  panel.style.setProperty('--aspect', String(width / height));
  source.width = width;
  source.height = height;
  source.src = data.source;
  const sprites = new Map();
  for (const [key, src] of Object.entries(data.sprites)) {
    const label = new Image();
    label.src = src;
    sprites.set(key, label);
  }
  let current = Object.keys(views)[0], disposed = false;
  let encoding = false, pending, url;
  function paint(canvas, name) {
    const {marks, line, edge} = views[name];
    if (!marks.length) return;
    const ctx = canvas.getContext('2d');
    ctx.save();
    ctx.scale(canvas.width / w, canvas.height / h);
    function square(x, y, size, thickness, color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness;
      ctx.strokeRect(x + thickness/2, y + thickness/2, size - thickness, size - thickness);
    }
    for (const {box: [x,y,r], color} of marks) {
      const thickness = Math.min(line, Math.max(1, Math.floor((r-x)/6)));
      square(x-edge, y-edge, r-x+1+2*edge, thickness+2*edge, ink);
      square(x, y, r-x+1, thickness, color);
    }
    for (const {sprite, xy} of marks) ctx.drawImage(sprites.get(sprite), ...xy);
    ctx.restore();
  }
  function select(name) {
    current = name;
    for (const button of buttons.children) {
      button.setAttribute('aria-pressed', String(button.textContent === name));
    }
    overlay.getContext('2d').clearRect(0, 0, overlay.width, overlay.height);
    paint(overlay, name);
    caption.textContent = name === 'Original' ? 'Original photo'
      : views[name].marks.length + ' of ' + views.All.marks.length + ' shown';
    source.alt = name === 'Original' ? 'Original road photo' :
      'Road photo with ' + views[name].marks.length + ' highlighted potholes';
    clearExport();
    pending = setTimeout(prepareExport, 120);
  }
  buttons.replaceChildren();
  buttons.hidden = !views.All;
  if (views.All) {
    for (const name of Object.keys(views)) {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = name;
      button.disabled = true;
      button.onclick = () => select(name);
      buttons.append(button);
    }
  }
  get('.size').textContent = width + ' × ' + height;
  function showError() {
    caption.textContent = 'Image unavailable. Try a smaller photo.';
  }
  function clearExport() {
    clearTimeout(pending);
    if (url?.startsWith('blob:')) URL.revokeObjectURL(url);
    url = null;
    download.removeAttribute('href');
    download.setAttribute('aria-disabled', 'true');
    download.textContent = 'Preparing PNG…';
  }
  function prepareExport() {
    // Keep the download on a user gesture. Never reuse a previous selection's file.
    if (disposed || encoding || url) return;
    const choice = current;
    const out = document.createElement('canvas');
    out.width = choice === 'Original' ? width : w;
    out.height = choice === 'Original' ? height : h;
    const ctx = out.getContext('2d');
    if (!ctx) { download.textContent = 'PNG unavailable'; return; }
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(source, 0, 0, out.width, out.height);
    paint(out, choice);
    encoding = true;
    out.toBlob(blob => {
      out.width = out.height = 0;
      encoding = false;
      if (disposed) return;
      if (current !== choice) { prepareExport(); return; }
      if (!blob) { download.textContent = 'PNG unavailable'; return; }
      function ready(href) {
        if (disposed || choice !== current || url) return;
        url = href || URL.createObjectURL(blob);
        download.href = url;
        download.download = 'roadguard-' + choice.toLowerCase() + '.png';
        download.removeAttribute('aria-disabled');
        download.textContent = 'Save this view';
      }
      // Embedded browsers can restrict blob links. Inline smaller exports
      // while avoiding base64 expansion for high-resolution camera photos.
      if (window.self !== window.top && blob.size < 8 * 1024 * 1024) {
        const reader = new FileReader();
        reader.onload = () => ready(reader.result);
        reader.onerror = () => ready();
        reader.readAsDataURL(blob);
      } else {
        ready();
      }
    }, 'image/png');
  }
  expand.onclick = () => {
    if (dialog.open) { dialog.close(); return; }
    dock.style.minHeight = panel.offsetHeight + 'px';
    dialog.append(panel);
    expand.textContent = 'Close';
    dialog.showModal();
    expand.focus();
  };
  dialog.onclose = () => {
    dock.append(panel);
    dock.style.minHeight = '';
    expand.textContent = 'Expand';
    expand.focus();
  };
  Promise.all([source, ...sprites.values()].map(image => image.decode())).then(() => {
    if (disposed) return;
    select(current);
    for (const button of buttons.children) button.disabled = false;
  }).catch(() => { if (!disposed) showError(); });
  return () => {
    disposed = true;
    clearExport();
    if (dialog.open) { dialog.close(); dock.append(panel); }
  };
}
