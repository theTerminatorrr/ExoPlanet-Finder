// Theme toggle
const root = document.documentElement;
const btn = document.getElementById('themeToggle');
const saved = localStorage.getItem('ef-theme');
if (saved === 'light') {
  root.setAttribute('data-theme', 'light');
  btn.textContent = 'Light';
}

btn.addEventListener('click', () => {
  const isLight = root.getAttribute('data-theme') === 'light';
  if (isLight) {
    root.removeAttribute('data-theme');
    btn.textContent = 'Dark';
    localStorage.setItem('ef-theme', 'dark');
  } else {
    root.setAttribute('data-theme', 'light');
    btn.textContent = 'Light';
    localStorage.setItem('ef-theme', 'light');
  }
  drawCurve();
});

// Synthetic transit light curve
function drawCurve() {
  const svg = document.getElementById('curveSvg');
  const w = 800, h = 180;
  const styles = getComputedStyle(document.body);
  const planet = styles.getPropertyValue('--planet').trim() || '#7EB6FF';
  const danger = styles.getPropertyValue('--danger').trim() || '#F07A7A';
  const muted = styles.getPropertyValue('--muted').trim() || '#8BA3C0';

  const n = 200;
  const points = [];
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    let y = 1.0;
    // three periodic transits
    for (const center of [0.22, 0.50, 0.78]) {
      const d = Math.abs(t - center);
      if (d < 0.035) {
        const u = d / 0.035;
        y -= 0.12 * (1 - u * u); // soft U shape
      }
    }
    // slight noise
    y += (Math.sin(i * 1.7) * 0.008) + (Math.sin(i * 0.3) * 0.012);
    points.push({ x: t * w, y: (1.08 - y) * (h * 0.85) + h * 0.08 });
  }

  let d = `M ${points[0].x.toFixed(1)} ${points[0].y.toFixed(1)}`;
  for (let i = 1; i < points.length; i++) {
    d += ` L ${points[i].x.toFixed(1)} ${points[i].y.toFixed(1)}`;
  }

  // dip markers
  const dips = points.filter((_, i) => {
    const t = i / (n - 1);
    return [0.22, 0.50, 0.78].some(c => Math.abs(t - c) < 0.012);
  });

  svg.innerHTML = `
    <defs>
      <linearGradient id="fade" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${planet}" stop-opacity="0.25"/>
        <stop offset="100%" stop-color="${planet}" stop-opacity="0"/>
      </linearGradient>
    </defs>
    <path d="${d} L ${w} ${h} L 0 ${h} Z" fill="url(#fade)" />
    <path d="${d}" fill="none" stroke="${planet}" stroke-width="2" stroke-linejoin="round" />
    ${dips.map(p => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" fill="${danger}" />`).join('')}
  `;
}

drawCurve();
