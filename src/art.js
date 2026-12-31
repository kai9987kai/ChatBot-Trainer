/* Parametric studio mark and projected point surface. No image requests. */
function mark() {
  return Array.from(
    { length: 12 },
    (_, i) =>
      '<path transform="rotate(' + i * 30 + ')" fill="currentColor" d="M-1 -19 Q1 -20 4 -18 L2 -6 L-1 -5Z"/>',
  ).join('');
}
function drawKnot() {
  const canvas = document.getElementById('knot'),
    ctx = canvas.getContext('2d');
  const { cos, sin, PI } = Math,
    dark = document.documentElement.classList.contains('dark');
  ctx.clearRect(0, 0, 1080, 630);
  const points = [];
  let x1 = Infinity,
    x2 = -Infinity,
    y1 = Infinity,
    y2 = -Infinity;
  // A rippled toroidal envelope. The azimuthal twist aligns the point rows
  // with its folds. Depth sorting keeps the near folds crisp.
  for (let i = 0; i < 216; i++) {
    const u = (2 * PI * i) / 216;
    for (let j = 0; j < 86; j++) {
      const v = (2 * PI * j) / 86 + u * 2 + 0.36 * sin(3 * u),
        r = 0.8 + 0.16 * cos(3 * u - 0.6);
      const R = 1.57 + 0.31 * sin(3 * u - 0.7) + r * cos(v);
      const a = R * cos(u),
        b = R * sin(u),
        z = r * sin(v) + 0.8 * cos(3 * u + 0.48);
      const c = b * 0.71 - z * 0.704,
        d = b * 0.704 + z * 0.71;
      const x = (0.95 * a + 0.31 * c) * (1 + 0.035 * d),
        y = (-0.31 * a + 0.95 * c) * (1 + 0.035 * d);
      const light = 0.5 + 0.27 * (-0.6 * cos(v) * cos(u) - 0.6 * cos(v) * sin(u) + 0.5 * sin(v)) - 0.07 * y;
      points.push({ x, y, d, light, v, u });
      x1 = Math.min(x1, x);
      x2 = Math.max(x2, x);
      y1 = Math.min(y1, y);
      y2 = Math.max(y2, y);
    }
  }
  const scale = Math.min(786 / (x2 - x1), 564 / (y2 - y1));
  ctx.save();
  ctx.translate(540, 315);
  const glow = ctx.createRadialGradient(0, 0, 20, 0, 0, 313);
  glow.addColorStop(0, dark ? '#ff865817' : '#ff99570d');
  glow.addColorStop(0.56, dark ? '#f9865814' : '#ffc09722');
  glow.addColorStop(1, '#ff974400');
  ctx.fillStyle = glow;
  ctx.fillRect(-540, -315, 1080, 630);
  points.sort((a, b) => a.d - b.d);
  for (const { x, y, d, light, v } of points) {
    const X = (x - (x1 + x2) / 2) * scale,
      Y = (y - (y1 + y2) / 2) * scale;
    const l = Math.max(0, Math.min(1, light));
    const radius = 2.15 + 0.35 * d + 0.31 * cos(2 * v);
    const hue = 8 + 19 * l + 1.6 * d;
    const fill = dark ? 56 + 23 * l : 42 + 22 * l;
    ctx.fillStyle = 'hsla(' + hue + ',97%,' + fill + '%,' + (0.72 + 0.08 * d) + ')';
    ctx.beginPath();
    ctx.arc(X, Y, radius, 0, 2 * PI);
    ctx.fill();
  }
  ctx.restore();
}
