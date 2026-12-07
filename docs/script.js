const slider = document.querySelector('#tau');
const output = document.querySelector('#tau-output');
function updateHandoff() {
  const tau = Number(slider.value);
  const initial = 100 * Math.exp(-tau);
  output.textContent = tau.toFixed(1);
  document.querySelector('#euler-true').style.width = `${100 - initial}%`;
  document.querySelector('#euler-initial').style.width = `${initial}%`;
  document.querySelector('#lag-initial').style.width = `${initial}%`;
  document.querySelector('#lag-true').style.width = `${100 - initial}%`;
}
slider.addEventListener('input', updateHandoff);
updateHandoff();
document.querySelector('#copy-bib').addEventListener('click', async event => {
  try {
    await navigator.clipboard.writeText(document.querySelector('#bibtex').textContent);
    event.currentTarget.textContent = 'Copied';
    setTimeout(() => { event.currentTarget.textContent = 'Copy citation'; }, 2000);
  } catch (_) {
    event.currentTarget.textContent = 'Select citation below to copy';
  }
});

// A numerical illustration of the paper's closed-form composition. The
// two toy fields define genuine flow maps, rather than arbitrary arrows.
const trajectoryPlot = document.querySelector('#trajectory-plot');
const trajectorySlider = document.querySelector('#trajectory-tau');
const trajectoryOutput = document.querySelector('#trajectory-tau-value');
const trajectoryCaption = document.querySelector('#trajectory-caption');
const svgNS = 'http://www.w3.org/2000/svg';
const graph = { left: 72, right: 782, top: 32, bottom: 344, ymin: -1.5, ymax: 1.5 };
const px = t => graph.left + t * (graph.right - graph.left);
const py = y => graph.bottom - (y - graph.ymin) / (graph.ymax - graph.ymin) * (graph.bottom - graph.top);
const trueVelocity = (t, y) => 0.48 * Math.sin(2 * Math.PI * t) + 0.28 * y;
const initialVelocity = (t, y) => 0.53 * Math.cos(2 * Math.PI * t + 0.45) - 0.3 * y;
const svgNode = (tag, attrs, parent = trajectoryPlot) => {
  const el = document.createElementNS(svgNS, tag);
  Object.entries(attrs).forEach(([key, value]) => el.setAttribute(key, value));
  parent.appendChild(el);
  return el;
};
const plotText = (x, y, text, attrs = {}) => {
  const el = svgNode('text', { x, y, fill: '#637188', 'font-size': 14, ...attrs });
  el.textContent = text;
};
function integrateVelocity(velocity, start, end, startY) {
  const steps = Math.max(1, Math.ceil((end - start) * 150));
  const h = (end - start) / steps;
  let y = startY;
  const points = [[start, y]];
  for (let i = 0; i < steps; i++) {
    const t = start + i * h;
    const k1 = velocity(t, y), k2 = velocity(t + h / 2, y + h * k1 / 2);
    const k3 = velocity(t + h / 2, y + h * k2 / 2), k4 = velocity(t + h, y + h * k3);
    y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
    points.push([start + (i + 1) * h, y]);
  }
  return points;
}
function trajectoryPath(points, color) {
  svgNode('path', { d: points.map(([t, y], i) => `${i ? 'L' : 'M'} ${px(t)} ${py(y)}`).join(' '), fill: 'none', stroke: '#fff', 'stroke-width': 9, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
  svgNode('path', { d: points.map(([t, y], i) => `${i ? 'L' : 'M'} ${px(t)} ${py(y)}`).join(' '), fill: 'none', stroke: color, 'stroke-width': 5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' });
}
function renderTrajectory() {
  const tau = Number(trajectorySlider.value);
  const mode = document.querySelector('input[name="composition"]:checked').value;
  const split = mode === 'eulerian' ? 1 - Math.exp(-tau) : Math.exp(-tau);
  const first = mode === 'eulerian' ? trueVelocity : initialVelocity;
  const second = mode === 'eulerian' ? initialVelocity : trueVelocity;
  const firstColor = mode === 'eulerian' ? '#16867e' : '#ed9a55';
  const secondColor = mode === 'eulerian' ? '#ed9a55' : '#16867e';
  const firstPoints = integrateVelocity(first, 0, split, 0.15);
  const handoffY = firstPoints[firstPoints.length - 1][1];
  const secondPoints = integrateVelocity(second, split, 1, handoffY);
  trajectoryOutput.textContent = tau.toFixed(2);
  trajectoryPlot.replaceChildren();
  const title = svgNode('title', { id: 'trajectory-plot-title' });
  title.textContent = 'Flow trajectories and velocity fields';
  const description = svgNode('desc', { id: 'trajectory-plot-desc' });
  description.textContent = 'A toy one-dimensional trajectory follows the true and initial velocity fields, with a hand-off that moves as optimization time changes.';
  const defs = svgNode('defs', {});
  [['true-arrow', '#16867e'], ['initial-arrow', '#ed9a55']].forEach(([id, color]) => {
    const marker = svgNode('marker', { id, markerWidth: 6, markerHeight: 6, refX: 5, refY: 3, orient: 'auto', markerUnits: 'strokeWidth' }, defs);
    svgNode('path', { d: 'M 0 0 L 6 3 L 0 6 Z', fill: color }, marker);
  });
  for (let i = 0; i <= 5; i++) {
    const t = i / 5;
    svgNode('line', { x1: px(t), y1: graph.top, x2: px(t), y2: graph.bottom, stroke: '#e3e9ed' });
    plotText(px(t), graph.bottom + 25, t.toFixed(1), { 'text-anchor': 'middle' });
  }
  for (let y = -1; y <= 1; y += 0.5) {
    svgNode('line', { x1: graph.left, y1: py(y), x2: graph.right, y2: py(y), stroke: '#e3e9ed' });
    plotText(graph.left - 12, py(y) + 5, y.toFixed(1), { 'text-anchor': 'end' });
  }
  for (let t = 0.06; t < 1; t += 0.1) {
    for (let y = -1.2; y <= 1.21; y += 0.4) {
      // Paired, lightly colored arrows show both fields at each location.
      [[trueVelocity, '#16867e', 'true-arrow', -4], [initialVelocity, '#ed9a55', 'initial-arrow', 4]].forEach(([v, color, marker, offset]) => {
        const dx = 0.036, dy = v(t, y) * dx;
        svgNode('line', { x1: px(t - dx / 2), y1: py(y - dy / 2) + offset, x2: px(t + dx / 2), y2: py(y + dy / 2) + offset, stroke: color, 'stroke-width': 1.25, opacity: 0.37, 'marker-end': `url(#${marker})` });
      });
    }
  }
  svgNode('line', { x1: px(split), y1: graph.top, x2: px(split), y2: graph.bottom, stroke: '#59677a', 'stroke-width': 1.5, 'stroke-dasharray': '5 5', opacity: 0.65 });
  trajectoryPath(firstPoints, firstColor);
  trajectoryPath(secondPoints, secondColor);
  svgNode('circle', { cx: px(0), cy: py(0.15), r: 5, fill: '#17233e', stroke: 'white', 'stroke-width': 2 });
  svgNode('circle', { cx: px(split), cy: py(handoffY), r: 7, fill: '#17233e', stroke: 'white', 'stroke-width': 3 });
  svgNode('circle', { cx: px(1), cy: py(secondPoints[secondPoints.length - 1][1]), r: 5, fill: '#17233e', stroke: 'white', 'stroke-width': 2 });
  plotText((graph.left + graph.right) / 2, 397, 'Physical time (t = 0 → u = 1)', { 'text-anchor': 'middle', 'font-weight': 600 });
  plotText(17, (graph.top + graph.bottom) / 2, 'Data x', { transform: `rotate(-90 17 ${(graph.top + graph.bottom) / 2})`, 'text-anchor': 'middle', 'font-weight': 600 });
  trajectoryCaption.innerHTML = `<strong>${mode === 'eulerian' ? 'Eulerian' : 'Lagrangian'}:</strong> hand-off at physical time <strong>${split.toFixed(2)}</strong>. ${mode === 'eulerian' ? 'The true flow acts first, then the initial map.' : 'The initial map acts first, then the true flow.'}`;
}
trajectorySlider.addEventListener('input', renderTrajectory);
document.querySelectorAll('input[name="composition"]').forEach(input => input.addEventListener('change', renderTrajectory));
renderTrajectory();
