import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

export interface ClusterNode {
  slug: string;
  title: string;
  summary: string;
  tags: string[];
  date: string;
  wordCount: number;
  x: number;
  y: number;
  z: number;
  neighbors: number[];
}

interface InitOptions {
  container: HTMLElement;
  data: ClusterNode[];
  onOpen?: (node: ClusterNode) => void;
}

export interface ClusterInstance {
  setActive(active: boolean): void;
  destroy(): void;
}

/** CSS pixels per rendered pixel — the size of one "screen pixel". */
const PIXEL = 3;

/**
 * Sphere colours run along the layout's principal axis, so neighbouring
 * (semantically similar) articles share a hue without imposing categories.
 */
const PALETTE = ['#3B5F95', '#4A8A8C', '#7D9A58', '#C99E3A'];

const SPHERE_VERTEX = /* glsl */ `
  attribute float size;
  attribute float heat;
  attribute vec3 tint;
  uniform float uScale;
  varying float vHeat;
  varying vec3 vTint;

  void main() {
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = max(3.0, floor(size * (1.0 + heat * 0.3) * uScale / -mv.z + 0.5));
    vHeat = heat;
    vTint = tint;
  }
`;

// Ordered (Bayer 4x4) dither between three tones of each sphere's tint.
const SPHERE_FRAGMENT = /* glsl */ `
  uniform vec3 uInk;
  uniform vec3 uScreen;
  varying float vHeat;
  varying vec3 vTint;

  float bayer2(vec2 a) { a = floor(a); return fract(dot(a, vec2(0.5, a.y * 0.75))); }
  float bayer4(vec2 a) { return bayer2(0.5 * a) * 0.25 + bayer2(a); }

  void main() {
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(p, p);
    if (r2 > 1.0) discard;

    vec3 n = vec3(p.x, -p.y, sqrt(1.0 - r2));
    float light = dot(n, normalize(vec3(-0.55, 0.65, 0.55)));
    float t = clamp(light * 0.7 + 0.3, 0.0, 1.0);

    float d = bayer4(gl_FragCoord.xy);
    float level = clamp(floor(t * 2.0 + 0.5 + (d - 0.5) * 0.7), 0.0, 2.0);

    vec3 shade = mix(uInk, vTint, 0.45 - vHeat * 0.25);
    vec3 lit = vTint;
    vec3 high = mix(vTint, uScreen, 0.28);
    vec3 color = level < 0.5 ? shade : (level < 1.5 ? lit : high);

    gl_FragColor = vec4(color, 1.0);
  }
`;

const DOT_VERTEX = /* glsl */ `
  void main() {
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = 1.0;
  }
`;

const DOT_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  void main() { gl_FragColor = vec4(uColor, 1.0); }
`;

const token = (name: string, fallback: string) =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;

/** A THREE.Color whose components hold the sRGB values of `hex` as written. */
const srgb = (hex: string) => new THREE.Color(hex).convertLinearToSRGB();

function paletteAt(t: number): THREE.Color {
  const scaled = Math.min(Math.max(t, 0), 1) * (PALETTE.length - 1);
  const i = Math.min(Math.floor(scaled), PALETTE.length - 2);
  return srgb(PALETTE[i]).lerp(srgb(PALETTE[i + 1]), scaled - i);
}

export function initCluster({ container, data, onOpen }: InitOptions): ClusterInstance {
  const colors = {
    ink: srgb(token('--cloud-ink', '#2A2620')),
    line: srgb(token('--cloud-line', '#DDD4C6')),
    dust: srgb(token('--cloud-dust', '#CDC2B0')),
    screen: srgb(token('--home', '#F6F1E8')),
  };

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 50);
  camera.position.set(2.45, 0.85, 2.45);

  const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, powerPreference: 'low-power' });
  renderer.setClearColor(0x000000, 0);
  // Colours are already sRGB values; write them straight through.
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  renderer.domElement.className = 'cloud-canvas';
  container.appendChild(renderer.domElement);

  const labelLayer = document.createElement('div');
  labelLayer.className = 'cloud-labels';
  labelLayer.setAttribute('aria-hidden', 'true');
  container.appendChild(labelLayer);

  const card = document.createElement('div');
  card.className = 'cloud-card hover-card';
  card.setAttribute('role', 'status');
  card.hidden = true;
  container.appendChild(card);

  // Centre the layout and scale it to a unit radius so framing is stable.
  const centre = data
    .reduce((c, d) => c.add(new THREE.Vector3(d.x, d.y, d.z)), new THREE.Vector3())
    .divideScalar(Math.max(data.length, 1));
  const radius = Math.max(1e-6, ...data.map((d) => Math.hypot(d.x - centre.x, d.y - centre.y, d.z - centre.z)));
  data = data.map((d) => ({
    ...d,
    x: (d.x - centre.x) / radius,
    y: (d.y - centre.y) / radius,
    z: (d.z - centre.z) / radius,
  }));

  // ── Spheres ───────────────────────────────────────────────────────────
  const wordCounts = data.map((d) => d.wordCount);
  const minWc = Math.min(...wordCounts);
  const maxWc = Math.max(...wordCounts);
  const sizeFor = (wc: number) =>
    maxWc === minWc ? 0.085 : 0.065 + Math.sqrt((wc - minWc) / (maxWc - minWc)) * 0.04;

  const xs = data.map((d) => d.x);
  const minX = Math.min(...xs);
  const spanX = Math.max(Math.max(...xs) - minX, 1e-6);

  const positions = new Float32Array(data.length * 3);
  const sizes = new Float32Array(data.length);
  const heats = new Float32Array(data.length);
  const tints = new Float32Array(data.length * 3);
  const tintCss: string[] = [];
  data.forEach((d, i) => {
    positions.set([d.x, d.y, d.z], i * 3);
    sizes[i] = sizeFor(d.wordCount);
    const tint = paletteAt((d.x - minX) / spanX);
    tints.set([tint.r, tint.g, tint.b], i * 3);
    tintCss.push(`rgb(${Math.round(tint.r * 255)} ${Math.round(tint.g * 255)} ${Math.round(tint.b * 255)})`);
  });

  const sphereGeometry = new THREE.BufferGeometry();
  sphereGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  sphereGeometry.setAttribute('size', new THREE.BufferAttribute(sizes, 1));
  sphereGeometry.setAttribute('tint', new THREE.BufferAttribute(tints, 3));
  const heatAttr = new THREE.BufferAttribute(heats, 1);
  sphereGeometry.setAttribute('heat', heatAttr);

  const sphereMaterial = new THREE.ShaderMaterial({
    vertexShader: SPHERE_VERTEX,
    fragmentShader: SPHERE_FRAGMENT,
    uniforms: {
      uScale: { value: 1 },
      uInk: { value: colors.ink },
      uScreen: { value: colors.screen },
    },
  });
  scene.add(new THREE.Points(sphereGeometry, sphereMaterial));

  // ── Neighbour links (dotted) ──────────────────────────────────────────
  const linkPoints: number[] = [];
  const seen = new Set<string>();
  data.forEach((a, i) => {
    for (const j of a.neighbors) {
      const key = i < j ? `${i}:${j}` : `${j}:${i}`;
      if (seen.has(key)) continue;
      seen.add(key);
      const b = data[j];
      linkPoints.push(a.x, a.y, a.z, b.x, b.y, b.z);
    }
  });
  const linkGeometry = new THREE.BufferGeometry();
  linkGeometry.setAttribute('position', new THREE.Float32BufferAttribute(linkPoints, 3));
  const linkMaterial = new THREE.LineDashedMaterial({ color: colors.line, dashSize: 0.03, gapSize: 0.04 });
  const links = new THREE.LineSegments(linkGeometry, linkMaterial);
  links.computeLineDistances();
  scene.add(links);

  // ── Dotted floor ──────────────────────────────────────────────────────
  const floorPoints: number[] = [];
  const steps = 8;
  const extent = 1.1;
  for (let i = 0; i <= steps; i++) {
    for (let j = 0; j <= steps; j++) {
      floorPoints.push(-extent + (2 * extent * i) / steps, -1.15, -extent + (2 * extent * j) / steps);
    }
  }
  const floorGeometry = new THREE.BufferGeometry();
  floorGeometry.setAttribute('position', new THREE.Float32BufferAttribute(floorPoints, 3));
  const floorMaterial = new THREE.ShaderMaterial({
    vertexShader: DOT_VERTEX,
    fragmentShader: DOT_FRAGMENT,
    uniforms: { uColor: { value: colors.dust } },
  });
  scene.add(new THREE.Points(floorGeometry, floorMaterial));

  // ── Labels ────────────────────────────────────────────────────────────
  const labels = data.map((d) => {
    const el = document.createElement('span');
    el.className = 'cloud-label';
    el.textContent = d.title;
    labelLayer.appendChild(el);
    return el;
  });

  // ── Controls ──────────────────────────────────────────────────────────
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enablePan = false;
  controls.minDistance = 2.2;
  controls.maxDistance = 7;
  controls.rotateSpeed = 0.6;
  controls.zoomSpeed = 0.6;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.35;

  // ── Projection ────────────────────────────────────────────────────────
  let cssW = 0;
  let cssH = 0;
  const projected = data.map(() => ({ x: 0, y: 0, r: 0, depth: 0, visible: false }));
  const v = new THREE.Vector3();
  const halfFov = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));

  function project() {
    data.forEach((d, i) => {
      v.set(d.x, d.y, d.z).applyMatrix4(camera.matrixWorldInverse);
      const p = projected[i];
      p.depth = -v.z;
      v.set(d.x, d.y, d.z).project(camera);
      p.visible = v.z > -1 && v.z < 1;
      p.x = (v.x * 0.5 + 0.5) * cssW;
      p.y = (1 - (v.y * 0.5 + 0.5)) * cssH;
      p.r = (sizes[i] * (1 + heats[i] * 0.3) * cssH) / (2 * halfFov * p.depth) / 2;
    });
  }

  function pick(clientX: number, clientY: number): number {
    const rect = container.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    let best = -1;
    let bestD = Infinity;
    projected.forEach((p, i) => {
      if (!p.visible) return;
      const dist = Math.hypot(p.x - x, p.y - y);
      if (dist < Math.max(p.r + 6, 14) && dist < bestD) {
        best = i;
        bestD = dist;
      }
    });
    return best;
  }

  // ── Labels + hover card placement ─────────────────────────────────────
  const labelSizes = labels.map(() => ({ w: 0, h: 0 }));
  function measureLabels() {
    labels.forEach((el, i) => {
      labelSizes[i].w = el.offsetWidth;
      labelSizes[i].h = el.offsetHeight;
    });
  }

  let cardBox = { l: 0, t: 0, r: 0, b: 0 };

  // Nearest labels are placed first; a label that would overlap one already
  // placed (or the hover card) is hidden. The focused node shows the card.
  const placed: { l: number; t: number; r: number; b: number }[] = [];
  const labelOrder = data.map((_, i) => i);
  function placeLabels() {
    labelOrder.sort((a, b) => projected[a].depth - projected[b].depth);
    placed.length = 0;
    if (focused >= 0) placed.push(cardBox);
    for (const i of labelOrder) {
      const p = projected[i];
      const label = labels[i];
      const { w, h } = labelSizes[i];
      const flip = p.x + p.r + 8 + w > cssW - 12;
      const x = flip ? p.x - p.r - 8 - w : p.x + p.r + 8;
      const box = { l: x - 4, t: p.y - h / 2 - 3, r: x + w + 4, b: p.y + h / 2 + 3 };
      const clash = placed.some((o) => box.l < o.r && box.r > o.l && box.t < o.b && box.b > o.t);
      const show = p.visible && i !== focused && !clash;
      label.classList.toggle('is-hidden', !show);
      label.style.transform = `translate(${Math.round(x)}px, ${Math.round(p.y)}px)`;
      if (show) placed.push(box);
    }
  }

  let cardW = 0;
  let cardH = 0;
  function placeCard() {
    if (focused < 0) return;
    const p = projected[focused];
    let x = p.x + p.r + 12;
    if (x + cardW > cssW - 16) x = p.x - p.r - 12 - cardW;
    x = Math.max(16, x);
    const y = Math.min(Math.max(p.y - cardH / 2, 16), cssH - cardH - 16);
    cardBox = { l: x, t: y, r: x + cardW, b: y + cardH };
    card.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
  }

  // ── Sizing ────────────────────────────────────────────────────────────
  function resize() {
    const w = Math.max(container.clientWidth, 1);
    const h = Math.max(container.clientHeight, 1);
    if (w === cssW && h === cssH) return;
    cssW = w;
    cssH = h;
    renderer.setPixelRatio(1 / PIXEL);
    renderer.setSize(cssW, cssH);
    camera.aspect = cssW / cssH;
    // Pull back on narrow screens so the whole cloud fits.
    controls.minDistance = 2.2 * Math.max(1, 1.15 / camera.aspect);
    if (camera.position.length() < controls.minDistance) {
      camera.position.setLength(controls.minDistance * 1.35);
    }
    camera.updateProjectionMatrix();
    sphereMaterial.uniforms.uScale.value = renderer.domElement.height / (2 * halfFov);
    measureLabels();
    // Resizing clears the canvas; repaint now rather than on the next frame.
    draw();
  }

  // ── Interaction ───────────────────────────────────────────────────────
  let focused = -1;
  let dragging = false;
  let downX = 0;
  let downY = 0;
  const order = data
    .map((d, i) => ({ i, t: Date.parse(d.date) }))
    .sort((a, b) => b.t - a.t)
    .map((o) => o.i);

  function setFocus(i: number) {
    if (i === focused) return;
    focused = i;
    container.classList.toggle('is-pointing', i >= 0);
    controls.autoRotate = i < 0 && !dragging;
    if (i < 0) {
      card.hidden = true;
      return;
    }
    const d = data[i];
    const title = document.createElement('strong');
    title.style.setProperty('--tint', tintCss[i]);
    title.textContent = d.title;
    const summary = document.createElement('span');
    summary.textContent = d.summary;
    card.replaceChildren(title);
    if (summary.textContent) card.append(summary);
    card.hidden = false;
    cardW = card.offsetWidth;
    cardH = card.offsetHeight;
    placeCard();
  }

  function onPointerMove(e: PointerEvent) {
    if (!dragging) setFocus(pick(e.clientX, e.clientY));
  }
  function onPointerDown(e: PointerEvent) {
    downX = e.clientX;
    downY = e.clientY;
    dragging = true;
    controls.autoRotate = false;
  }
  function onPointerUp(e: PointerEvent) {
    dragging = false;
    if (Math.hypot(e.clientX - downX, e.clientY - downY) > 5) return;
    const hit = pick(e.clientX, e.clientY);
    if (hit >= 0) onOpen?.(data[hit]);
  }
  function onPointerLeave() {
    dragging = false;
    setFocus(-1);
  }
  function onKeyDown(e: KeyboardEvent) {
    const pos = order.indexOf(focused);
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      setFocus(order[(pos + 1) % order.length]);
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      setFocus(order[(pos - 1 + order.length) % order.length]);
    } else if (e.key === 'Enter' && focused >= 0) {
      onOpen?.(data[focused]);
    } else if (e.key === 'Escape') {
      setFocus(-1);
    } else {
      return;
    }
    e.preventDefault();
  }
  function onBlur() {
    setFocus(-1);
  }

  const canvasEl = renderer.domElement;
  canvasEl.addEventListener('pointermove', onPointerMove);
  canvasEl.addEventListener('pointerdown', onPointerDown);
  canvasEl.addEventListener('pointerup', onPointerUp);
  canvasEl.addEventListener('pointerleave', onPointerLeave);
  container.addEventListener('keydown', onKeyDown);
  container.addEventListener('blur', onBlur);

  // ── Loop ──────────────────────────────────────────────────────────────
  function draw() {
    renderer.render(scene, camera);
    project();
    placeCard();
    placeLabels();
  }

  let raf = 0;
  let active = true;

  function frame() {
    raf = active ? requestAnimationFrame(frame) : 0;
    controls.update();

    let changed = false;
    for (let i = 0; i < heats.length; i++) {
      const target = i === focused ? 1 : 0;
      const next = heats[i] + (target - heats[i]) * 0.2;
      const settled = Math.abs(target - next) < 0.01 ? target : next;
      if (settled !== heats[i]) {
        heats[i] = settled;
        changed = true;
      }
    }
    if (changed) heatAttr.needsUpdate = true;
    draw();
  }

  resize();
  const ro = new ResizeObserver(resize);
  ro.observe(container);
  document.fonts?.ready.then(measureLabels);
  frame();

  return {
    setActive(next: boolean) {
      if (next === active) return;
      active = next;
      if (active && !raf) frame();
      if (!active) setFocus(-1);
    },
    destroy() {
      active = false;
      cancelAnimationFrame(raf);
      ro.disconnect();
      canvasEl.removeEventListener('pointermove', onPointerMove);
      canvasEl.removeEventListener('pointerdown', onPointerDown);
      canvasEl.removeEventListener('pointerup', onPointerUp);
      canvasEl.removeEventListener('pointerleave', onPointerLeave);
      container.removeEventListener('keydown', onKeyDown);
      container.removeEventListener('blur', onBlur);
      controls.dispose();
      labelLayer.remove();
      card.remove();
      canvasEl.remove();
      for (const g of [sphereGeometry, linkGeometry, floorGeometry]) g.dispose();
      for (const m of [sphereMaterial, linkMaterial, floorMaterial]) m.dispose();
      renderer.dispose();
    },
  };
}

export function hasWebGL(): boolean {
  try {
    const test = document.createElement('canvas');
    return !!(window.WebGLRenderingContext && (test.getContext('webgl2') || test.getContext('webgl')));
  } catch {
    return false;
  }
}
