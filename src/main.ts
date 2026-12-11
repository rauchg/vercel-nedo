import { STORE_PRODUCTS } from './lib/products.ts';
import { VercelClothStoreEngine } from './lib/clothStoreEngine.ts';

const canvas = document.getElementById('cloth-canvas') as HTMLCanvasElement;
const gridEl = document.getElementById('product-grid') as HTMLElement;
const brandResetBtn = document.getElementById('brand-reset') as HTMLButtonElement;
const fallbackOverlay = document.getElementById('fallback-overlay') as HTMLElement;
const fallbackMessage = document.getElementById('fallback-message') as HTMLElement;

const slotMap = new Map<string, HTMLElement>();
const existingSlots = Array.from(gridEl.querySelectorAll<HTMLElement>('.product-slot'));

STORE_PRODUCTS.forEach((product, idx) => {
  // Reuse the pre-rendered slot and placeholder from index.html so nothing shifts on hydration
  let slot = existingSlots[idx];
  if (!slot) {
    slot = document.createElement('article');
    slot.className = 'product-slot';
    const placeholder = document.createElement('div');
    placeholder.className = 'slot-placeholder';
    placeholder.setAttribute('aria-hidden', 'true');
    slot.appendChild(placeholder);
    gridEl.appendChild(slot);
  }
  slot.dataset.productId = product.id;

  const caption = document.createElement('a');
  caption.className = 'product-caption';
  caption.href = 'https://vercel.shop';
  caption.target = '_blank';
  caption.rel = 'noopener noreferrer';

  const nameEl = document.createElement('span');
  nameEl.className = 'product-name';
  nameEl.textContent = product.name;

  const priceGroup = document.createElement('span');
  priceGroup.className = 'product-price-group';

  const priceEl = document.createElement('span');
  priceEl.className = 'product-price';
  priceEl.textContent = product.price;
  priceGroup.appendChild(priceEl);

  if (product.compareAt) {
    const compareEl = document.createElement('span');
    compareEl.className = 'product-compare';
    compareEl.textContent = product.compareAt;
    priceGroup.appendChild(compareEl);
  }

  caption.append(nameEl, priceGroup);
  slot.appendChild(caption);
  slotMap.set(product.id, slot);
});

function showFallback(message: string): void {
  document.body.classList.add('is-ready');
  fallbackMessage.textContent = message;
  fallbackOverlay.classList.remove('hidden');
}

const engine = new VercelClothStoreEngine(canvas, gridEl, slotMap, {
  onReady() {
    document.body.classList.add('is-ready');
  },
  onFallback: showFallback,
});

brandResetBtn.addEventListener('click', () => {
  engine.resetAllGarments();
});

window.addEventListener('beforeunload', () => {
  engine.dispose();
});

const startEngine = (): void => {
  engine.init().catch((err) => {
    console.error('WebGPU initialization failed:', err);
    const detail =
      err instanceof Error ? err.message.split('\n')[0].trim().slice(0, 120) : '';
    showFallback(
      detail
        ? `Unable to initialize WebGPU cloth simulation (${detail}).`
        : 'Unable to initialize WebGPU cloth simulation in this browser.',
    );
  });
};

// Wait for stylesheets and initial layout so DOM slot rects are final before placing 3D garments
if (document.readyState === 'complete') {
  startEngine();
} else {
  window.addEventListener('load', startEngine, { once: true });
}
