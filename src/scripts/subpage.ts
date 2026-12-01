const root = document.documentElement;
const body = document.body;

function getSaved(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function setSaved(key: string, value: string) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // Private browsing fallback
  }
}

// Sync EN / zh-CN locale toggle identically to homepage
const localeToggle = document.querySelector<HTMLButtonElement>('#locale-toggle');
const localeCurrent = localeToggle?.querySelector<HTMLElement>('.locale-current');
const localeNext = localeToggle?.querySelector<HTMLElement>('.locale-next');

function applyLocale(locale: 'en' | 'zh-CN') {
  root.dataset.locale = locale;
  root.lang = locale;
  setSaved('kanzaler-locale', locale);

  if (localeCurrent && localeNext && localeToggle) {
    const isEn = locale === 'en';
    localeCurrent.textContent = isEn ? 'EN' : '中';
    localeNext.textContent = isEn ? '中' : 'EN';
    localeToggle.setAttribute('aria-label', isEn ? 'Switch to Chinese' : '切换到英文');
  }
}

const initialLocale =
  root.dataset.locale === 'zh-CN' || getSaved('kanzaler-locale') === 'zh-CN' ? 'zh-CN' : 'en';
applyLocale(initialLocale);

localeToggle?.addEventListener('click', () => {
  applyLocale(root.dataset.locale === 'zh-CN' ? 'en' : 'zh-CN');
});

// Mobile menu toggle
const menuToggle = document.querySelector<HTMLButtonElement>('.menu-toggle');
const primaryNav = document.querySelector<HTMLElement>('.primary-navigation');

function closeMenu() {
  menuToggle?.setAttribute('aria-expanded', 'false');
  body.classList.remove('menu-open');
}

menuToggle?.addEventListener('click', () => {
  const nextOpen = menuToggle.getAttribute('aria-expanded') !== 'true';
  menuToggle.setAttribute('aria-expanded', String(nextOpen));
  body.classList.toggle('menu-open', nextOpen);
});

primaryNav?.querySelectorAll('a').forEach((link) => link.addEventListener('click', closeMenu));
window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') closeMenu();
});

// Header scroll backdrop tightening
const header = document.querySelector<HTMLElement>('[data-header]');
const syncHeaderScroll = () => header?.classList.toggle('is-scrolled', window.scrollY > 24);
syncHeaderScroll();
window.addEventListener('scroll', syncHeaderScroll, { passive: true });

export {};
