import { expect, test, type Page } from '@playwright/test';

test.beforeEach(async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
});

async function mockMediaPlayback(page: Page, rejectFirst = false) {
  await page.addInitScript(({ shouldRejectFirst }) => {
    (window as typeof window & { __mediaPlayCalls: number }).__mediaPlayCalls = 0;
    Object.defineProperty(HTMLMediaElement.prototype, 'play', {
      configurable: true,
      value() {
        const state = window as typeof window & { __mediaPlayCalls: number };
        state.__mediaPlayCalls += 1;
        if (shouldRejectFirst && state.__mediaPlayCalls === 1) {
          return Promise.reject(new DOMException('Autoplay blocked', 'NotAllowedError'));
        }
        this.dispatchEvent(new Event('play'));
        return Promise.resolve();
      },
    });
    Object.defineProperty(HTMLMediaElement.prototype, 'pause', {
      configurable: true,
      value() {
        this.dispatchEvent(new Event('pause'));
      },
    });
  }, { shouldRejectFirst: rejectFirst });
}

async function mockLowFrequencyAudioContext(page: Page) {
  await page.addInitScript(() => {
    type FakeAudioState = {
      analyserReads: number;
      contextCreates: number;
      mediaSourceCreates: number;
    };

    const state: FakeAudioState = {
      analyserReads: 0,
      contextCreates: 0,
      mediaSourceCreates: 0,
    };
    (window as typeof window & { __fakeAudioState: FakeAudioState }).__fakeAudioState = state;

    class FakeMediaSource {
      connect<T>(target: T) {
        return target;
      }

      disconnect() {}
    }

    class FakeAnalyser {
      fftSize = 1024;
      smoothingTimeConstant = 0;
      minDecibels = -100;
      maxDecibels = -30;
      readonly frequencyBinCount = 512;

      connect<T>(target: T) {
        return target;
      }

      getByteFrequencyData(data: Uint8Array) {
        state.analyserReads += 1;
        data.fill(0);
        const binWidth = 44_100 / this.fftSize;
        const firstBin = Math.ceil(45 / binWidth);
        const lastBin = Math.floor(220 / binWidth);
        for (let index = firstBin; index <= lastBin; index += 1) data[index] = 255;
      }
    }

    class FakeAudioContext {
      state: AudioContextState = 'running';
      readonly sampleRate = 44_100;
      readonly destination = {};
      onstatechange: ((event: Event) => void) | null = null;

      constructor() {
        state.contextCreates += 1;
      }

      createMediaElementSource() {
        state.mediaSourceCreates += 1;
        return new FakeMediaSource();
      }

      createAnalyser() {
        return new FakeAnalyser();
      }

      async resume() {
        this.state = 'running';
      }
    }

    Object.defineProperty(window, 'AudioContext', {
      configurable: true,
      value: FakeAudioContext,
    });
  });
}

const readHeroProgress = (page: Page) => page.locator('[data-hero-sequence]').evaluate((sequence) => (
  Number.parseFloat(getComputedStyle(sequence).getPropertyValue('--hero-progress'))
));

test('one dark hero flows straight into the night content with no daylit band', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('html')).toHaveAttribute('lang', 'en');
  await expect(page.locator('[data-hero-sequence]')).toHaveCount(1);
  await expect(page.locator('.hero-media')).toHaveCount(1);
  await expect(page.locator('#overview-deck')).toHaveCount(0);
  await expect(page.getByTestId('audio-orb')).toBeInViewport();
  await expect(page.locator('.content-stage')).toHaveCSS('background-color', 'rgb(2, 3, 28)');
  await expect.poll(() => readHeroProgress(page)).toBeCloseTo(0, 2);

  await page.evaluate(() => {
    document.documentElement.style.scrollBehavior = 'auto';
    scrollTo(0, document.querySelector<HTMLElement>('[data-hero-sequence]')!.offsetHeight);
  });
  await expect.poll(() => readHeroProgress(page)).toBeGreaterThan(0.9);
});

test('the hero library button opens the course drawer', async ({ page }) => {
  await page.goto('/');
  const disclosure = page.locator('[data-library-disclosure]');
  await expect(disclosure).not.toHaveAttribute('open', '');
  await page.getByTestId('hero-library-link').click();
  await expect(disclosure).toHaveAttribute('open', '');
  await expect(page.locator('[data-resource-search]')).toBeVisible();
});

test('navigation highlight returns to Home after scrolling back to the starry scene', async ({ page }) => {
  await page.goto('/');
  await page.evaluate(() => {
    document.documentElement.style.scrollBehavior = 'auto';
    const library = document.querySelector<HTMLElement>('#library')!;
    scrollTo(0, library.getBoundingClientRect().top + scrollY);
  });
  await expect(page.locator('[data-nav-link="library"]')).toHaveClass(/active/);

  await page.evaluate(() => scrollTo(0, 0));
  await expect(page.locator('[data-nav-link="home"]')).toHaveClass(/active/);
  await expect(page.locator('[data-nav-link="library"]')).not.toHaveClass(/active/);
});

test('attempts audible autoplay immediately at the saved volume', async ({ page }) => {
  await mockMediaPlayback(page);
  await page.goto('/');
  await expect.poll(() => page.evaluate(() => (window as typeof window & { __mediaPlayCalls: number }).__mediaPlayCalls)).toBeGreaterThanOrEqual(1);
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'playing');
  await expect(page.locator('#background-music')).toHaveAttribute('autoplay', '');
  await expect(page.locator('#background-music')).toHaveAttribute('preload', 'auto');
  await expect.poll(() => page.locator('#background-music').evaluate((audio) => (audio as HTMLAudioElement).volume)).toBeCloseTo(0.25, 2);
});

test('low frequencies drive a smooth ring waveform through a single media-element source', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await mockMediaPlayback(page);
  await mockLowFrequencyAudioContext(page);
  await page.goto('/');

  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'playing');
  await expect(page.locator('.entry-orb')).toHaveAttribute('data-audio-state', 'active');
  await expect(page.locator('[data-audio-wave-line]')).toHaveAttribute('d', /Q/);
  await expect.poll(() => page.locator('[data-audio-wave-line]').evaluate((wave) => (
    Number.parseFloat(wave.getAttribute('data-wave-deviation') ?? '0')
  ))).toBeGreaterThan(0.5);
  await expect.poll(() => page.evaluate(() => (
    (window as typeof window & { __fakeAudioState: { mediaSourceCreates: number } }).__fakeAudioState.mediaSourceCreates
  ))).toBe(1);

  await page.getByTestId('music-toggle').click();
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'paused');
  await expect.poll(() => page.locator('[data-audio-wave-line]').evaluate((wave) => (
    Number.parseFloat(wave.getAttribute('data-wave-deviation') ?? '0')
  )), { timeout: 3000 }).toBeLessThan(0.08);
  await page.getByTestId('music-toggle').click();
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'playing');
  await expect.poll(() => page.evaluate(() => (
    (window as typeof window & { __fakeAudioState: { mediaSourceCreates: number } }).__fakeAudioState.mediaSourceCreates
  ))).toBe(1);
});

test('retries blocked autoplay on the first click anywhere in the hero', async ({ page }) => {
  await mockMediaPlayback(page, true);
  await page.goto('/');
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'blocked');
  await expect.poll(() => page.evaluate(() => (window as typeof window & { __mediaPlayCalls: number }).__mediaPlayCalls)).toBe(1);

  await page.locator('#hero-title').click();
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'playing');
  await expect.poll(() => page.evaluate(() => (window as typeof window & { __mediaPlayCalls: number }).__mediaPlayCalls)).toBe(2);
});

test('a touch gesture unlocks music', async ({ page }) => {
  await mockMediaPlayback(page, true);
  await page.goto('/');
  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'blocked');

  await page.locator('body').dispatchEvent('touchend');

  await expect(page.getByTestId('music-toggle')).toHaveAttribute('data-state', 'playing');
  await expect.poll(() => page.evaluate(() => (
    (window as typeof window & { __mediaPlayCalls: number }).__mediaPlayCalls
  ))).toBe(2);
  await expect.poll(() => readHeroProgress(page)).toBeCloseTo(0, 2);
});

test('uses the supplied account avatar instead of the hero background', async ({ page }) => {
  await page.goto('/');
  const avatar = page.getByTestId('profile-avatar');
  await expect(avatar).toHaveAttribute('alt', "Kanzaler's avatar");
  await avatar.scrollIntoViewIfNeeded();
  await expect.poll(() => avatar.evaluate((image: HTMLImageElement) => image.complete && image.naturalWidth > 0)).toBe(true);
  const result = await avatar.evaluate((image: HTMLImageElement) => ({
    loaded: image.complete && image.naturalWidth > 0,
    src: image.currentSrc,
    heroSrc: document.querySelector<HTMLImageElement>('.hero-media img')?.currentSrc,
  }));
  expect(result.loaded).toBe(true);
  expect(result.src).toContain('avatar');
  expect(result.src).not.toBe(result.heroSrc);
});

test('shows petals and meteors before any click when motion is allowed', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.goto('/');
  await expect(page.locator('.petal-layer i')).toHaveCount(26);
  await expect(page.locator('.petal-layer')).toHaveCSS('opacity', '0.88');
  await expect.poll(
    () => page.locator('#meteor-layer').getAttribute('data-spawn-count').then((value) => Number(value ?? 0)),
    { timeout: 5000 },
  ).toBeGreaterThan(0);
});

test('reduces ambient motion without disabling scrolling', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('.star-field')).toHaveCSS('display', 'none');
  await expect(page.locator('.meteor-layer')).toHaveCSS('display', 'none');
  await expect(page.locator('.petal-layer')).toHaveCSS('display', 'none');
  expect(await page.evaluate(() => document.documentElement.scrollHeight)).toBeGreaterThan(await page.evaluate(() => innerHeight));
});

test('switches to Chinese and remembers the locale', async ({ page }) => {
  await page.goto('/');
  await page.getByTestId('locale-toggle').click();
  await expect(page.locator('html')).toHaveAttribute('lang', 'zh-CN');
  await expect(page.locator('.entry-tagline .lang-copy--zh')).toBeVisible();
  await expect(page.locator('.entry-tagline .lang-copy--en')).toBeHidden();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('lang', 'zh-CN');
  await expect(page.locator('#hero-title')).toContainText('Kanzaler');
});

test('placeholder cards never expose fake links', async ({ page }) => {
  await page.goto('/');
  const placeholders = page.locator('[data-placeholder="true"]');
  await expect(placeholders).toHaveCount(1);
  await expect(placeholders.locator('a')).toHaveCount(0);
});

test('projects section links to the live policy sandbox and its source', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('[data-nav-link="projects"]')).toHaveAttribute('href', '#projects');

  const card = page.locator('#projects [data-project="policy-sandbox"]');
  await expect(card).toHaveCount(1);
  await expect(card).not.toHaveAttribute('data-placeholder', 'true');

  const open = card.locator('a.project-link--primary');
  await expect(open).toHaveAttribute('href', 'https://kanzaler123.github.io/financial-ABM/');
  await expect(open).toHaveAttribute('target', '_blank');
  await expect(open).toHaveAttribute('rel', /noreferrer/);
  await expect(card.locator('a[href="https://github.com/kanzaler123/financial-ABM"]')).toHaveCount(1);

  await page.getByTestId('locale-toggle').click();
  await expect(card.locator('h3')).toContainText('漂绿政策沙盘');
});

test('course resources are grouped, searchable, and directly downloadable', async ({ page }) => {
  await page.goto('/');
  await expect(page.locator('[data-course-tab]')).toHaveCount(15);
  await expect(page.locator('[data-resource-file]')).toHaveCount(562);

  const disclosure = page.locator('[data-library-disclosure]');
  await expect(disclosure).not.toHaveAttribute('open', '');
  await expect(page.locator('[data-resource-search]')).toBeHidden();
  await page.locator('[data-library-summary]').click();
  await expect(disclosure).toHaveAttribute('open', '');

  const search = page.locator('[data-resource-search]');
  await search.fill('Computer Systems');
  await expect(page.locator('[data-course-panel]:visible')).toHaveCount(1);
  await expect(page.locator('[data-resource-file]:visible').first()).toBeVisible();

  const download = page.locator('[data-resource-file]:visible .file-download').first();
  await expect(download).toHaveAttribute('href', /github\.com\/kanzaler123\/fdu-course-resources\/raw\/refs\/heads\/main\//);

  await page.getByTestId('locale-toggle').click();
  await expect(search).toHaveAttribute('placeholder', '搜索文件、课程或格式…');

  await page.locator('[data-library-summary]').click();
  await expect(disclosure).not.toHaveAttribute('open', '');
  await page.getByTestId('hero-library-link').evaluate((link: HTMLAnchorElement) => link.click());
  await expect(disclosure).toHaveAttribute('open', '');
});

test('long course names stay inside their course tab', async ({ page }) => {
  await page.setViewportSize({ width: 700, height: 900 });
  await page.goto('/');
  await page.locator('[data-library-summary]').click();

  const firstTab = page.locator('[data-course-tab]').first();
  await firstTab.locator('.lang-copy--en').evaluate((label) => {
    label.textContent = '2025入党积极分子考试题库发展对象结业考试真题电子版';
  });

  const dimensions = await firstTab.evaluate((tab) => ({
    clientWidth: tab.clientWidth,
    scrollWidth: tab.scrollWidth,
  }));
  expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
});

test('has no horizontal page overflow', async ({ page }) => {
  await page.goto('/');
  for (const viewport of [
    { width: 375, height: 812 },
    { width: 768, height: 1024 },
    { width: 1440, height: 900 },
    { width: 1672, height: 941 },
  ]) {
    await page.setViewportSize(viewport);
    const dimensions = await page.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    }));
    expect(dimensions.scrollWidth).toBeLessThanOrEqual(dimensions.clientWidth);
  }
});

test('mobile navigation opens and closes accessibly', async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== 'mobile');
  await page.goto('/');
  const menu = page.getByTestId('menu-toggle');
  await menu.click();
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  await page.getByRole('link', { name: /^library$/i }).click();
  await expect(menu).toHaveAttribute('aria-expanded', 'false');
});

test('Notes & Reading opens the in-site 6-stage dark DAG map', async ({ page }) => {
  await page.goto('/');
  const notesLink = page.getByTestId('writing-notes-link');
  await expect(notesLink).toHaveAttribute('href', '/notes/');
  await expect(notesLink).not.toHaveAttribute('target', '_blank');

  await notesLink.click();
  await expect(page).toHaveURL(/\/notes\/$/);
  await expect(page.locator('.dag-track-tab')).toHaveCount(6);
  await expect(page.locator('[data-dag-slot]')).toHaveCount(7);
  await expect(page.locator('[data-dag-slot][data-tier="muted"]')).toHaveCount(0);
  await expect(page.locator('.dag-edge').first()).toHaveAttribute('d', /^M /);

  await page.locator('.dag-track-tab[href="/notes/03-ai-infra-basics/"]').click();
  await expect(page).toHaveURL(/\/notes\/03-ai-infra-basics\/$/);
  await expect(page.locator('[data-dag-slot]')).toHaveCount(7);
});

test('Note detail pages render KaTeX, Mermaid diagrams, interactive simulators, and lab tabs', async ({ page }) => {
  await page.goto('/notes/03-ai-infra-basics/roofline-arithmetic/');
  await expect(page.locator('.note-tab')).toHaveCount(2);
  await expect(page.locator('.katex-display').first()).toBeVisible();
  await expect(page.locator('.mermaid-frame svg').first()).toBeVisible({ timeout: 20000 });
  await expect(page.locator('.note-widget-slot .widget-card')).toBeVisible();

  await page.locator('.note-widget-slot [data-preset="h100_fp8"]').click();
  await expect(page.locator('.note-widget-slot [data-out="peak"]')).toContainText('1979');

  const dims = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    clientWidth: document.documentElement.clientWidth,
  }));
  expect(dims.scrollWidth).toBeLessThanOrEqual(dims.clientWidth);
});
