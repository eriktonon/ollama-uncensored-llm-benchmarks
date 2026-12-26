import { beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { App } from '../App';
import { SAMPLE_CANONICAL_BUNDLE_V2 } from '../test/fixtures';

describe('Interactive GPU & Benchmark Observatory End-to-End UI', () => {
  beforeEach(() => {
    window.history.replaceState(null, '', '/');
    window.localStorage.clear();
  });

  it('fetches ./data/benchmarks.canonical.v2.json at runtime with loading skeleton and error recovery', async () => {
    const fetchMock = vi
      .spyOn(globalThis, 'fetch')
      .mockRejectedValueOnce(new Error('HTTP 404 Not Found'))
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        statusText: 'OK',
        json: async () => SAMPLE_CANONICAL_BUNDLE_V2,
      } as Response);

    render(<App />);
    expect(
      screen.getByLabelText(/Loading canonical benchmark telemetry/i)
    ).toBeInTheDocument();

    await waitFor(() => {
      expect(
        screen.getByText(/Unable to Load Canonical Telemetry Bundle/i)
      ).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Retry Fetch/i }));

    await waitFor(() => {
      expect(
        screen.getByRole('heading', {
          level: 1,
          name: /Ollama Uncensored LLM & Multimodal GPU Observatory/i,
        })
      ).toBeInTheDocument();
    });

    fetchMock.mockRestore();
  });

  it('renders all 6 interactive modules, updates Apple Metal 0.88x sysctl helper, Cividis Matrix, Compare Drawer, and 1024x1024 A/B Lightbox', async () => {
    render(<App initialBundle={SAMPLE_CANONICAL_BUNDLE_V2} />);

    // Module 1: Switch GPU preset to Apple M4 Pro 24GB and verify 0.75x -> 0.88x sysctl command
    const gpuSelect = screen.getByLabelText(/Fits My GPU Preset/i);
    fireEvent.change(gpuSelect, { target: { value: 'mac-m4pro-24g' } });

    expect(
      screen.getByText(/sudo sysctl iogpu\.wired_limit_mb=21627/i)
    ).toBeInTheDocument();

    const wiredCheckbox = screen.getByRole('checkbox', {
      name: /Enable sysctl iogpu\.wired_limit_mb \(0\.88x\)/i,
    });
    fireEvent.click(wiredCheckbox);
    expect(window.location.search).toContain('gpu=mac-m4pro-24g');
    expect(window.location.search).toContain('metal88=1');

    // Module 2: Activate S01 Routing Preset and verify domain sync
    const presetSelect = screen.getByLabelText(/Workload Routing Preset/i);
    fireEvent.change(presetSelect, { target: { value: 'S01' } });
    expect(window.location.search).toContain('D01_SWE_CODE');

    // Module 4: Switch to 39x10 OKLCH Cividis Matrix tab & check column champion marker ▲
    const matrixTabBtn = screen.getByRole('tab', { name: /Cividis Matrix/i });
    fireEvent.click(matrixTabBtn);
    expect(
      screen.getByText(/OKLCH Cividis Perceptual Scale/i)
    ).toBeInTheDocument();
    expect(
      screen.getAllByLabelText(/Domain champion/i).length
    ).toBeGreaterThan(0);

    // Switch back to Master Leaderboard and filter via search
    fireEvent.click(screen.getByRole('tab', { name: /Master Leaderboard/i }));
    const searchInput = screen.getByPlaceholderText(/Filter models, family/i);
    fireEvent.change(searchInput, { target: { value: 'Qwen3 14B' } });
    expect(
      screen.getAllByText('Qwen3 14B Abliterated').length
    ).toBeGreaterThan(0);
    fireEvent.change(searchInput, { target: { value: '' } });

    // Module 5a: Press Compare button in header (auto-seeds Top-2 Podium models) and verify Radar chart
    const headerCompareBtn = screen.getByRole('button', {
      name: /Open model comparison drawer/i,
    });
    fireEvent.click(headerCompareBtn);
    expect(
      await screen.findByRole('dialog', {
        name: /Multi-Model Radar & Metric Delta Matrix/i,
      })
    ).toBeInTheDocument();
    fireEvent.click(
      screen.getByRole('button', { name: /Close comparison drawer/i })
    );

    // Module 5b: Open 1-Click Config modal from #1 Podium card
    const configButtons = screen.getAllByRole('button', {
      name: /1-Click Config/i,
    });
    fireEvent.click(configButtons[0]!);
    expect(
      await screen.findByRole('dialog', {
        name: /1-Click Agent & Runtime Config/i,
      })
    ).toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: /Continue\.dev/i }));
    expect(
      screen.getAllByText(/~\/\.continue\/config\.yaml/i).length
    ).toBeGreaterThan(0);
    fireEvent.click(
      screen.getByRole('button', { name: /Close configuration dialog/i })
    );

    // Verify Dark/Light theme toggle updates documentElement data-theme
    const themeToggleBtn = screen.getByRole('button', {
      name: /Switch to Light theme/i,
    });
    fireEvent.click(themeToggleBtn);
    expect(document.documentElement.getAttribute('data-theme')).toBe('light');

    // Verify "/" global shortcut focuses search input
    fireEvent.keyDown(window, { key: '/' });
    expect(document.activeElement).toBe(searchInput);
    searchInput.blur();

    // Verify "C" global shortcut opens Comparison Drawer
    fireEvent.keyDown(window, { key: 'c' });
    expect(
      await screen.findByRole('dialog', {
        name: /Multi-Model Radar & Metric Delta Matrix/i,
      })
    ).toBeInTheDocument();
    fireEvent.keyDown(window, { key: 'Escape' });

    // Module 6: Launch 1024x1024 Multimodal A/B Lightbox, toggle 2.5x Loupe & RGBA Checkerboard
    const lightboxBtn = await screen.findByRole('button', {
      name: /Launch 1024×1024 A\/B Lightbox/i,
    });
    fireEvent.click(lightboxBtn);
    expect(
      await screen.findByRole('dialog', {
        name: /1024×1024 Split-Curtain A\/B & 2\.5× Synchronized Loupe/i,
      })
    ).toBeInTheDocument();

    const checkerBtn = screen.getByRole('button', {
      name: /RGBA Checkerboard/i,
    });
    fireEvent.click(checkerBtn);
    expect(checkerBtn).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(
      screen.getByRole('button', {
        name: /Close 1024x1024 multimodal lightbox/i,
      })
    );
  });
});
