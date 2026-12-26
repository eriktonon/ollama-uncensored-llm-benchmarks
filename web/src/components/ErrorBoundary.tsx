import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertOctagon, RefreshCw, Terminal } from 'lucide-react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<
  ErrorBoundaryProps,
  ErrorBoundaryState
> {
  public constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error.message || 'Unexpected rendering error in Observatory UI.',
    };
  }

  public componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Observatory ErrorBoundary caught error:', error, info);
  }

  private handleReload = (): void => {
    this.setState({ hasError: false, message: '' });
    if (typeof window !== 'undefined') {
      window.location.reload();
    }
  };

  public render(): ReactNode {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          className="mx-auto my-12 max-w-2xl rounded-xl border border-hairline surface-1 p-6"
        >
          <div className="flex items-start gap-3">
            <AlertOctagon
              className="mt-0.5 h-6 w-6 shrink-0 text-[#D55E00]"
              aria-hidden="true"
            />
            <div className="space-y-3">
              <h2 className="text-lg font-bold tracking-tight ink-primary">
                Observatory Telemetry Boundary Triggered
              </h2>
              <p className="text-sm ink-secondary">{this.state.message}</p>
              <button
                type="button"
                onClick={this.handleReload}
                className="tactile-btn inline-flex items-center gap-2 rounded-lg border border-strong surface-2 px-3.5 py-2 text-xs font-semibold ink-primary hover:surface-3"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Reload Observatory</span>
              </button>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export function ObservatorySkeleton() {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading canonical benchmark telemetry"
      className="mx-auto max-w-[1440px] space-y-6 px-4 py-6 sm:px-6"
    >
      <div className="h-20 animate-pulse rounded-xl border border-hairline surface-1" />
      <div className="h-28 animate-pulse rounded-xl border border-hairline surface-1" />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-6" />
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-3" />
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-3" />
      </div>
      <div className="h-96 animate-pulse rounded-xl border border-hairline surface-1" />
      <span className="sr-only">Loading canonical v2.0 benchmark dataset...</span>
    </div>
  );
}

interface FetchErrorPanelProps {
  errorMessage: string;
  dataUrl: string;
  onRetry: () => void;
}

export function FetchErrorPanel({
  errorMessage,
  dataUrl,
  onRetry,
}: FetchErrorPanelProps) {
  return (
    <main
      id="main-content"
      className="mx-auto my-12 max-w-2xl px-4"
    >
      <div
        role="alert"
        className="rounded-xl border border-hairline surface-1 p-6 space-y-4"
      >
        <div className="flex items-center gap-2.5">
          <AlertOctagon
            className="h-5 w-5 shrink-0 text-[#D55E00]"
            aria-hidden="true"
          />
          <h1 className="text-lg font-bold tracking-tight ink-primary">
            Unable to Load Canonical Telemetry Bundle
          </h1>
        </div>
        <p className="text-sm ink-secondary">
          Attempted to fetch <code className="rounded surface-2 px-1.5 py-0.5 text-xs">{dataUrl}</code>:{' '}
          <span className="font-mono text-xs">{errorMessage}</span>
        </p>
        <div className="rounded-lg border border-hairline surface-2 p-3.5 text-xs ink-secondary space-y-1.5">
          <div className="flex items-center gap-1.5 font-semibold ink-primary">
            <Terminal className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Local Build Hint (AD-1 Canonical Compiler)</span>
          </div>
          <p>
            Generate the canonical bundle into <code className="font-mono">web/public/data/benchmarks.canonical.v2.json</code> via:
          </p>
          <pre className="overflow-x-auto rounded surface-1 p-2 font-mono text-xs ink-primary">
            cargo run -p ollama-bench -- compile
          </pre>
        </div>
        <div>
          <button
            type="button"
            onClick={onRetry}
            className="tactile-btn inline-flex items-center gap-2 rounded-lg border border-strong surface-2 px-4 py-2 text-xs font-semibold ink-primary hover:surface-3"
          >
            <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Retry Fetch</span>
          </button>
        </div>
      </div>
    </main>
  );
}
