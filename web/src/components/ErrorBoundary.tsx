import { Component, type ErrorInfo, type ReactNode } from 'react';
import { AlertOctagon, RefreshCw, Terminal } from 'lucide-react';
import { en, useI18n } from '../i18n';

interface ErrorBoundaryProps {
  children: ReactNode;
  title?: string;
  fallbackMessage?: string;
  reloadLabel?: string;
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
      message: error.message || '',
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
      const title = this.props.title ?? en.errorBoundaryTitle;
      const fallback =
        this.state.message ||
        this.props.fallbackMessage ||
        en.errorBoundaryFallback;
      const reloadLabel = this.props.reloadLabel ?? en.errorBoundaryReload;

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
            <div className="min-w-0 space-y-3">
              <h2 className="text-lg font-bold tracking-tight ink-primary">
                {title}
              </h2>
              <p className="text-sm ink-secondary break-words">{fallback}</p>
              <button
                type="button"
                onClick={this.handleReload}
                className="tactile-btn inline-flex items-center gap-2 rounded-lg border border-strong surface-2 px-3.5 py-2 text-xs font-semibold ink-primary hover:surface-3"
              >
                <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                <span>{reloadLabel}</span>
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
  const { t } = useI18n();

  return (
    <div
      role="status"
      aria-live="polite"
      aria-label={t.skeletonAriaLabel}
      className="mx-auto w-full max-w-[1440px] space-y-6 px-4 py-6 sm:px-6"
    >
      <div className="h-20 animate-pulse rounded-xl border border-hairline surface-1" />
      <div className="h-28 animate-pulse rounded-xl border border-hairline surface-1" />
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-6" />
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-3" />
        <div className="h-52 animate-pulse rounded-xl border border-hairline surface-1 lg:col-span-3" />
      </div>
      <div className="h-96 animate-pulse rounded-xl border border-hairline surface-1" />
      <span className="sr-only">{t.skeletonSrText}</span>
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
  const { t } = useI18n();

  return (
    <main id="main-content" className="mx-auto my-12 max-w-2xl px-4">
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
            {t.fetchErrorTitle}
          </h1>
        </div>
        <p className="text-sm ink-secondary break-words">
          {t.fetchErrorAttempted}{' '}
          <code className="rounded surface-2 px-1.5 py-0.5 text-xs">
            {dataUrl}
          </code>
          : <span className="font-mono text-xs">{errorMessage}</span>
        </p>
        <div className="rounded-lg border border-hairline surface-2 p-3.5 text-xs ink-secondary space-y-1.5">
          <div className="flex items-center gap-1.5 font-semibold ink-primary">
            <Terminal className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>{t.fetchErrorBuildHintTitle}</span>
          </div>
          <p>
            {t.fetchErrorBuildHintBody}{' '}
            <code className="font-mono break-all">
              web/public/data/benchmarks.canonical.v2.json
            </code>
            :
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
            <span>{t.fetchErrorRetry}</span>
          </button>
        </div>
      </div>
    </main>
  );
}
