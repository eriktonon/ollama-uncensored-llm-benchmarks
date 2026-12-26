export function resolveBaseAsset(relativePath: string, baseUrl?: string): string {
  const rawBase = baseUrl ?? import.meta.env.BASE_URL ?? './';
  const normalizedBase = rawBase.endsWith('/') ? rawBase : `${rawBase}/`;
  const cleanedPath = relativePath.replace(/^(\.\/|\/)+/, '');
  return `${normalizedBase}${cleanedPath}`;
}
