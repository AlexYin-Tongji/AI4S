import { useMemo } from 'react';
import katex from 'katex';

interface MathSymbolProps {
  latex: string;
  className?: string;
}

export function MathSymbol({ latex, className = '' }: MathSymbolProps) {
  const html = useMemo(() => {
    if (!latex) return '';
    try {
      return katex.renderToString(latex, {
        throwOnError: false,
        displayMode: false,
        strict: false,
      });
    } catch {
      return latex;
    }
  }, [latex]);

  if (!latex) return null;
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
