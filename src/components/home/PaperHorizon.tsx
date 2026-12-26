import { useEffect, useRef } from 'react';
import { horizon } from './horizon';

/** The hero drawing: a chip as an ink horizon. The pointer leaves ink on the cores it passes. */
export default function PaperHorizon() {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => { const h = horizon(ref.current!, 'paper', { top: 0.08 }); return h.destroy; }, []);
  return <canvas ref={ref} className="block h-full w-full" role="img" aria-label="An ink drawing of a chip, curved like a horizon. Memory sits at both ends, and the compute cores between them fill with blue ink on every step." />;
}
