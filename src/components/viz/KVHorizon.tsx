import { useEffect, useRef } from 'react';
import { horizon } from '../home/horizon';

/** The KV cache as a horizon: a column per conversation, a block at a time. Fills its parent. Click a column to free it. */
export default function KVHorizon({ top = 0.1, bow = 0.89 }: { top?: number; bow?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => { const h = horizon(ref.current!, 'kv', { top, bow }); return h.destroy; }, [top, bow]);
  return <canvas ref={ref} className="absolute inset-0 h-full w-full cursor-pointer" role="img" aria-label="The KV cache drawn as a horizon: blocks stacked in columns, one column per conversation. Columns grow block by block and empty when a conversation ends." />;
}
